//! The resources of the machine, measured while the product runs.
//!
//! The window shows what the machine is using: the memory of each card, the
//! memory of the system and the disk the model was read from. Probing costs a
//! process (`nvidia-smi`) and a CUDA context, which is far too much to do while
//! a frame is painted, so a thread of its own probes on an interval and the
//! window takes the newest sample it has.
//!
//! Nothing here decides what the window shows: the rows are built by the view
//! model from the sample this module delivers.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::Duration;

use crate::hardware::{disk_space, DiskInfo, Hardware};

/// One measurement of the machine.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResourceSample {
    /// What the probe found: the cards and the host.
    pub hardware: Hardware,
    /// The disk the model was read from, when the model has a path.
    pub disk: Option<DiskInfo>,
}

/// The samples of a machine, delivered by a thread of their own.
pub struct ResourceWatcher {
    samples: Receiver<ResourceSample>,
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

impl ResourceWatcher {
    /// Starts a watcher that probes every `interval`.
    ///
    /// `model_path` is the file the model was read from: the disk row is the
    /// volume that holds it. A model that has no path has no disk row.
    pub fn start(model_path: Option<PathBuf>, interval: Duration) -> ResourceWatcher {
        let (tx, samples) = mpsc::channel();
        let stop = Arc::new(AtomicBool::new(false));
        let thread_stop = Arc::clone(&stop);
        let thread = thread::spawn(move || {
            while !thread_stop.load(Ordering::Relaxed) {
                let sample = probe(model_path.as_deref());
                // A window that has gone away closes the channel: then there is
                // nothing left to probe for.
                if tx.send(sample).is_err() {
                    return;
                }
                // The interval is slept in slices, so a watcher that is told to
                // stop does not wait out a long interval first.
                let slices = (interval.as_millis() / 50).max(1);
                for _ in 0..slices {
                    if thread_stop.load(Ordering::Relaxed) {
                        return;
                    }
                    thread::sleep(Duration::from_millis(50));
                }
            }
        });
        ResourceWatcher {
            samples,
            stop,
            thread: Some(thread),
        }
    }

    /// The newest sample, when one has arrived.
    ///
    /// Every sample that has arrived is taken, so the answer is never a stale
    /// one and the channel never grows.
    pub fn latest(&self) -> Option<ResourceSample> {
        let mut newest = None;
        while let Ok(sample) = self.samples.try_recv() {
            newest = Some(sample);
        }
        newest
    }

    /// Tells the thread to stop. The next call to [`ResourceWatcher::latest`]
    /// still answers with the samples that had already arrived.
    pub fn stop(&self) {
        self.stop.store(true, Ordering::Relaxed);
    }
}

impl Drop for ResourceWatcher {
    fn drop(&mut self) {
        self.stop();
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

/// One measurement of the machine.
fn probe(model_path: Option<&Path>) -> ResourceSample {
    ResourceSample {
        hardware: Hardware::probe(),
        disk: model_path.and_then(disk_space),
    }
}

#[cfg(test)]
mod tests {
    use super::{ResourceSample, ResourceWatcher};
    use std::path::PathBuf;
    use std::time::{Duration, Instant};

    /// The newest sample, or a failure that says how long the wait was.
    fn sample_within(watcher: &ResourceWatcher, wait: Duration) -> Option<ResourceSample> {
        let started = Instant::now();
        while started.elapsed() < wait {
            if let Some(sample) = watcher.latest() {
                return Some(sample);
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        None
    }

    #[test]
    fn a_watcher_measures_the_machine_without_a_display() {
        let watcher = ResourceWatcher::start(None, Duration::from_millis(100));
        let sample = sample_within(&watcher, Duration::from_secs(20))
            .expect("a watcher delivers a sample of the machine");
        // A machine always has a host, even when nothing of it was measured.
        let _ = &sample.hardware.host;
    }

    #[test]
    fn a_watcher_that_is_told_to_stop_stops() {
        let watcher = ResourceWatcher::start(None, Duration::from_secs(3600));
        watcher.stop();
        // Dropping the watcher joins its thread: a thread that slept out a
        // whole hour here would hang the test instead of passing it.
        drop(watcher);
    }

    #[test]
    fn a_model_without_a_path_has_no_disk_row() {
        let watcher = ResourceWatcher::start(None, Duration::from_millis(100));
        let sample = sample_within(&watcher, Duration::from_secs(20))
            .expect("a watcher delivers a sample of the machine");
        assert!(sample.disk.is_none(), "no model path, so no disk");
    }

    #[test]
    fn a_model_path_is_asked_for_the_space_of_its_volume() {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml");
        let watcher = ResourceWatcher::start(Some(path), Duration::from_millis(100));
        let sample = sample_within(&watcher, Duration::from_secs(20))
            .expect("a watcher delivers a sample of the machine");
        let disk = sample.disk.expect("a file of this machine has a volume");
        assert!(disk.total_bytes > 0, "a volume has a size");
        assert!(disk.free_bytes <= disk.total_bytes, "free is part of total");
    }
}
