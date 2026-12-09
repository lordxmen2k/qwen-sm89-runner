//! Recovery: loading a model again when the session it was loaded in fails.
//!
//! A session can fail in ways a new load may fix -- the card was busy, memory
//! ran out, the engine failed in the middle of a call, the worker died without
//! a word -- and in ways no load can fix: the reference, the settings or the
//! model itself were refused before the file was opened, and a second load
//! would be refused the same way. The policy here recovers the first kind and
//! never touches the second.
//!
//! The policy is a pure function of what a session looks like, so every rule
//! can be tested without a model, a card or a clock. [`Supervisor`] is the
//! part that looks at a real session and acts on the verdict.

use std::time::{Duration, Instant};

use trace::{EventKind, TraceId};

use crate::runtime::{LoadOptions, Runtime};

/// How many times a model may be loaded again.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Retries {
    /// No recovery at all.
    Off,
    /// A number of times.
    Times(u32),
    /// Until it works, or until something that cannot be recovered happens.
    Always,
}

impl Retries {
    /// The number a field or the settings file holds.
    ///
    /// `0` is off and `-1` is no cap, as the budget of a call writes it. Any
    /// other negative number is not a number of retries, and neither is a
    /// number this machine cannot count.
    pub fn from_number(number: i64) -> Option<Retries> {
        match number {
            -1 => Some(Retries::Always),
            0 => Some(Retries::Off),
            n if n > 0 && n <= i64::from(u32::MAX) => Some(Retries::Times(n as u32)),
            _ => None,
        }
    }

    /// The number this is written as.
    pub fn to_number(self) -> i64 {
        match self {
            Retries::Off => 0,
            Retries::Times(times) => i64::from(times),
            Retries::Always => -1,
        }
    }

    /// Whether attempt number `attempt` -- the first one is 1 -- may be made.
    pub fn allows(self, attempt: u32) -> bool {
        match self {
            Retries::Off => false,
            Retries::Times(times) => attempt <= times,
            Retries::Always => true,
        }
    }

    /// The attempts in words, for a notice.
    pub fn describe(self) -> String {
        match self {
            Retries::Off => "off".to_string(),
            Retries::Times(1) => "1 retry".to_string(),
            Retries::Times(times) => format!("{times} retries"),
            Retries::Always => "no cap".to_string(),
        }
    }
}

/// How long to wait before attempt number `attempt`, the first one being 1.
///
/// The wait doubles from two seconds and stops at a minute: a failure that
/// lasts is not hammered, and an unattended run still comes back on its own.
pub fn backoff(attempt: u32) -> Duration {
    let seconds = match attempt {
        0 | 1 => 2,
        2 => 4,
        3 => 8,
        4 => 16,
        5 => 32,
        _ => 60,
    };
    Duration::from_secs(seconds)
}

/// What the supervisor sees of the session it watches.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Watched {
    /// Whether the model is loaded and the engine is ready.
    pub ready: bool,
    /// Whether the session stopped at the acquisition: the model is on this
    /// machine and nothing was opened.
    pub acquired: bool,
    /// Why the load failed, when it failed.
    pub failure: Option<String>,
    /// Whether the trace says the load was refused in a way no new load can
    /// fix.
    pub refused: bool,
    /// How many calls of the session ended because the engine failed.
    pub engine_failures: u64,
}

/// Why the supervisor stopped watching.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Stop {
    /// The load was refused in a way no new load can fix: a second load would
    /// be refused the same way, so nothing is tried again.
    Refused { reason: String },
    /// The attempts ran out.
    Exhausted { attempts: u32, reason: String },
    /// The session ended on purpose: it was unloaded, or it stopped at the
    /// acquisition.
    Ended,
}

impl Stop {
    /// What the user is told.
    pub fn reason(&self) -> String {
        match self {
            Stop::Refused { reason } => {
                format!("the model was not loaded again: {reason}")
            }
            Stop::Exhausted { attempts, reason } => format!(
                "the model was loaded again {attempts} times and failed every time: {reason}"
            ),
            Stop::Ended => "the session ended".to_string(),
        }
    }
}

/// What the supervisor does next.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Verdict {
    /// Nothing to do: the session is healthy, or it is still loading.
    Wait,
    /// The session failed in a way a new load may fix.
    Recover { attempt: u32, after: Duration },
    /// Nothing can be done.
    Stop(Stop),
}

/// What a session that looks like `watched` calls for.
///
/// `attempts` is how many times the model was already loaded again, and
/// `seen_failures` the engine failures the session had when it was last looked
/// at: only a failure that is new is a reason to load the model again.
pub fn decide(watched: &Watched, attempts: u32, retries: Retries, seen_failures: u64) -> Verdict {
    // A session that stopped at the acquisition is over by design: the model
    // is on this machine and nothing was opened.
    if watched.acquired {
        return Verdict::Stop(Stop::Ended);
    }
    // A refusal no new load can fix is not a failure a second load can fix.
    if watched.refused {
        return Verdict::Stop(Stop::Refused {
            reason: watched
                .failure
                .clone()
                .unwrap_or_else(|| "the model or the settings were refused".to_string()),
        });
    }
    let engine_failed = watched.engine_failures > seen_failures;
    let load_failed = !watched.ready && watched.failure.is_some();
    if !engine_failed && !load_failed {
        return Verdict::Wait;
    }
    let reason = watched
        .failure
        .clone()
        .unwrap_or_else(|| "the engine failed while a call ran".to_string());
    let attempt = attempts.saturating_add(1);
    if !retries.allows(attempt) {
        return Verdict::Stop(Stop::Exhausted { attempts, reason });
    }
    Verdict::Recover {
        attempt,
        after: backoff(attempt),
    }
}

/// Watches one session and loads its model again when the session fails.
pub struct Supervisor {
    spec: String,
    options: LoadOptions,
    retries: Retries,
    session: TraceId,
    attempts: u32,
    seen_failures: u64,
    due: Option<Instant>,
    stopped: Option<Stop>,
}

/// What a tick of the supervisor did.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Tick {
    /// Nothing.
    Idle,
    /// A new load was started for the model.
    Reloaded { attempt: u32, session: TraceId },
    /// The supervisor stopped watching.
    Stopped(Stop),
}

impl Supervisor {
    /// A supervisor that watches the session `session`, which was started for
    /// `spec` with `options`.
    pub fn new(
        spec: String,
        options: LoadOptions,
        retries: Retries,
        session: TraceId,
    ) -> Supervisor {
        Supervisor {
            spec,
            options,
            retries,
            session,
            attempts: 0,
            seen_failures: 0,
            due: None,
            stopped: None,
        }
    }

    /// The session it watches now.
    pub fn session(&self) -> TraceId {
        self.session
    }

    /// How many times it loaded the model again.
    pub fn attempts(&self) -> u32 {
        self.attempts
    }

    /// Why it stopped, when it did.
    pub fn stopped(&self) -> Option<&Stop> {
        self.stopped.as_ref()
    }

    /// The retries from now on. The attempts already made are kept: a budget
    /// that shrinks under a run does not undo what was done.
    pub fn set_retries(&mut self, retries: Retries) {
        self.retries = retries;
    }

    /// Looks at the session and acts. It is safe to call as often as the
    /// caller likes: nothing is done twice and nothing is waited for.
    pub fn tick(&mut self, runtime: &Runtime) -> Tick {
        self.tick_at(runtime, Instant::now())
    }

    /// The tick, at a moment the caller names.
    pub fn tick_at(&mut self, runtime: &Runtime, now: Instant) -> Tick {
        if let Some(stop) = &self.stopped {
            return Tick::Stopped(stop.clone());
        }
        // A worker that ended without a word is a failed session: it is marked
        // here, so the verdict below sees it.
        runtime.note_dead_workers();
        let Some(report) = runtime.report(self.session) else {
            // The session was taken out: the user unloaded it, or it was
            // closed. That is a deliberate end, not a crash.
            let stop = Stop::Ended;
            self.stopped = Some(stop.clone());
            return Tick::Stopped(stop);
        };
        let watched = Watched {
            ready: report.ready,
            acquired: report.acquired,
            failure: report.failure.clone(),
            // The trace is read only when the load failed: a session that is
            // running is never asked to hand over every event it has.
            refused: report.failure.is_some() && refused_in(runtime, self.session),
            engine_failures: report.engine_failures,
        };
        match decide(&watched, self.attempts, self.retries, self.seen_failures) {
            Verdict::Wait => {
                if watched.ready {
                    // A session that works starts the count again: a failure
                    // after it is a new one.
                    self.attempts = 0;
                    self.seen_failures = watched.engine_failures;
                }
                Tick::Idle
            }
            Verdict::Stop(stop) => {
                self.stopped = Some(stop.clone());
                Tick::Stopped(stop)
            }
            Verdict::Recover { attempt, after } => {
                let due = *self.due.get_or_insert(now + after);
                if now < due {
                    return Tick::Idle;
                }
                self.due = None;
                // What the failed session held leaves memory before the model
                // is read again, so two sessions never hold it at once.
                if runtime.unload(self.session).is_err() {
                    // It is still running something: nothing is loaded over it.
                    return Tick::Idle;
                }
                self.attempts = attempt;
                self.seen_failures = 0;
                let handle = runtime.load_with_options(&self.spec, self.options);
                self.session = handle.id();
                Tick::Reloaded {
                    attempt,
                    session: self.session,
                }
            }
        }
    }
}

/// Whether the trace of a session says the load was refused in a way no new
/// load can fix.
///
/// A refusal that comes before the model file was opened -- the reference, the
/// settings, the transfer, or the model itself -- is refused the same way by
/// every load, so it is never tried again: the product does not hammer a
/// server, and it does not load a model this build does not run over and over.
///
/// A failure that comes after the file was opened is the engine, the card or
/// the memory, and a new load may fix it. So is a session that said nothing at
/// all.
fn refused_in(runtime: &Runtime, id: TraceId) -> bool {
    let mut opened = false;
    runtime
        .registry()
        .events_since(id, 0)
        .iter()
        .any(|event| match &event.kind {
            EventKind::OpenStarted { .. } => {
                opened = true;
                false
            }
            EventKind::OpenRefused { .. } => true,
            EventKind::ResolveRefused { .. } => !opened,
            _ => false,
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A model reference that names a file of this machine that is not there.
    /// A load of it fails at once, without a network, so a test can watch a
    /// reload start without waiting for anything.
    fn missing_model() -> String {
        std::env::temp_dir()
            .join("barracuda-recovery-missing-model.gguf")
            .to_string_lossy()
            .into_owned()
    }

    /// A session that looks like a failed load.
    fn failed(reason: &str) -> Watched {
        Watched {
            ready: false,
            acquired: false,
            failure: Some(reason.to_string()),
            refused: false,
            engine_failures: 0,
        }
    }

    /// A session that works.
    fn healthy() -> Watched {
        Watched {
            ready: true,
            acquired: false,
            failure: None,
            refused: false,
            engine_failures: 0,
        }
    }

    /// The number of retries is written the way a budget is: 0 is off and -1
    /// is no cap.
    #[test]
    fn the_number_of_retries_is_written_as_a_budget_is() {
        assert_eq!(Retries::from_number(0), Some(Retries::Off));
        assert_eq!(Retries::from_number(3), Some(Retries::Times(3)));
        assert_eq!(Retries::from_number(-1), Some(Retries::Always));
        assert_eq!(Retries::Off.to_number(), 0);
        assert_eq!(Retries::Times(3).to_number(), 3);
        assert_eq!(Retries::Always.to_number(), -1);
        // A number that is not a number of retries is refused.
        assert_eq!(Retries::from_number(-2), None);
        assert_eq!(Retries::from_number(i64::from(u32::MAX) + 1), None);
    }

    /// Off never recovers, a number recovers that many times, and no cap never
    /// runs out.
    #[test]
    fn the_attempts_are_bounded_by_the_choice() {
        assert!(!Retries::Off.allows(1));
        assert!(Retries::Times(2).allows(1));
        assert!(Retries::Times(2).allows(2));
        assert!(!Retries::Times(2).allows(3));
        assert!(Retries::Always.allows(1_000_000));
    }

    /// The wait doubles from two seconds and stops at a minute.
    #[test]
    fn the_wait_doubles_and_stops_at_a_minute() {
        let seconds: Vec<u64> = (1..=8).map(|attempt| backoff(attempt).as_secs()).collect();
        assert_eq!(seconds, vec![2, 4, 8, 16, 32, 60, 60, 60]);
    }

    /// A load that failed for a reason a new load may fix is recovered, after
    /// the wait of the attempt.
    #[test]
    fn a_load_that_failed_is_loaded_again_after_a_wait() {
        let verdict = decide(&failed("the card is busy"), 0, Retries::Times(3), 0);
        assert_eq!(
            verdict,
            Verdict::Recover {
                attempt: 1,
                after: Duration::from_secs(2)
            }
        );
        // The second attempt waits longer.
        assert_eq!(
            decide(&failed("the card is busy"), 1, Retries::Times(3), 0),
            Verdict::Recover {
                attempt: 2,
                after: Duration::from_secs(4)
            }
        );
    }

    /// A refusal is never recovered: a second load would be refused the same
    /// way.
    #[test]
    fn a_refusal_is_never_loaded_again() {
        let mut watched = failed("this build does not run it");
        watched.refused = true;
        assert_eq!(
            decide(&watched, 0, Retries::Always, 0),
            Verdict::Stop(Stop::Refused {
                reason: "this build does not run it".to_string()
            })
        );
    }

    /// The attempts run out, and the reason says how many were made.
    #[test]
    fn the_attempts_run_out() {
        let verdict = decide(&failed("out of memory"), 3, Retries::Times(3), 0);
        assert_eq!(
            verdict,
            Verdict::Stop(Stop::Exhausted {
                attempts: 3,
                reason: "out of memory".to_string()
            })
        );
        // No cap never runs out.
        assert!(matches!(
            decide(&failed("out of memory"), 300, Retries::Always, 0),
            Verdict::Recover { attempt: 301, .. }
        ));
    }

    /// A session that works is left alone, and one that is still loading is
    /// left alone too.
    #[test]
    fn a_session_that_works_or_is_still_loading_is_left_alone() {
        assert_eq!(decide(&healthy(), 0, Retries::Times(3), 0), Verdict::Wait);
        let loading = Watched {
            ready: false,
            acquired: false,
            failure: None,
            refused: false,
            engine_failures: 0,
        };
        assert_eq!(decide(&loading, 0, Retries::Times(3), 0), Verdict::Wait);
    }

    /// A call that ended because the engine failed is recovered; a call that
    /// was refused is not, because the session is healthy and the request was
    /// the problem.
    #[test]
    fn an_engine_failure_is_recovered_and_a_refused_call_is_not() {
        let mut watched = healthy();
        watched.engine_failures = 1;
        assert_eq!(
            decide(&watched, 0, Retries::Times(3), 0),
            Verdict::Recover {
                attempt: 1,
                after: Duration::from_secs(2)
            }
        );
        // The failure was already seen: nothing new happened.
        assert_eq!(decide(&watched, 0, Retries::Times(3), 1), Verdict::Wait);
    }

    /// A session that stopped at the acquisition is over by design.
    #[test]
    fn a_session_that_stopped_at_the_acquisition_is_not_recovered() {
        let watched = Watched {
            ready: false,
            acquired: true,
            failure: None,
            refused: false,
            engine_failures: 0,
        };
        assert_eq!(
            decide(&watched, 0, Retries::Always, 0),
            Verdict::Stop(Stop::Ended)
        );
    }

    /// A session whose worker ended without a word is loaded again: the
    /// supervisor marks it, waits, and starts a new session for the model.
    #[test]
    fn a_worker_that_ended_without_a_word_is_loaded_again() {
        let runtime = Runtime::new();
        let spec = missing_model();
        let handle = runtime.registry().start_trace(&spec);
        let id = handle.id();
        runtime.session_whose_worker_ended(id, &spec, |_| {});
        let mut supervisor =
            Supervisor::new(spec.clone(), LoadOptions::default(), Retries::Times(2), id);

        let now = Instant::now();
        // Nothing is done before the wait is over.
        assert_eq!(supervisor.tick_at(&runtime, now), Tick::Idle);
        assert!(supervisor.attempts() == 0, "no attempt was made yet");

        // The wait is over: the model is loaded again, in a session of its own.
        let tick = supervisor.tick_at(&runtime, now + Duration::from_secs(2));
        match tick {
            Tick::Reloaded { attempt, session } => {
                assert_eq!(attempt, 1);
                assert_ne!(session, id, "a new session holds the model");
                assert_eq!(supervisor.session(), session);
            }
            other => panic!("the model was not loaded again: {other:?}"),
        }
        // The session that failed is gone: what it held was released.
        assert!(runtime.report(id).is_none());
        runtime.shutdown();
    }

    /// A refusal that comes before the model file was opened is permanent; a
    /// failure after it is not.
    #[test]
    fn only_a_refusal_before_the_file_was_opened_is_permanent() {
        let runtime = Runtime::new();

        // The settings or the reference were refused: nothing was opened.
        let refused = runtime.registry().start_trace("owner/name:model.gguf");
        refused.emit(EventKind::ResolveRefused {
            reason: "the context window is above the ceiling".to_string(),
        });
        assert!(refused_in(&runtime, refused.id()));

        // The file was opened and the engine failed while it was loaded: the
        // card may be free the next time.
        let engine = runtime.registry().start_trace("owner/name:model.gguf");
        engine.emit(EventKind::OpenStarted {
            path: "C:/models/model.gguf".to_string(),
        });
        engine.emit(EventKind::ResolveRefused {
            reason: "out of memory".to_string(),
        });
        assert!(!refused_in(&runtime, engine.id()));

        // The model itself was refused: this build does not run it.
        let model = runtime.registry().start_trace("owner/name:model.gguf");
        model.emit(EventKind::OpenStarted {
            path: "C:/models/model.gguf".to_string(),
        });
        model.emit(EventKind::OpenRefused {
            reason: "this build does not run this architecture".to_string(),
        });
        assert!(refused_in(&runtime, model.id()));

        // A session that said nothing at all is not a refusal.
        let silent = runtime.registry().start_trace("owner/name:model.gguf");
        assert!(!refused_in(&runtime, silent.id()));
    }

    /// The budget can be changed while the supervisor watches: the attempts
    /// already made are kept.
    #[test]
    fn the_budget_can_change_while_a_session_is_watched() {
        let runtime = Runtime::new();
        let spec = missing_model();
        let id = runtime.registry().start_trace(&spec).id();
        runtime.session_whose_worker_ended(id, &spec, |_| {});
        let mut supervisor =
            Supervisor::new(spec.clone(), LoadOptions::default(), Retries::Always, id);
        let now = Instant::now();
        assert_eq!(supervisor.tick_at(&runtime, now), Tick::Idle);

        // The user asks for one retry only, and the wait of the first attempt
        // is over: it is made.
        supervisor.set_retries(Retries::Times(1));
        assert!(matches!(
            supervisor.tick_at(&runtime, now + Duration::from_secs(2)),
            Tick::Reloaded { attempt: 1, .. }
        ));
        assert_eq!(supervisor.attempts(), 1);
        runtime.shutdown();
    }

    /// A session that works starts the count again: a failure after a model ran
    /// is a new failure, and the whole budget is there for it.
    #[test]
    fn a_session_that_works_starts_the_count_again() {
        let dir = tempfile::tempdir().unwrap();
        let model = dir.path().join("tiny.gguf");
        std::fs::write(&model, testutil::qwen3_fixture_seeded_with_tokenizer(7)).unwrap();
        let spec = model.to_string_lossy().into_owned();
        let runtime = Runtime::new();
        let id = runtime.registry().start_trace(&spec).id();
        runtime.session_whose_worker_ended(id, &spec, |_| {});
        let mut supervisor =
            Supervisor::new(spec.clone(), LoadOptions::default(), Retries::Times(1), id);

        let now = Instant::now();
        assert_eq!(supervisor.tick_at(&runtime, now), Tick::Idle);
        assert!(matches!(
            supervisor.tick_at(&runtime, now + Duration::from_secs(2)),
            Tick::Reloaded { attempt: 1, .. }
        ));
        assert_eq!(supervisor.attempts(), 1);

        // The model that was loaded again becomes ready.
        let watched = supervisor.session();
        let deadline = Instant::now() + Duration::from_secs(60);
        while !runtime.report(watched).is_some_and(|report| report.ready)
            && Instant::now() < deadline
        {
            std::thread::sleep(Duration::from_millis(50));
        }
        assert!(
            runtime.report(watched).is_some_and(|report| report.ready),
            "the tiny fixture must load"
        );

        assert_eq!(supervisor.tick_at(&runtime, Instant::now()), Tick::Idle);
        assert_eq!(
            supervisor.attempts(),
            0,
            "a session that works starts the count again"
        );
        runtime.shutdown();
    }

    /// A session the user took out is not loaded again.
    #[test]
    fn a_session_that_was_taken_out_is_not_loaded_again() {
        let runtime = Runtime::new();
        let spec = missing_model();
        let handle = runtime.registry().start_trace(&spec);
        let id = handle.id();
        let mut supervisor =
            Supervisor::new(spec.clone(), LoadOptions::default(), Retries::Times(2), id);
        runtime.close(id).ok();

        let tick = supervisor.tick_at(&runtime, Instant::now());

        assert_eq!(tick, Tick::Stopped(Stop::Ended));
        assert_eq!(supervisor.stopped(), Some(&Stop::Ended));
    }
}
