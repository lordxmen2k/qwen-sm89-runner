//! The Run window: the mode and what the operating system keeps.
//!
//! A mode is a policy: a share of what the machine has, never below the floor
//! of the mode. A slider is a decision that replaces the policy for the kind of
//! memory it names. The window says which is which, and says what the machine
//! has — or that it could not be measured.
//!
//! Everything the window decides is computed outside a widget, so it can be
//! tested without a display: [`next_reserve`] is the whole decision, and
//! [`paint`] only lays it out.

use eframe::egui::{self, Ui};
use model::{OsReserve, RunMode};

use crate::ui::theme::Palette;

/// A mebibyte, the unit the sliders move in.
const MIB: u64 = 1024 * 1024;

/// The ceiling of a slider of a machine whose total could not be measured.
///
/// It is a bound of the control and not a statement about the machine: the
/// window says that the total is unknown when it is.
pub const SLIDER_CEILING_WHEN_UNMEASURED_MIB: u64 = 64 * 1024;

/// What the Run window is given.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RunView {
    /// The reserve that is in force.
    pub reserve: OsReserve,
    /// The card memory the probe measured, when it measured one.
    pub vram_total_bytes: Option<u64>,
    /// The system memory the probe measured, when it measured one.
    pub ram_total_bytes: Option<u64>,
}

/// What the user asked for in one frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Asked {
    /// The mode the dropdown shows after this frame.
    pub mode: RunMode,
    /// The card slider, in mebibytes, when it moved this frame.
    pub vram_mib: Option<u64>,
    /// The system memory slider, in mebibytes, when it moved this frame.
    pub ram_mib: Option<u64>,
    /// Whether the user asked for the mode alone again.
    pub reset: bool,
}

impl Asked {
    /// Nothing was asked for, and the mode is the one that is in force.
    pub fn nothing(mode: RunMode) -> Asked {
        Asked {
            mode,
            vram_mib: None,
            ram_mib: None,
            reset: false,
        }
    }
}

/// The reserve the user asked for, when the user asked for one.
///
/// A mode that changed is a new policy and forgets what the sliders asked for.
/// A slider that moved is a decision on top of whatever policy is in force.
/// A slider that was not touched never rewrites the reserve: the number it
/// shows is rounded to whole mebibytes, and a reserve is not.
pub fn next_reserve(current: OsReserve, asked: Asked) -> Option<OsReserve> {
    let mode_changed = asked.mode != current.mode();
    if !mode_changed && asked.vram_mib.is_none() && asked.ram_mib.is_none() && !asked.reset {
        return None;
    }
    let mut next = if mode_changed || asked.reset {
        OsReserve::for_mode(asked.mode)
    } else {
        current
    };
    if let Some(mib) = asked.vram_mib {
        next = next.with_vram_bytes(mib.saturating_mul(MIB));
    }
    if let Some(mib) = asked.ram_mib {
        next = next.with_ram_bytes(mib.saturating_mul(MIB));
    }
    if next == current {
        return None;
    }
    Some(next)
}

/// The value a slider shows for a reserve, in mebibytes, held at the ceiling.
pub fn slider_mib(bytes: u64, ceiling_mib: u64) -> u64 {
    (bytes / MIB).min(ceiling_mib)
}

/// The ceiling of a slider, in mebibytes: the total that was measured, or the
/// bound of a machine whose total could not be read.
pub fn slider_ceiling_mib(total: Option<u64>) -> u64 {
    match total {
        Some(total) => total / MIB,
        None => SLIDER_CEILING_WHEN_UNMEASURED_MIB,
    }
}

/// What the window says about the total of a kind of memory. A total that was
/// not measured is said to be unknown, and the bound of the slider is named
/// for what it is: a bound of the control.
///
/// The total is printed with the tenth it has: a card of 12,282 MiB is 12.0 GiB
/// and not 11, which is what a whole number of gibibytes would say.
fn total_text(total: Option<u64>) -> String {
    match total {
        Some(bytes) => format!(
            "the machine has {:.1} GiB of it",
            bytes as f64 / (1024.0 * MIB as f64)
        ),
        None => format!(
            "the total could not be measured, so the slider stops at {} GiB",
            SLIDER_CEILING_WHEN_UNMEASURED_MIB / 1024
        ),
    }
}

/// Where the number of a slider comes from.
fn origin_text(chosen_by_user: bool) -> &'static str {
    if chosen_by_user {
        "set by you"
    } else {
        "from the mode"
    }
}

/// Paints the Run window and answers the reserve the user asked for.
///
/// The window shows no number it did not measure: a total that the probe could
/// not read is said to be unknown.
pub fn paint(ui: &mut Ui, palette: &Palette, view: RunView) -> Option<OsReserve> {
    let reserve = view.reserve;
    let vram_ceiling = slider_ceiling_mib(view.vram_total_bytes);
    let ram_ceiling = slider_ceiling_mib(view.ram_total_bytes);
    let mut vram_mib = slider_mib(reserve.vram_bytes(view.vram_total_bytes), vram_ceiling);
    let mut ram_mib = slider_mib(reserve.ram_bytes(view.ram_total_bytes), ram_ceiling);
    let mut mode = reserve.mode();
    let mut asked = Asked::nothing(reserve.mode());

    ui.label("How much of the machine the product takes.");
    ui.add_space(4.0);

    ui.horizontal(|ui| {
        ui.label(egui::RichText::new("Mode").color(palette.dim));
        egui::ComboBox::from_id_salt("run-mode")
            .selected_text(mode.as_str())
            .show_ui(ui, |ui| {
                for candidate in RunMode::ALL {
                    ui.selectable_value(&mut mode, candidate, candidate.as_str());
                }
            });
    });
    ui.label(
        egui::RichText::new(
            "A mode leaves the system a share of what the machine has, never less \
             than its floor. Choosing a mode forgets what the sliders asked for.",
        )
        .color(palette.dim),
    );
    ui.add_space(6.0);

    ui.label(egui::RichText::new("Card memory the system keeps").strong());
    ui.label(egui::RichText::new(total_text(view.vram_total_bytes)).color(palette.dim));
    // The slider moves in whole mebibytes and is never given a step of its
    // own: a step makes the widget round the value it is shown, and a slider
    // that rounds a value nobody touched would rewrite the reserve.
    let vram_moved = ui
        .add(egui::Slider::new(&mut vram_mib, 0..=vram_ceiling).suffix(" MiB"))
        .changed();
    ui.label(
        egui::RichText::new(origin_text(reserve.vram_chosen_by_user())).color(palette.dim),
    );
    ui.add_space(6.0);

    ui.label(egui::RichText::new("System memory the system keeps").strong());
    ui.label(egui::RichText::new(total_text(view.ram_total_bytes)).color(palette.dim));
    let ram_moved = ui
        .add(egui::Slider::new(&mut ram_mib, 0..=ram_ceiling).suffix(" MiB"))
        .changed();
    ui.label(egui::RichText::new(origin_text(reserve.ram_chosen_by_user())).color(palette.dim));

    ui.add_space(6.0);
    ui.separator();
    let reset = (reserve.vram_chosen_by_user() || reserve.ram_chosen_by_user())
        && ui.button("Use the mode").clicked();
    ui.label(
        egui::RichText::new(
            "The next load uses these. A model that is already loaded keeps what \
             it started with.",
        )
        .color(palette.dim),
    );

    asked.mode = mode;
    if vram_moved {
        asked.vram_mib = Some(vram_mib);
    }
    if ram_moved {
        asked.ram_mib = Some(ram_mib);
    }
    asked.reset = reset;
    next_reserve(reserve, asked)
}

#[cfg(test)]
mod tests {
    use super::{
        next_reserve, paint, slider_ceiling_mib, slider_mib, Asked, RunView,
        SLIDER_CEILING_WHEN_UNMEASURED_MIB,
    };
    use crate::ui::theme::{self, ThemeChoice};
    use model::{OsReserve, RunMode};

    const GIB: u64 = 1024 * 1024 * 1024;
    const MIB: u64 = 1024 * 1024;

    #[test]
    fn the_ceiling_of_a_slider_is_the_total_that_was_measured() {
        assert_eq!(slider_ceiling_mib(Some(12 * GIB)), 12 * 1024);
        assert_eq!(slider_ceiling_mib(None), SLIDER_CEILING_WHEN_UNMEASURED_MIB);
    }

    /// A whole number of gibibytes would say that a card of 12,282 MiB has
    /// 11 GiB, which is not what the probe measured.
    #[test]
    fn the_total_is_printed_with_the_tenth_it_has() {
        assert_eq!(
            super::total_text(Some(12 * GIB + 512 * MIB)),
            "the machine has 12.5 GiB of it"
        );
        assert_eq!(
            super::total_text(Some(12_282 * MIB)),
            "the machine has 12.0 GiB of it"
        );
        assert!(
            super::total_text(None).contains("could not be measured"),
            "a total that was not measured is said to be unknown"
        );
    }

    #[test]
    fn a_reserve_above_the_ceiling_of_a_slider_is_held_at_the_ceiling() {
        assert_eq!(slider_mib(4 * GIB, 2 * 1024), 2 * 1024);
        assert_eq!(slider_mib(1536 * MIB, 12 * 1024), 1536);
    }

    #[test]
    fn the_slider_of_a_reserve_shows_whole_mebibytes() {
        assert_eq!(slider_mib((768 * MIB) + 1, 12 * 1024), 768);
        assert_eq!(slider_mib(0, 12 * 1024), 0);
    }

    /// A slider that was not touched never rewrites the reserve: the number it
    /// shows is rounded, and a reserve is not.
    #[test]
    fn nothing_asked_for_asks_for_nothing() {
        let current = OsReserve::for_mode(RunMode::Balanced).with_vram_bytes(768 * MIB + 1);
        assert_eq!(next_reserve(current, Asked::nothing(RunMode::Balanced)), None);
    }

    #[test]
    fn a_mode_that_was_chosen_forgets_what_the_sliders_asked_for() {
        let current = OsReserve::for_mode(RunMode::Balanced).with_vram_bytes(0);
        let asked = Asked {
            mode: RunMode::Performance,
            ..Asked::nothing(RunMode::Balanced)
        };
        assert_eq!(
            next_reserve(current, asked),
            Some(OsReserve::for_mode(RunMode::Performance))
        );
    }

    #[test]
    fn the_mode_that_is_already_in_force_asks_for_nothing() {
        let current = OsReserve::for_mode(RunMode::Normal);
        assert_eq!(next_reserve(current, Asked::nothing(RunMode::Normal)), None);
    }

    #[test]
    fn a_slider_that_moved_asks_for_that_many_bytes() {
        let current = OsReserve::for_mode(RunMode::Balanced);
        let asked = Asked {
            vram_mib: Some(1536),
            ..Asked::nothing(RunMode::Balanced)
        };
        assert_eq!(
            next_reserve(current, asked),
            Some(OsReserve::for_mode(RunMode::Balanced).with_vram_bytes(1536 * MIB))
        );
    }

    #[test]
    fn a_slider_that_moved_on_top_of_a_new_mode_asks_for_the_new_mode_and_the_slider() {
        let current = OsReserve::for_mode(RunMode::Balanced).with_ram_bytes(9 * GIB);
        let asked = Asked {
            mode: RunMode::Performance,
            vram_mib: Some(512),
            ..Asked::nothing(RunMode::Balanced)
        };
        assert_eq!(
            next_reserve(current, asked),
            Some(OsReserve::for_mode(RunMode::Performance).with_vram_bytes(512 * MIB)),
            "a new mode forgets every slider, and the one that moved is applied on top of it"
        );
    }

    #[test]
    fn asking_for_the_mode_again_forgets_what_the_sliders_asked_for() {
        let current = OsReserve::for_mode(RunMode::Performance)
            .with_vram_bytes(0)
            .with_ram_bytes(0);
        let asked = Asked {
            reset: true,
            ..Asked::nothing(RunMode::Performance)
        };
        assert_eq!(
            next_reserve(current, asked),
            Some(OsReserve::for_mode(RunMode::Performance))
        );
    }

    /// A slider that is dragged back to where it was asks for nothing: the
    /// reserve it would ask for is the one that is in force.
    #[test]
    fn a_slider_that_ends_where_it_was_asks_for_nothing() {
        let current = OsReserve::for_mode(RunMode::Balanced).with_vram_bytes(1024 * MIB);
        let asked = Asked {
            vram_mib: Some(1024),
            ..Asked::nothing(RunMode::Balanced)
        };
        assert_eq!(next_reserve(current, asked), None);
    }

    /// Paints the window in a share of a panel of this size and answers the
    /// size of what it painted and the size of the share it was given.
    fn painted(view: RunView, size: egui::Vec2) -> (egui::Vec2, egui::Vec2, Option<OsReserve>) {
        let ctx = egui::Context::default();
        theme::apply(&ctx, ThemeChoice::Dark);
        let palette = theme::palette(ThemeChoice::Dark);
        let mut content = egui::Vec2::ZERO;
        let mut asked = None;
        let _ = ctx.run(
            egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::vec2(size.x * 2.0, size.y * 2.0),
                )),
                ..Default::default()
            },
            |ctx| {
                egui::CentralPanel::default().show(ctx, |ui| {
                    ui.allocate_ui_with_layout(
                        size,
                        egui::Layout::top_down(egui::Align::Min),
                        |ui| {
                            asked = paint(ui, &palette, view);
                            content = ui.min_rect().size();
                        },
                    );
                });
            },
        );
        (content, size, asked)
    }

    /// The window is painted with no pointer and no key, so nothing is asked
    /// for, and everything it paints stands inside the panel it was given.
    #[test]
    fn the_window_paints_inside_the_panel_it_is_given_and_asks_for_nothing() {
        let view = RunView {
            reserve: OsReserve::for_mode(RunMode::Balanced),
            vram_total_bytes: Some(12 * GIB),
            ram_total_bytes: Some(64 * GIB),
        };
        let (content, size, asked) = painted(view, egui::vec2(520.0, 420.0));
        assert_eq!(asked, None, "a window that was not touched asks for nothing");
        assert!(
            content.x <= size.x + 0.5 && content.y <= size.y + 0.5,
            "what was painted is {content:?} and the panel is {size:?}"
        );
    }

    /// A machine whose totals could not be read still paints, and says so.
    #[test]
    fn a_machine_that_was_not_measured_paints() {
        let view = RunView {
            reserve: OsReserve::for_mode(RunMode::Performance),
            vram_total_bytes: None,
            ram_total_bytes: None,
        };
        let (_content, _size, asked) = painted(view, egui::vec2(520.0, 420.0));
        assert_eq!(asked, None);
    }
}
