//! The theme of the product: the palettes, the text styles and the spacing.
//!
//! Two palettes, one dark and one light. The colours are a starting point
//! and the owner may overrule them; they are not a brand guideline. What is
//! not negotiable is the contrast: the text has to be readable against the
//! background, so the ratio is computed the way WCAG 2.1 defines it and it
//! is checked by a test.
//!
//! No font is bundled. The font families are egui's own, so the binary
//! carries no font licence question.

use egui::{Color32, FontFamily, FontId, TextStyle, Theme, ThemePreference};

/// The theme the user asked for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ThemeChoice {
    /// Light text on a dark background.
    Dark,
    /// Dark text on a light background.
    Light,
    /// Whatever the operating system asks for.
    System,
}

impl ThemeChoice {
    /// The theme of a name, as the settings file holds it.
    ///
    /// The name is read without regard to case and without regard to the
    /// spaces around it. A name that is not a theme is refused.
    pub fn parse(name: &str) -> Option<ThemeChoice> {
        match name.trim().to_ascii_lowercase().as_str() {
            "dark" => Some(ThemeChoice::Dark),
            "light" => Some(ThemeChoice::Light),
            "system" => Some(ThemeChoice::System),
            _ => None,
        }
    }

    /// The name of the theme, as the settings file holds it.
    pub fn name(self) -> &'static str {
        match self {
            ThemeChoice::Dark => "Dark",
            ThemeChoice::Light => "Light",
            ThemeChoice::System => "System",
        }
    }

    /// The preference of egui that the theme asks for.
    pub fn preference(self) -> ThemePreference {
        match self {
            ThemeChoice::Dark => ThemePreference::Dark,
            ThemeChoice::Light => ThemePreference::Light,
            ThemeChoice::System => ThemePreference::System,
        }
    }
}

/// The colours of one theme.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Palette {
    /// The colour behind everything.
    pub background: Color32,
    /// The colour of a panel.
    pub panel: Color32,
    /// The colour of the text.
    pub text: Color32,
    /// The colour of the text that is not the point of the panel.
    pub dim: Color32,
    /// The colour of what can be pressed.
    pub accent: Color32,
    /// The colour of something that ran.
    pub ok: Color32,
    /// The colour of a warning.
    pub warn: Color32,
    /// The colour of a failure.
    pub error: Color32,
    /// The colour of the line a panel is drawn with.
    pub line: Color32,
}

/// The radius every widget of the theme is drawn with.
///
/// One small radius for every widget is what makes the window read as one
/// instrument instead of a set of parts.
pub const RADIUS: f32 = 2.0;

/// The dark palette: a deep blue field, cold light for the text and a cyan
/// accent, so that what can be touched is the brightest thing on the screen.
const DARK: Palette = Palette {
    background: Color32::from_rgb(4, 7, 13),
    panel: Color32::from_rgb(11, 17, 28),
    text: Color32::from_rgb(222, 234, 246),
    dim: Color32::from_rgb(126, 146, 172),
    accent: Color32::from_rgb(34, 211, 238),
    ok: Color32::from_rgb(74, 222, 128),
    warn: Color32::from_rgb(250, 178, 66),
    error: Color32::from_rgb(255, 92, 124),
    line: Color32::from_rgb(38, 62, 92),
};

/// The light palette: the same instrument in daylight.
const LIGHT: Palette = Palette {
    background: Color32::from_rgb(244, 247, 251),
    panel: Color32::from_rgb(255, 255, 255),
    text: Color32::from_rgb(13, 20, 33),
    dim: Color32::from_rgb(74, 90, 112),
    accent: Color32::from_rgb(8, 112, 158),
    ok: Color32::from_rgb(21, 128, 61),
    warn: Color32::from_rgb(150, 96, 0),
    error: Color32::from_rgb(192, 38, 38),
    line: Color32::from_rgb(203, 213, 225),
};

/// The text styles of the theme: the name, the egui style, the family and
/// the size in points.
///
/// The families are egui's own. No font is bundled, so the binary carries no
/// font licence question. The headings and the buttons are written in the
/// family a terminal writes in; the body is written in the proportional one,
/// which is what a paragraph is read in.
const TEXT_STYLES: [(&str, TextStyle, FontFamily, f32); 5] = [
    (
        "Heading",
        TextStyle::Heading,
        FontFamily::Monospace,
        20.0,
    ),
    ("Body", TextStyle::Body, FontFamily::Proportional, 14.0),
    (
        "Button",
        TextStyle::Button,
        FontFamily::Monospace,
        13.0,
    ),
    ("Small", TextStyle::Small, FontFamily::Proportional, 11.0),
    (
        "Monospace",
        TextStyle::Monospace,
        FontFamily::Monospace,
        13.0,
    ),
];

/// The spacing of the theme.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Spacing {
    /// The gap between two items, horizontally and vertically.
    pub item_spacing: (f32, f32),
    /// The padding inside a button, horizontally and vertically.
    pub button_padding: (f32, f32),
    /// The smallest size of something the user can click.
    pub interact_size: (f32, f32),
}

/// The spacing the theme sets.
const SPACING: Spacing = Spacing {
    item_spacing: (8.0, 6.0),
    button_padding: (8.0, 4.0),
    interact_size: (40.0, 20.0),
};

/// How tall an area may be on the frame it first appears.
///
/// A popup is an area, and an area keeps the size it was given on its first
/// frame: the contents of that frame are laid out inside it, and the size the
/// contents take becomes the size of every frame after it. A popup that is
/// bounded here can therefore never grow into a list that is taller than this,
/// whatever maximum height its dropdown asks for. The dropdowns of the product
/// ask for the height of their own list, so the bound has to be above every
/// list they show; a list that is longer than this scrolls.
pub(crate) const POPUP_AREA_HEIGHT: f32 = 1200.0;

/// What a theme application changed, so that the caller can log it.
#[derive(Debug, Clone, PartialEq)]
pub struct ThemeApplied {
    /// The theme that was applied: `Dark` or `Light`.
    pub theme: &'static str,
    /// The text styles that were set: the name, the family and the size.
    pub text_styles: Vec<(&'static str, FontFamily, f32)>,
    /// The spacing that was set.
    pub spacing: Spacing,
}

/// The palette of a theme.
///
/// `System` has no context to resolve against, so it answers the dark
/// palette. [`apply`] resolves it against the context it is given.
pub fn palette(choice: ThemeChoice) -> Palette {
    match choice {
        ThemeChoice::Dark => DARK,
        ThemeChoice::Light => LIGHT,
        ThemeChoice::System => DARK,
    }
}

/// Apply a theme to a context.
///
/// Both of egui's themes are set, so that a later switch is consistent, and
/// the preference of the user is set so that egui paints with it. The report
/// of what was changed is returned, so that the caller can log it.
pub fn apply(ctx: &egui::Context, choice: ThemeChoice) -> ThemeApplied {
    let theme = match choice {
        ThemeChoice::Dark => Theme::Dark,
        ThemeChoice::Light => Theme::Light,
        // The system theme is what the operating system asks for. Without
        // one, the theme that is in effect is kept.
        ThemeChoice::System => ctx.system_theme().unwrap_or_else(|| ctx.theme()),
    };
    let dark_palette = palette(ThemeChoice::Dark);
    let light_palette = palette(ThemeChoice::Light);

    ctx.set_style_of(Theme::Dark, style_for(&dark_palette, Theme::Dark));
    ctx.set_style_of(Theme::Light, style_for(&light_palette, Theme::Light));
    ctx.set_theme(choice.preference());

    ThemeApplied {
        theme: match theme {
            Theme::Dark => "Dark",
            Theme::Light => "Light",
        },
        text_styles: TEXT_STYLES
            .iter()
            .map(|(name, _, family, size)| (*name, family.clone(), *size))
            .collect(),
        spacing: SPACING,
    }
}

/// The style of one theme: the colours of the palette, the text styles and
/// the spacing.
fn style_for(palette: &Palette, theme: Theme) -> egui::Style {
    let mut style = theme.default_style();
    for (_, text_style, family, size) in TEXT_STYLES.iter() {
        style
            .text_styles
            .insert(text_style.clone(), FontId::new(*size, family.clone()));
    }
    style.spacing.item_spacing = egui::vec2(SPACING.item_spacing.0, SPACING.item_spacing.1);
    style.spacing.button_padding = egui::vec2(SPACING.button_padding.0, SPACING.button_padding.1);
    style.spacing.interact_size = egui::vec2(SPACING.interact_size.0, SPACING.interact_size.1);
    // A popup is bounded by this on the frame it first appears, and it keeps
    // that size for good: see `POPUP_AREA_HEIGHT`.
    style.spacing.default_area_size.y = POPUP_AREA_HEIGHT;
    style.visuals = visuals_for(palette, theme == Theme::Dark);
    style
}

/// The visuals of one palette.
///
/// Every widget is drawn with the same small radius, and what the pointer
/// touches lights up in the accent: the line of a hovered or pressed widget
/// and the cursor of a text are the brightest thing on the screen.
fn visuals_for(palette: &Palette, dark: bool) -> egui::Visuals {
    let mut visuals = if dark {
        egui::Visuals::dark()
    } else {
        egui::Visuals::light()
    };
    let radius = egui::Rounding::same(RADIUS);
    visuals.panel_fill = palette.background;
    visuals.window_fill = palette.panel;
    visuals.faint_bg_color = palette.background;
    visuals.extreme_bg_color = palette.background;
    visuals.hyperlink_color = palette.accent;
    visuals.warn_fg_color = palette.warn;
    visuals.error_fg_color = palette.error;
    visuals.selection.bg_fill = Color32::from_rgba_unmultiplied(
        palette.accent.r(),
        palette.accent.g(),
        palette.accent.b(),
        70,
    );
    visuals.selection.stroke.color = palette.accent;
    visuals.text_cursor.stroke.color = palette.accent;
    visuals.window_rounding = radius;
    visuals.menu_rounding = radius;
    visuals.window_stroke = egui::Stroke::new(1.0_f32, palette.line);
    // A panel is a box of its own: the colour of a panel, the line of the
    // theme and the radius every widget of the theme is drawn with.
    visuals.widgets.noninteractive.bg_fill = palette.panel;
    visuals.widgets.noninteractive.bg_stroke = egui::Stroke::new(1.0_f32, palette.line);
    visuals.widgets.noninteractive.fg_stroke.color = palette.text;
    visuals.widgets.noninteractive.rounding = radius;
    visuals.widgets.inactive.bg_fill = palette.background;
    visuals.widgets.inactive.bg_stroke = egui::Stroke::new(1.0_f32, palette.line);
    visuals.widgets.inactive.fg_stroke.color = palette.dim;
    visuals.widgets.inactive.rounding = radius;
    visuals.widgets.hovered.bg_fill = palette.panel;
    visuals.widgets.hovered.bg_stroke = egui::Stroke::new(1.0_f32, palette.accent);
    visuals.widgets.hovered.fg_stroke.color = palette.text;
    visuals.widgets.hovered.rounding = radius;
    // egui paints "strong" text with the colour of an active widget, so the
    // foreground of an active widget is the colour of every strong label of
    // the product — the product name, the model that is ready, the title of
    // a trace and the titles of its panels. A dark foreground on the accent
    // fill keeps a pressed button readable, but it would paint every strong
    // label in the colour of the background. The fill is the background and
    // the foreground is the text, so both a pressed button and a strong label
    // are readable, and the accent moves to the outline that says "pressed".
    visuals.widgets.active.bg_fill = palette.background;
    visuals.widgets.active.bg_stroke = egui::Stroke::new(1.5_f32, palette.accent);
    visuals.widgets.active.fg_stroke.color = palette.text;
    visuals.widgets.active.rounding = radius;
    visuals.widgets.open.bg_fill = palette.panel;
    visuals.widgets.open.bg_stroke = egui::Stroke::new(1.0_f32, palette.line);
    visuals.widgets.open.fg_stroke.color = palette.text;
    visuals.widgets.open.rounding = radius;
    visuals
}

/// The frame of a panel of the product.
///
/// A panel is a box: it is filled with the colour of a panel and drawn with
/// the line of the theme, so the panels of the window read as the parts of
/// one instrument.
pub fn panel(style: &egui::Style, palette: &Palette) -> egui::Frame {
    egui::Frame::group(style)
        .fill(palette.panel)
        .stroke(egui::Stroke::new(1.0_f32, palette.line))
        .rounding(egui::Rounding::same(RADIUS))
}

/// The WCAG relative-luminance contrast ratio between two colours.
///
/// The relative luminance of each colour is computed, and the ratio of the
/// lighter one to the darker one is returned: `(L1 + 0.05) / (L2 + 0.05)`,
/// with `L2` the lighter colour. The ratio is at least 1.
pub fn contrast_ratio(a: Color32, b: Color32) -> f32 {
    let first = relative_luminance(a);
    let second = relative_luminance(b);
    let (lighter, darker) = if first >= second {
        (first, second)
    } else {
        (second, first)
    };
    (lighter + 0.05) / (darker + 0.05)
}

/// The relative luminance of a colour, as WCAG 2.1 defines it.
///
/// The alpha of the colour is not read: every colour of the theme is
/// opaque, and a colour that is not is read as the colour it carries.
fn relative_luminance(color: Color32) -> f32 {
    fn channel(value: u8) -> f32 {
        let value = f32::from(value) / 255.0;
        if value <= 0.03928 {
            value / 12.92
        } else {
            ((value + 0.055) / 1.055).powf(2.4)
        }
    }
    0.2126 * channel(color.r()) + 0.7152 * channel(color.g()) + 0.0722 * channel(color.b())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_text_contrasts_with_the_background() {
        for choice in [ThemeChoice::Dark, ThemeChoice::Light] {
            let p = palette(choice);
            assert!(contrast_ratio(p.text, p.background) >= 4.5,
                "{choice:?} text contrast is too low");
            assert!(contrast_ratio(p.error, p.background) >= 3.0);
        }
    }

    #[test]
    fn every_colour_of_a_palette_is_readable_against_its_background() {
        for choice in [ThemeChoice::Dark, ThemeChoice::Light] {
            let p = palette(choice);
            for (name, colour) in [
                ("text", p.text),
                ("dim", p.dim),
                ("accent", p.accent),
                ("ok", p.ok),
                ("warn", p.warn),
                ("error", p.error),
            ] {
                assert!(
                    contrast_ratio(colour, p.background) >= 4.5,
                    "{choice:?} {name} contrast is too low"
                );
            }
            assert!(
                contrast_ratio(p.panel, p.background) >= 1.0,
                "{choice:?} panel contrast is impossible"
            );
        }
    }

    #[test]
    fn strong_text_is_readable() {
        // egui paints strong text with the colour of an active widget, so a
        // theme that gives an active widget a dark foreground paints every
        // strong label in the colour of the background. The tests of the
        // palette alone cannot see that: this one looks at the visuals.
        for choice in [ThemeChoice::Dark, ThemeChoice::Light] {
            let p = palette(choice);
            let visuals = visuals_for(&p, choice == ThemeChoice::Dark);
            let strong = visuals.strong_text_color();
            assert!(
                contrast_ratio(strong, p.panel) >= 4.5,
                "{choice:?} strong text {strong:?} is not readable on the panel {:?}",
                p.panel
            );
            // The same foreground is painted on a pressed button.
            assert!(
                contrast_ratio(strong, visuals.widgets.active.bg_fill) >= 4.5,
                "{choice:?} a pressed button is not readable"
            );
        }
    }

    #[test]
    fn the_contrast_ratio_is_the_one_wcag_defines() {
        let black = Color32::from_rgb(0, 0, 0);
        let white = Color32::from_rgb(255, 255, 255);
        assert!((contrast_ratio(black, white) - 21.0).abs() < 0.001);
        assert!((contrast_ratio(white, black) - 21.0).abs() < 0.001);
        assert!((contrast_ratio(black, black) - 1.0).abs() < 0.001);
    }

    #[test]
    fn a_theme_is_read_from_its_name() {
        assert_eq!(ThemeChoice::parse("Dark"), Some(ThemeChoice::Dark));
        assert_eq!(ThemeChoice::parse("light"), Some(ThemeChoice::Light));
        assert_eq!(ThemeChoice::parse(" SYSTEM "), Some(ThemeChoice::System));
        assert_eq!(ThemeChoice::parse("nope"), None);
        assert_eq!(ThemeChoice::parse(""), None);
    }

    #[test]
    fn a_theme_is_written_back_as_its_name() {
        for choice in [ThemeChoice::Dark, ThemeChoice::Light, ThemeChoice::System] {
            assert_eq!(ThemeChoice::parse(choice.name()), Some(choice));
        }
    }

    #[test]
    fn the_theme_is_applied_to_a_context() {
        let ctx = egui::Context::default();
        let applied = apply(&ctx, ThemeChoice::Light);
        assert_eq!(applied.theme, "Light");
        assert_eq!(ctx.theme(), Theme::Light);
        let style = ctx.style();
        let heading = style.text_styles.get(&TextStyle::Heading).unwrap();
        assert_eq!(heading.size, 20.0);
        assert_eq!(style.spacing.item_spacing, egui::vec2(8.0, 6.0));
    }

    /// A popup is an area, and an area keeps the size it was given on its
    /// first frame. That first frame is bounded by `default_area_size`, so a
    /// popup whose list is taller than that can never grow into its list,
    /// whatever maximum height its dropdown asks for: the rows past the bound
    /// stay behind a scroll for ever.
    #[test]
    fn a_popup_may_be_as_tall_as_the_list_it_shows() {
        for (choice, theme) in [
            (ThemeChoice::Dark, Theme::Dark),
            (ThemeChoice::Light, Theme::Light),
        ] {
            let style = style_for(&palette(choice), theme);
            assert!(
                style.spacing.default_area_size.y >= POPUP_AREA_HEIGHT,
                "{choice:?}: a popup is bounded by {} on its first frame",
                style.spacing.default_area_size.y
            );
        }
    }

    #[test]
    fn the_report_names_the_text_styles_it_set() {
        let ctx = egui::Context::default();
        let applied = apply(&ctx, ThemeChoice::Dark);
        assert_eq!(applied.theme, "Dark");
        assert_eq!(applied.text_styles.len(), TEXT_STYLES.len());
        assert!(applied
            .text_styles
            .iter()
            .any(|(name, _, size)| *name == "Body" && *size == 14.0));
        assert_eq!(applied.spacing, SPACING);
    }

    #[test]
    fn a_panel_is_a_box_with_a_line_of_its_own() {
        // A panel that is only a line around nothing reads as a form, not as
        // an instrument: it is filled with the colour of a panel and drawn
        // with the line of the theme.
        for (choice, theme) in [
            (ThemeChoice::Dark, Theme::Dark),
            (ThemeChoice::Light, Theme::Light),
        ] {
            let p = palette(choice);
            let style = style_for(&p, theme);
            let frame = panel(&style, &p);
            assert_eq!(frame.fill, p.panel, "{choice:?}");
            assert_eq!(frame.stroke.color, p.line, "{choice:?}");
            assert!(frame.stroke.width > 0.0, "{choice:?}");
        }
    }

    #[test]
    fn the_line_of_a_panel_is_seen_against_the_background_and_the_panel() {
        for choice in [ThemeChoice::Dark, ThemeChoice::Light] {
            let p = palette(choice);
            assert!(
                contrast_ratio(p.line, p.background) >= 1.2,
                "{choice:?} the line is lost in the background"
            );
            assert!(
                contrast_ratio(p.line, p.panel) >= 1.2,
                "{choice:?} the line is lost in the panel"
            );
        }
    }

    #[test]
    fn every_widget_of_the_theme_shares_one_small_radius() {
        // One radius for every widget is what makes the window read as one
        // instrument instead of a set of parts.
        for (choice, theme) in [
            (ThemeChoice::Dark, Theme::Dark),
            (ThemeChoice::Light, Theme::Light),
        ] {
            let visuals = visuals_for(&palette(choice), theme == Theme::Dark);
            let radius = egui::Rounding::same(RADIUS);
            assert_eq!(visuals.widgets.noninteractive.rounding, radius, "{choice:?}");
            assert_eq!(visuals.widgets.inactive.rounding, radius, "{choice:?}");
            assert_eq!(visuals.widgets.hovered.rounding, radius, "{choice:?}");
            assert_eq!(visuals.widgets.active.rounding, radius, "{choice:?}");
            assert_eq!(visuals.widgets.open.rounding, radius, "{choice:?}");
            assert_eq!(visuals.window_rounding, radius, "{choice:?}");
        }
    }

    #[test]
    fn what_the_pointer_touches_lights_up_in_the_accent() {
        for (choice, theme) in [
            (ThemeChoice::Dark, Theme::Dark),
            (ThemeChoice::Light, Theme::Light),
        ] {
            let p = palette(choice);
            let visuals = visuals_for(&p, theme == Theme::Dark);
            assert_eq!(visuals.widgets.hovered.bg_stroke.color, p.accent, "{choice:?}");
            assert_eq!(visuals.widgets.active.bg_stroke.color, p.accent, "{choice:?}");
            assert_eq!(visuals.text_cursor.stroke.color, p.accent, "{choice:?}");
            assert_eq!(visuals.selection.stroke.color, p.accent, "{choice:?}");
        }
    }

    #[test]
    fn the_buttons_and_the_headings_are_written_in_the_font_of_a_terminal() {
        // The families are egui's own, so nothing is bundled: the monospace
        // family is the one a terminal writes in.
        let style = style_for(&palette(ThemeChoice::Dark), Theme::Dark);
        assert_eq!(
            style.text_styles[&TextStyle::Button].family,
            FontFamily::Monospace
        );
        assert_eq!(
            style.text_styles[&TextStyle::Heading].family,
            FontFamily::Monospace
        );
        assert_eq!(
            style.text_styles[&TextStyle::Body].family,
            FontFamily::Proportional
        );
    }
}
