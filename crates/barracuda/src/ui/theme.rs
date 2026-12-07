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
    /// The colour of a warning.
    pub warn: Color32,
    /// The colour of a failure.
    pub error: Color32,
}

/// The dark palette.
const DARK: Palette = Palette {
    background: Color32::from_rgb(20, 23, 28),
    panel: Color32::from_rgb(28, 32, 39),
    text: Color32::from_rgb(232, 236, 242),
    dim: Color32::from_rgb(152, 162, 179),
    accent: Color32::from_rgb(76, 154, 255),
    warn: Color32::from_rgb(229, 161, 58),
    error: Color32::from_rgb(255, 107, 107),
};

/// The light palette.
const LIGHT: Palette = Palette {
    background: Color32::from_rgb(255, 255, 255),
    panel: Color32::from_rgb(242, 244, 247),
    text: Color32::from_rgb(26, 29, 35),
    dim: Color32::from_rgb(91, 100, 114),
    accent: Color32::from_rgb(31, 111, 235),
    warn: Color32::from_rgb(150, 96, 0),
    error: Color32::from_rgb(192, 38, 38),
};

/// The text styles of the theme: the name, the egui style, the family and
/// the size in points.
///
/// The families are egui's own. No font is bundled, so the binary carries no
/// font licence question.
const TEXT_STYLES: [(&str, TextStyle, FontFamily, f32); 5] = [
    (
        "Heading",
        TextStyle::Heading,
        FontFamily::Proportional,
        20.0,
    ),
    ("Body", TextStyle::Body, FontFamily::Proportional, 14.0),
    (
        "Button",
        TextStyle::Button,
        FontFamily::Proportional,
        14.0,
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
    style.visuals = visuals_for(palette, theme == Theme::Dark);
    style
}

/// The visuals of one palette.
fn visuals_for(palette: &Palette, dark: bool) -> egui::Visuals {
    let mut visuals = if dark {
        egui::Visuals::dark()
    } else {
        egui::Visuals::light()
    };
    visuals.panel_fill = palette.panel;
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
    visuals.widgets.noninteractive.bg_fill = palette.panel;
    visuals.widgets.noninteractive.fg_stroke.color = palette.text;
    visuals.widgets.inactive.bg_fill = palette.panel;
    visuals.widgets.inactive.fg_stroke.color = palette.dim;
    visuals.widgets.hovered.bg_fill = palette.panel;
    visuals.widgets.hovered.fg_stroke.color = palette.text;
    // egui paints "strong" text with the colour of an active widget, so the
    // foreground of an active widget is the colour of every strong label of
    // the product — the product name, the model that is ready, the title of
    // a trace and the titles of its panels. A dark foreground on the accent
    // fill keeps a pressed button readable, but it would paint every strong
    // label in the colour of the background. The fill is the background and
    // the foreground is the text, so both a pressed button and a strong label
    // are readable, and the accent moves to the outline that says "pressed".
    visuals.widgets.active.bg_fill = palette.background;
    visuals.widgets.active.bg_stroke = egui::Stroke::new(1.0_f32, palette.accent);
    visuals.widgets.active.fg_stroke.color = palette.text;
    visuals.widgets.open.bg_fill = palette.panel;
    visuals.widgets.open.fg_stroke.color = palette.text;
    visuals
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
}
