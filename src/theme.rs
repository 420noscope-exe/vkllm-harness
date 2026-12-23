// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Pasquale Nicola Popolizio
//! The app's look: the Popolo Technologies design system.
//!
//! iced derives every shade (`-weak`, `-strong` and so on) from the six base
//! colors below, and its own widgets already have the system's shapes and
//! states. What is left is here: the typefaces, and the few styles that
//! differ from iced's.

use iced::font::Family;
use iced::theme::Palette;
use iced::widget::{button, markdown};
use iced::{color, Color, Font, Theme};
use std::sync::LazyLock;

const PALETTE: Palette = Palette {
    background: color!(0x1a1b26),
    text: color!(0x9aa5ce),
    primary: color!(0xa730df),
    success: color!(0x9ece6a),
    warning: color!(0xe0af68),
    danger: color!(0xf7768e),
};

/// Built into the program, so that it looks the same on every system.
pub const FONT_FILES: [&[u8]; 5] = [
    include_bytes!("../assets/fonts/OpenSans-Regular.ttf"),
    include_bytes!("../assets/fonts/OpenSans-Bold.ttf"),
    include_bytes!("../assets/fonts/OpenSans-Italic.ttf"),
    include_bytes!("../assets/fonts/OpenSans-BoldItalic.ttf"),
    include_bytes!("../assets/fonts/NotoSansMono-Regular.ttf"),
];

pub const SANS: Font = Font { family: Family::Name("Open Sans"), ..Font::DEFAULT };
/// Commands, tool output and code.
pub const MONO: Font = Font { family: Family::Name("Noto Sans Mono"), ..Font::DEFAULT };

pub fn theme() -> Theme {
    static THEME: LazyLock<Theme> = LazyLock::new(|| Theme::custom("Popolo Technologies", PALETTE));
    THEME.clone()
}

/// How replies are drawn.
pub fn markdown_settings(theme: &Theme) -> markdown::Settings {
    let mut settings = markdown::Settings::from(theme);
    settings.style.font = SANS;
    settings.style.inline_code_font = MONO;
    settings.style.code_block_font = MONO;
    settings
}

/// A text button on a filled surface, in that surface's own text color.
pub fn button_on_fill(text_color: Color) -> impl Fn(&Theme, button::Status) -> button::Style {
    move |_, status| button::Style {
        text_color: match status {
            button::Status::Hovered => text_color.scale_alpha(0.8),
            button::Status::Disabled => text_color.scale_alpha(0.5),
            _ => text_color,
        },
        ..button::Style::default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The shades iced derives are the ones the design system lists.
    #[test]
    fn shades_match_the_design_system() {
        let theme = theme();
        let p = theme.extended_palette();
        for (pair, fill, text) in [
            (p.background.base, 0x1a1b26, 0x9aa5ce),
            (p.background.weakest, 0x202230, 0x9aa5ce),
            (p.background.weak, 0x303249, 0xb6c4fa),
            (p.background.strong, 0x3c3e5b, 0xd2e4ff),
            (p.background.strongest, 0x494b6f, 0xd2e4ff),
            (p.primary.base, 0xa730df, 0xfcf9fe),
            (p.primary.weak, 0x8529b3, 0xfbf9fc),
            (p.primary.strong, 0xd800ff, 0x34003f),
            (p.secondary.base, 0x606689, 0xfafafb),
            (p.secondary.strong, 0x7076a4, 0x161825),
            (p.success.base, 0x9ece6a, 0x233114),
            (p.warning.base, 0xe0af68, 0x362814),
            (p.danger.base, 0xf7768e, 0x3d181f),
            (p.danger.strong, 0xd45670, 0x330f16),
        ] {
            for (got, want) in [(pair.color, fill), (pair.text, text)] {
                let [r, g, b, _] = got.into_rgba8();
                for (got, shift) in [(r, 16), (g, 8), (b, 0)] {
                    let want = (want >> shift) as u8;
                    assert!(got.abs_diff(want) <= 1, "#{r:02x}{g:02x}{b:02x} isn't close to #{fill:06x}/#{text:06x}");
                }
            }
        }
    }
}
