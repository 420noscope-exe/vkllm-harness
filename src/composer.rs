// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Pasquale Nicola Popolizio
//! The message box: it grows with its text, then scrolls with a scrollbar.
//!
//! iced's `text_editor` can scroll by itself, but it has no scrollbar and
//! measures its height from the lines it currently shows, so a box that fits
//! its text changes height while scrolling. Here the editor is always laid
//! out at full height inside a `scrollable`, and [`Composer`] adds what that
//! leaves out: a frame that stays put, and a view that follows the caret.

use iced::advanced::text::{Paragraph as _, Renderer as _};
use iced::advanced::widget::operation::{Focusable, Scrollable};
use iced::advanced::widget::operation::scrollable::AbsoluteOffset;
use iced::advanced::widget::{tree, Id, Operation, Tree, Widget};
use iced::advanced::{layout, mouse, overlay, renderer, text as core_text, Clipboard, Layout, Renderer as _, Shell};
use iced::widget::{container, scrollable, text, text_editor};
use iced::{alignment, window, Background, Border, Color, Element, Event, Fill, Length, Rectangle, Renderer, Size, Theme, Vector};

/// How tall the box grows before its text scrolls, about eight lines.
const MAX_HEIGHT: f32 = 191.0;
const PADDING: f32 = 12.0;
const WRAPPING: text::Wrapping = text::Wrapping::WordOrGlyph;

/// A message box: Enter sends, Shift+Enter starts a new line. `submit` is
/// `None` while there is nothing to send.
pub fn composer<'a, Message: Clone + 'a>(
    placeholder: &'a str,
    content: &'a text_editor::Content,
    on_action: fn(text_editor::Action) -> Message,
    submit: Option<Message>,
) -> Element<'a, Message> {
    let editor = text_editor(content)
        .placeholder(placeholder)
        .on_action(on_action)
        .key_binding(move |press| binding(press, content.selection().is_some(), submit.clone()))
        .wrapping(WRAPPING)
        .padding(PADDING)
        // `Composer` draws the frame, so that it doesn't scroll away.
        .style(|theme, status| text_editor::Style {
            background: Background::Color(Color::TRANSPARENT),
            border: Border::default(),
            ..text_editor::default(theme, status)
        });
    // Slim enough to fit in the padding, beside the text and inside the frame.
    let scrollbar = scrollable::Scrollbar::new().width(6).scroller_width(6).margin(3);
    let view = scrollable(editor).direction(scrollable::Direction::Vertical(scrollbar));
    Element::new(Composer { content, inner: container(view).width(Fill).max_height(MAX_HEIGHT).into() })
}

/// What a key press does in the box.
fn binding<Message>(
    press: text_editor::KeyPress,
    has_selection: bool,
    submit: Option<Message>,
) -> Option<text_editor::Binding<Message>> {
    use iced::keyboard::{key::Named, Key};
    use text_editor::{Binding, Motion};

    if !matches!(press.status, text_editor::Status::Focused { .. }) {
        return None;
    }
    match press.key {
        Key::Named(Named::Enter) if press.modifiers.shift() => Some(Binding::Enter),
        Key::Named(Named::Enter) => submit.map(Binding::Custom),
        // The editor has no word delete of its own, unlike a text input.
        Key::Named(Named::Backspace) if press.modifiers.jump() && !has_selection => {
            Some(Binding::Sequence(vec![Binding::Select(Motion::WordLeft), Binding::Backspace]))
        }
        Key::Named(Named::Delete) if press.modifiers.jump() && !has_selection => {
            Some(Binding::Sequence(vec![Binding::Select(Motion::WordRight), Binding::Delete]))
        }
        _ => Binding::from_key_press(press),
    }
}

struct Composer<'a, Message> {
    content: &'a text_editor::Content,
    inner: Element<'a, Message>,
}

#[derive(Default)]
struct State {
    /// Where the caret was when the view last followed it.
    caret: Option<text_editor::Position>,
    focused: bool,
}

/// Looks at the editor and the scrollable inside the box, and adjusts them.
#[derive(Default)]
struct Adjust {
    /// The text up to the caret, when the view should follow it.
    follow: Option<String>,
    refocus: bool,
    focused: bool,
    size: iced::Pixels,
    font: iced::Font,
}

impl Operation for Adjust {
    fn traverse(&mut self, operate: &mut dyn FnMut(&mut dyn Operation)) {
        operate(self);
    }

    fn scrollable(
        &mut self,
        _id: Option<&Id>,
        bounds: Rectangle,
        content_bounds: Rectangle,
        translation: Vector,
        state: &mut dyn Scrollable,
    ) {
        let Some(before_caret) = self.follow.take() else { return };
        let line_height = text::LineHeight::default();
        let paragraph = <Renderer as core_text::Renderer>::Paragraph::with_text(core_text::Text {
            content: &before_caret,
            bounds: Size::new(content_bounds.width - 2.0 * PADDING, f32::INFINITY),
            size: self.size,
            line_height,
            font: self.font,
            align_x: core_text::Alignment::Default,
            align_y: alignment::Vertical::Top,
            shaping: text::Shaping::Advanced,
            wrapping: WRAPPING,
        });
        // The caret's line, with the padding above and below it.
        let bottom = paragraph.min_height() + 2.0 * PADDING;
        let top = bottom - line_height.to_absolute(self.size).0 - 2.0 * PADDING;
        let y = if top < translation.y {
            top - translation.y
        } else {
            (bottom - translation.y - bounds.height).max(0.0)
        };
        if y != 0.0 {
            state.scroll_by(AbsoluteOffset { x: 0.0, y }, bounds, content_bounds);
        }
    }

    fn focusable(&mut self, _id: Option<&Id>, _bounds: Rectangle, state: &mut dyn Focusable) {
        if self.refocus && !state.is_focused() {
            state.focus();
        }
        self.focused = state.is_focused();
    }
}

/// The text up to the caret, and on to the end of the word it is in, so that
/// it wraps the way the whole text does.
fn text_to_caret(content: &text_editor::Content, caret: text_editor::Position) -> String {
    let mut before = String::new();
    for line in content.lines().take(caret.line) {
        before.push_str(&line.text);
        before.push('\n');
    }
    let line = content.line(caret.line).map(|l| l.text.into_owned()).unwrap_or_default();
    let (start, rest) = line.split_at(line.floor_char_boundary(caret.column));
    before.push_str(start);
    before.push_str(rest.split(char::is_whitespace).next().unwrap_or_default());
    if start.is_empty() && !before.ends_with(|c| c != '\n') {
        // An empty last line would not be counted.
        before.push('x');
    }
    before
}

impl<Message> Composer<'_, Message> {
    fn adjust(&mut self, tree: &mut Tree, layout: Layout<'_>, renderer: &Renderer, mut adjust: Adjust) -> Adjust {
        adjust.size = renderer.default_size();
        adjust.font = renderer.default_font();
        self.inner.as_widget_mut().operate(&mut tree.children[0], layout, renderer, &mut adjust);
        adjust
    }
}

impl<Message> Widget<Message, Theme, Renderer> for Composer<'_, Message> {
    fn tag(&self) -> tree::Tag {
        tree::Tag::of::<State>()
    }

    fn state(&self) -> tree::State {
        tree::State::new(State::default())
    }

    fn children(&self) -> Vec<Tree> {
        vec![Tree::new(&self.inner)]
    }

    fn diff(&self, tree: &mut Tree) {
        tree.diff_children(std::slice::from_ref(&self.inner));
    }

    fn size(&self) -> Size<Length> {
        self.inner.as_widget().size()
    }

    fn layout(&mut self, tree: &mut Tree, renderer: &Renderer, limits: &layout::Limits) -> layout::Node {
        self.inner.as_widget_mut().layout(&mut tree.children[0], renderer, limits)
    }

    fn operate(&mut self, tree: &mut Tree, layout: Layout<'_>, renderer: &Renderer, operation: &mut dyn Operation) {
        self.inner.as_widget_mut().operate(&mut tree.children[0], layout, renderer, operation);
    }

    fn update(
        &mut self,
        tree: &mut Tree,
        event: &Event,
        layout: Layout<'_>,
        cursor: mouse::Cursor,
        renderer: &Renderer,
        clipboard: &mut dyn Clipboard,
        shell: &mut Shell<'_, Message>,
        viewport: &Rectangle,
    ) {
        if let Event::Window(window::Event::RedrawRequested(_)) = event {
            // The layout is up to date now, so the caret can be followed.
            let caret = self.content.cursor().position;
            let moved = tree.state.downcast_ref::<State>().caret != Some(caret);
            let follow = moved.then(|| text_to_caret(self.content, caret));
            let focused = self.adjust(tree, layout, renderer, Adjust { follow, ..Adjust::default() }).focused;
            let state = tree.state.downcast_mut::<State>();
            state.caret = Some(caret);
            state.focused = focused;
        }

        self.inner.as_widget_mut().update(
            &mut tree.children[0],
            event,
            layout,
            cursor,
            renderer,
            clipboard,
            shell,
            viewport,
        );

        // Pressing the scrollbar must not take the focus off the text.
        if matches!(event, Event::Mouse(mouse::Event::ButtonPressed(mouse::Button::Left)))
            && tree.state.downcast_ref::<State>().focused
            && cursor.is_over(layout.bounds())
        {
            self.adjust(tree, layout, renderer, Adjust { refocus: true, ..Adjust::default() });
        }
    }

    fn draw(
        &self,
        tree: &Tree,
        renderer: &mut Renderer,
        theme: &Theme,
        style: &renderer::Style,
        layout: Layout<'_>,
        cursor: mouse::Cursor,
        viewport: &Rectangle,
    ) {
        let is_hovered = cursor.is_over(layout.bounds());
        let status = if tree.state.downcast_ref::<State>().focused {
            text_editor::Status::Focused { is_hovered }
        } else if is_hovered {
            text_editor::Status::Hovered
        } else {
            text_editor::Status::Active
        };
        let frame = text_editor::default(theme, status);
        renderer.fill_quad(
            renderer::Quad { bounds: layout.bounds(), border: frame.border, ..renderer::Quad::default() },
            frame.background,
        );
        self.inner.as_widget().draw(&tree.children[0], renderer, theme, style, layout, cursor, viewport);
    }

    fn mouse_interaction(
        &self,
        tree: &Tree,
        layout: Layout<'_>,
        cursor: mouse::Cursor,
        viewport: &Rectangle,
        renderer: &Renderer,
    ) -> mouse::Interaction {
        self.inner.as_widget().mouse_interaction(&tree.children[0], layout, cursor, viewport, renderer)
    }

    fn overlay<'b>(
        &'b mut self,
        tree: &'b mut Tree,
        layout: Layout<'b>,
        renderer: &Renderer,
        viewport: &Rectangle,
        translation: Vector,
    ) -> Option<overlay::Element<'b, Message, Theme, Renderer>> {
        self.inner.as_widget_mut().overlay(&mut tree.children[0], layout, renderer, viewport, translation)
    }
}

#[cfg(test)]
mod tests;
