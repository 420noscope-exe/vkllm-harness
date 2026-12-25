// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Pasquale Nicola Popolizio
//! Text that can be selected with the mouse and copied, as in a web page.
//!
//! iced's own text widgets can't be selected. Here, [`Selectable`] draws a
//! piece of text just like iced's `rich_text`, and an [`Area`] around any
//! number of them turns mouse drags into one selection that can run across
//! paragraphs, code blocks and messages. [`markdown`] draws a parsed message
//! with iced's default look out of these pieces.

use iced::advanced::graphics::text::cosmic_text::{Affinity, Cursor};
use iced::advanced::graphics::text::Paragraph;
use iced::advanced::text::{self as core_text, Paragraph as _, Renderer as _, Span};
use iced::advanced::widget::{operation::Scrollable, tree, Id, Operation, Tree, Widget};
use iced::advanced::{layout, mouse, overlay, renderer, Clipboard, Layout, Renderer as _, Shell};
use iced::widget::markdown::{self, Catalog as _, HeadingLevel, Uri};
use iced::widget::{checkbox, column, container, row, scrollable, text};
use iced::{
    alignment, keyboard, padding, window, Background, Color, Element, Event, Fill, Font, Length, Pixels, Point, Rectangle,
    Renderer, Size, Theme, Vector,
};
use std::any::Any;

/// What a copied selection puts before a piece of text, unless the piece is
/// the first one in it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Break {
    /// A blank line: a new paragraph or message.
    #[default]
    Paragraph,
    /// A new line, or a space after a list marker on the same line.
    Line,
    /// A new line, or a tab after another cell of the same table row.
    Cell,
}

type Spans<'a> = Box<dyn AsRef<[Span<'a, Uri, Font>]> + 'a>;

/// A piece of text that can be selected inside an [`Area`].
pub struct Selectable<'a, Message> {
    spans: Spans<'a>,
    size: Option<Pixels>,
    font: Option<Font>,
    width: Length,
    align_x: core_text::Alignment,
    style: fn(&Theme) -> text::Style,
    before: Break,
    on_link: Option<fn(Uri) -> Message>,
}

/// A plain piece of selectable text.
pub fn plain<'a, Message>(content: impl core_text::IntoFragment<'a>) -> Selectable<'a, Message> {
    rich([Span::new(content)])
}

/// A piece of selectable text made of styled spans.
pub fn rich<'a, Message>(spans: impl AsRef<[Span<'a, Uri, Font>]> + 'a) -> Selectable<'a, Message> {
    Selectable {
        spans: Box::new(spans),
        size: None,
        font: None,
        width: Length::Shrink,
        align_x: core_text::Alignment::Default,
        style: text::default,
        before: Break::default(),
        on_link: None,
    }
}

impl<Message> Selectable<'_, Message> {
    pub fn size(mut self, size: impl Into<Pixels>) -> Self {
        self.size = Some(size.into());
        self
    }

    pub fn font(mut self, font: Font) -> Self {
        self.font = Some(font);
        self
    }

    pub fn style(mut self, style: fn(&Theme) -> text::Style) -> Self {
        self.style = style;
        self
    }

    fn width(mut self, width: impl Into<Length>) -> Self {
        self.width = width.into();
        self
    }

    fn align_x(mut self, align_x: impl Into<core_text::Alignment>) -> Self {
        self.align_x = align_x.into();
        self
    }

    fn before(mut self, before: Break) -> Self {
        self.before = before;
        self
    }

    fn on_link(mut self, on_link: fn(Uri) -> Message) -> Self {
        self.on_link = Some(on_link);
        self
    }
}

/// The laid out text of a [`Selectable`], and which part of it is selected.
#[derive(Default)]
struct Piece {
    spans: Vec<Span<'static, Uri, Font>>,
    paragraph: Paragraph,
    before: Break,
    selected: Option<(Cursor, Cursor)>,
    hovered_link: Option<usize>,
    pressed_link: Option<usize>,
}

impl Piece {
    /// Where the text starts inside `bounds`.
    fn origin(&self, bounds: Rectangle) -> Point {
        bounds.anchor(self.paragraph.min_bounds(), self.paragraph.align_x(), self.paragraph.align_y())
    }

    /// The place in the text closest to a point.
    fn hit(&self, bounds: Rectangle, point: Point) -> (usize, usize) {
        let at = point - self.origin(bounds);
        let cursor = if at.y < 0.0 { None } else { self.paragraph.buffer().hit(at.x, at.y) };
        cursor.map_or((0, 0), |c| (c.line, c.index))
    }

    fn line(&self, line: usize) -> &str {
        self.paragraph.buffer().lines.get(line).map_or("", |l| l.text())
    }

    /// The word around a place, or the single character there.
    fn word(&self, line: usize, index: usize) -> (usize, usize) {
        let text = self.line(line);
        let index = text.floor_char_boundary(index);
        let is_word = |c: char| c.is_alphanumeric() || c == '_';
        let (before, after) = text.split_at(index);
        let start = before.rfind(|c| !is_word(c)).map_or(0, |i| i + before[i..].chars().next().map_or(0, char::len_utf8));
        let end = index + after.find(|c| !is_word(c)).unwrap_or(after.len());
        if start < end {
            (start, end)
        } else {
            (index, index + after.chars().next().map_or(0, char::len_utf8))
        }
    }

    /// The text between two places.
    fn text(&self, from: Cursor, to: Cursor) -> String {
        let count = self.paragraph.buffer().lines.len();
        let mut out = String::new();
        for line in from.line..count.min(to.line.saturating_add(1)) {
            let text = self.line(line);
            let start = if line == from.line { text.floor_char_boundary(from.index) } else { 0 };
            let end = if line == to.line { text.floor_char_boundary(to.index) } else { text.len() };
            if line > from.line {
                out.push('\n');
            }
            out.push_str(text.get(start..end).unwrap_or_default());
        }
        out
    }
}

impl<Message> Widget<Message, Theme, Renderer> for Selectable<'_, Message> {
    fn tag(&self) -> tree::Tag {
        tree::Tag::of::<Piece>()
    }

    fn state(&self) -> tree::State {
        tree::State::new(Piece::default())
    }

    fn size(&self) -> Size<Length> {
        Size::new(self.width, Length::Shrink)
    }

    fn layout(&mut self, tree: &mut Tree, renderer: &Renderer, limits: &layout::Limits) -> layout::Node {
        let piece = tree.state.downcast_mut::<Piece>();
        piece.before = self.before;
        let spans = (*self.spans).as_ref();
        layout::sized(limits, self.width, Length::Shrink, |limits| {
            let wanted = core_text::Text {
                content: (),
                bounds: limits.max(),
                size: self.size.unwrap_or_else(|| renderer.default_size()),
                line_height: core_text::LineHeight::default(),
                font: self.font.unwrap_or_else(|| renderer.default_font()),
                align_x: self.align_x,
                align_y: alignment::Vertical::Top,
                shaping: core_text::Shaping::Advanced,
                wrapping: core_text::Wrapping::default(),
            };
            let changed = piece.spans != spans;
            match piece.paragraph.compare(wanted) {
                core_text::Difference::None if !changed => {}
                core_text::Difference::Bounds if !changed => piece.paragraph.resize(wanted.bounds),
                _ => {
                    piece.paragraph = Paragraph::with_spans(wanted.with_content(spans));
                    if changed {
                        piece.spans = spans.iter().cloned().map(Span::to_static).collect();
                    }
                }
            }
            piece.paragraph.min_bounds()
        })
    }

    fn operate(&mut self, tree: &mut Tree, layout: Layout<'_>, _renderer: &Renderer, operation: &mut dyn Operation) {
        operation.custom(None, layout.bounds(), tree.state.downcast_mut::<Piece>());
    }

    fn update(
        &mut self,
        tree: &mut Tree,
        event: &Event,
        layout: Layout<'_>,
        cursor: mouse::Cursor,
        _renderer: &Renderer,
        _clipboard: &mut dyn Clipboard,
        shell: &mut Shell<'_, Message>,
        _viewport: &Rectangle,
    ) {
        let Some(on_link) = self.on_link else { return };
        let piece = tree.state.downcast_mut::<Piece>();
        let spans = (*self.spans).as_ref();
        let link = |span: usize| spans.get(span).and_then(|s| s.link.clone());

        let origin = piece.origin(layout.bounds());
        let hovered = cursor
            .position_over(layout.bounds())
            .and_then(|p| piece.paragraph.hit_span(Point::ORIGIN + (p - origin)))
            .filter(|span| link(*span).is_some());
        if hovered != piece.hovered_link {
            piece.hovered_link = hovered;
            shell.request_redraw();
        }
        match event {
            Event::Mouse(mouse::Event::ButtonPressed(mouse::Button::Left)) => piece.pressed_link = hovered,
            Event::Mouse(mouse::Event::ButtonReleased(mouse::Button::Left)) => {
                let pressed = piece.pressed_link.take();
                // A drag that selected part of the link is not a click on it.
                if pressed == hovered
                    && piece.selected.is_none()
                    && let Some(uri) = hovered.and_then(link)
                {
                    shell.publish(on_link(uri));
                }
            }
            _ => {}
        }
    }

    fn mouse_interaction(
        &self,
        tree: &Tree,
        layout: Layout<'_>,
        cursor: mouse::Cursor,
        _viewport: &Rectangle,
        _renderer: &Renderer,
    ) -> mouse::Interaction {
        if tree.state.downcast_ref::<Piece>().hovered_link.is_some() {
            mouse::Interaction::Pointer
        } else if cursor.is_over(layout.bounds()) {
            mouse::Interaction::Text
        } else {
            mouse::Interaction::None
        }
    }

    fn draw(
        &self,
        tree: &Tree,
        renderer: &mut Renderer,
        theme: &Theme,
        defaults: &renderer::Style,
        layout: Layout<'_>,
        _cursor: mouse::Cursor,
        viewport: &Rectangle,
    ) {
        let bounds = layout.bounds();
        if !bounds.intersects(viewport) {
            return;
        }
        let piece = tree.state.downcast_ref::<Piece>();
        let color = (self.style)(theme).color.unwrap_or(defaults.text_color);
        let offset = piece.origin(bounds) - Point::ORIGIN;
        let mut fill = |bounds: Rectangle, border, background: Background| {
            renderer.fill_quad(renderer::Quad { bounds, border, ..Default::default() }, background);
        };

        // Span decorations, as iced's rich text draws them.
        for (index, span) in (*self.spans).as_ref().iter().enumerate() {
            // Always for links: their color alone is too faint to stand out.
            let underline = span.underline || span.link.is_some();
            if span.highlight.is_none() && !underline && !span.strikethrough {
                continue;
            }
            let size = span.size.unwrap_or_else(|| piece.paragraph.size());
            let line_height = span.line_height.unwrap_or_default().to_absolute(size);
            let baseline = size.0 + (line_height.0 - size.0) / 2.0;
            let line_color = span.color.unwrap_or(color);
            for region in piece.paragraph.span_bounds(index) {
                let region = region + offset;
                if let Some(highlight) = span.highlight {
                    fill(region.expand(span.padding), highlight.border, highlight.background);
                }
                let mut line = |y| {
                    let bounds = Rectangle { y: region.y + y, height: 1.0, ..region };
                    fill(bounds, Default::default(), line_color.into());
                };
                if underline {
                    line(baseline - size.0 * 0.08);
                }
                if span.strikethrough {
                    line(baseline - size.0 / 2.0);
                }
            }
        }

        if let Some((from, to)) = piece.selected {
            // Tinted with the text color, to show on any background.
            let tint = Color { a: 0.3, ..defaults.text_color };
            for run in piece.paragraph.buffer().layout_runs() {
                if let Some((x, width)) = run.highlight(from, to).filter(|(_, width)| *width > 0.0) {
                    let bounds = Rectangle { x, y: run.line_top, width, height: run.line_height };
                    fill(bounds + offset, Default::default(), tint.into());
                }
            }
        }

        renderer.fill_paragraph(&piece.paragraph, Point::ORIGIN + offset, color, *viewport);
    }
}

impl<'a, Message: 'a> From<Selectable<'a, Message>> for Element<'a, Message> {
    fn from(selectable: Selectable<'a, Message>) -> Self {
        Element::new(selectable)
    }
}

/// Lets the mouse select across every [`Selectable`] inside `content`, and
/// Ctrl+C copy the selection. The selection is dropped when `key` changes.
pub struct Area<'a, Message, Key> {
    key: Key,
    content: Element<'a, Message>,
}

pub fn area<'a, Message, Key>(key: Key, content: impl Into<Element<'a, Message>>) -> Area<'a, Message, Key> {
    Area { key, content: content.into() }
}

/// A place in an [`Area`]: piece, line and byte, in reading order.
type Place = (usize, usize, usize);

/// What a drag selects by, after one, two or three clicks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Unit {
    Character,
    Word,
    Line,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Selection {
    /// The character, word or line where the selection was started.
    anchor: (Place, Place),
    /// The one where the pointer is now.
    head: (Place, Place),
    unit: Unit,
}

impl Selection {
    fn range(&self) -> Option<(Place, Place)> {
        let (from, to) = (self.anchor.0.min(self.head.0), self.anchor.1.max(self.head.1));
        (from < to).then_some((from, to))
    }

    /// The selected part of one piece.
    fn within(&self, piece: usize) -> Option<(Cursor, Cursor)> {
        let (from, to) = self.range()?;
        if piece < from.0 || piece > to.0 {
            return None;
        }
        let start = if piece == from.0 { (from.1, from.2) } else { (0, 0) };
        let end = if piece == to.0 { (to.1, to.2) } else { (usize::MAX, 0) };
        (start < end).then(|| {
            (
                Cursor::new_with_affinity(start.0, start.1, Affinity::After),
                Cursor::new_with_affinity(end.0, end.1, Affinity::Before),
            )
        })
    }
}

struct AreaState<Key> {
    key: Key,
    selection: Option<Selection>,
    dragging: bool,
    last_click: Option<mouse::Click>,
    shift: bool,
}

/// Visits every [`Piece`] in reading order, with its number and its bounds
/// after any sideways scrolling.
struct Visit<F> {
    visit: F,
    index: usize,
    scrolled: Vector,
    /// Scrolling of the widget whose content is traversed next.
    entering: Vector,
}

impl<F: FnMut(usize, Rectangle, &mut Piece) + Send> Operation for Visit<F> {
    fn traverse(&mut self, operate: &mut dyn FnMut(&mut dyn Operation)) {
        let outer = self.scrolled;
        self.scrolled = outer + std::mem::take(&mut self.entering);
        operate(self);
        self.scrolled = outer;
    }

    fn scrollable(
        &mut self,
        _id: Option<&Id>,
        _bounds: Rectangle,
        _content_bounds: Rectangle,
        translation: Vector,
        _state: &mut dyn Scrollable,
    ) {
        self.entering = translation;
    }

    fn custom(&mut self, _id: Option<&Id>, bounds: Rectangle, state: &mut dyn Any) {
        if let Some(piece) = state.downcast_mut::<Piece>() {
            (self.visit)(self.index, bounds - self.scrolled, piece);
            self.index += 1;
        }
    }
}

impl<Message, Key> Area<'_, Message, Key> {
    fn visit(
        &mut self,
        tree: &mut Tree,
        layout: Layout<'_>,
        renderer: &Renderer,
        visit: impl FnMut(usize, Rectangle, &mut Piece) + Send,
    ) {
        let mut operation = Visit { visit, index: 0, scrolled: Vector::ZERO, entering: Vector::ZERO };
        self.content.as_widget_mut().operate(&mut tree.children[0], layout, renderer, &mut operation);
    }

    /// Tells each piece which part of it is selected.
    fn apply(&mut self, tree: &mut Tree, layout: Layout<'_>, renderer: &Renderer, selection: Option<Selection>) {
        self.visit(tree, layout, renderer, |i, _, piece| {
            piece.selected = selection.and_then(|s| s.within(i));
        });
    }

    /// The character, word or line closest to a point, and whether the point
    /// is right over its text.
    fn locate(
        &mut self,
        tree: &mut Tree,
        layout: Layout<'_>,
        renderer: &Renderer,
        point: Point,
        unit: Unit,
    ) -> Option<((Place, Place), bool)> {
        let mut closest: Option<((f32, f32), (Place, Place))> = None;
        self.visit(tree, layout, renderer, |i, bounds, piece| {
            let dy = (bounds.y - point.y).max(point.y - bounds.y - bounds.height).max(0.0);
            let dx = (bounds.x - point.x).max(point.x - bounds.x - bounds.width).max(0.0);
            if closest.is_some_and(|(distance, _)| distance <= (dy, dx)) {
                return;
            }
            let (line, index) = piece.hit(bounds, point);
            let (start, end) = match unit {
                Unit::Character => (index, index),
                Unit::Word => piece.word(line, index),
                Unit::Line => (0, piece.line(line).len()),
            };
            closest = Some(((dy, dx), ((i, line, start), (i, line, end))));
        });
        closest.map(|(distance, places)| (places, distance == (0.0, 0.0)))
    }

    /// The selected text, or `None` when nothing is selected.
    fn selected_text(&mut self, tree: &mut Tree, layout: Layout<'_>, renderer: &Renderer) -> Option<String> {
        let mut out: Option<String> = None;
        let mut previous = Rectangle::default();
        self.visit(tree, layout, renderer, |_, bounds, piece| {
            let Some((from, to)) = piece.selected else { return };
            let text = piece.text(from, to);
            match &mut out {
                None => out = Some(text),
                Some(out) => {
                    let same_row = bounds.x > previous.x
                        && bounds.y < previous.y + previous.height
                        && previous.y < bounds.y + bounds.height;
                    out.push_str(match (piece.before, same_row) {
                        (Break::Paragraph, _) => "\n\n",
                        (Break::Line, true) => " ",
                        (Break::Cell, true) => "\t",
                        (Break::Line | Break::Cell, false) => "\n",
                    });
                    out.push_str(&text);
                }
            }
            previous = bounds;
        });
        out.filter(|text| !text.is_empty())
    }
}

impl<Message, Key: Copy + PartialEq + 'static> Widget<Message, Theme, Renderer> for Area<'_, Message, Key> {
    fn tag(&self) -> tree::Tag {
        tree::Tag::of::<AreaState<Key>>()
    }

    fn state(&self) -> tree::State {
        tree::State::new(AreaState { key: self.key, selection: None, dragging: false, last_click: None, shift: false })
    }

    fn children(&self) -> Vec<Tree> {
        vec![Tree::new(&self.content)]
    }

    fn diff(&self, tree: &mut Tree) {
        let state = tree.state.downcast_mut::<AreaState<Key>>();
        if state.key != self.key {
            state.key = self.key;
            state.selection = None;
            state.dragging = false;
            state.last_click = None;
        }
        tree.diff_children(std::slice::from_ref(&self.content));
    }

    fn size(&self) -> Size<Length> {
        self.content.as_widget().size()
    }

    fn size_hint(&self) -> Size<Length> {
        self.content.as_widget().size_hint()
    }

    fn layout(&mut self, tree: &mut Tree, renderer: &Renderer, limits: &layout::Limits) -> layout::Node {
        let node = self.content.as_widget_mut().layout(&mut tree.children[0], renderer, limits);
        // The pieces may have changed, for example while a reply streams in.
        let selection = tree.state.downcast_ref::<AreaState<Key>>().selection;
        self.apply(tree, Layout::new(&node), renderer, selection);
        node
    }

    fn operate(&mut self, tree: &mut Tree, layout: Layout<'_>, renderer: &Renderer, operation: &mut dyn Operation) {
        self.content.as_widget_mut().operate(&mut tree.children[0], layout, renderer, operation);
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
        self.content.as_widget_mut().update(
            &mut tree.children[0],
            event,
            layout,
            cursor,
            renderer,
            clipboard,
            shell,
            viewport,
        );

        let state = tree.state.downcast_mut::<AreaState<Key>>();
        let (old, dragging, shift) = (state.selection, state.dragging, state.shift);
        let selection = match event {
            Event::Mouse(mouse::Event::ButtonPressed(mouse::Button::Left)) => {
                // Buttons and scrollbars leave the selection alone.
                if shell.is_event_captured() {
                    return;
                }
                if let Some(point) = cursor.position_over(layout.bounds()) {
                    let click = mouse::Click::new(point, mouse::Button::Left, state.last_click);
                    state.last_click = Some(click);
                    state.dragging = true;
                    shell.capture_event();
                    let unit = match click.kind() {
                        mouse::click::Kind::Single => Unit::Character,
                        mouse::click::Kind::Double => Unit::Word,
                        mouse::click::Kind::Triple => Unit::Line,
                    };
                    match old {
                        Some(old) if shift => self
                            .locate(tree, layout, renderer, point, old.unit)
                            .map(|(head, _)| Selection { head, ..old }),
                        _ => self
                            .locate(tree, layout, renderer, point, unit)
                            .filter(|(_, over_text)| *over_text || unit == Unit::Character)
                            .map(|(place, _)| Selection { anchor: place, head: place, unit }),
                    }
                } else {
                    None
                }
            }
            // Redraws too, since the wheel can scroll the text during a drag.
            Event::Mouse(mouse::Event::CursorMoved { .. }) | Event::Window(window::Event::RedrawRequested(_))
                if dragging =>
            {
                // The pointer keeps selecting outside of the scrolled view.
                let (Some(point), Some(old)) = (cursor.land().position(), old) else { return };
                self.locate(tree, layout, renderer, point, old.unit).map(|(head, _)| Selection { head, ..old })
            }
            Event::Mouse(mouse::Event::ButtonReleased(mouse::Button::Left)) => {
                state.dragging = false;
                return;
            }
            Event::Keyboard(keyboard::Event::ModifiersChanged(modifiers)) => {
                state.shift = modifiers.shift();
                return;
            }
            Event::Keyboard(keyboard::Event::KeyPressed { key, physical_key, modifiers, .. })
                if modifiers.command() && key.to_latin(*physical_key) == Some('c') && !shell.is_event_captured() =>
            {
                if let Some(text) = self.selected_text(tree, layout, renderer) {
                    clipboard.write(iced::advanced::clipboard::Kind::Standard, text);
                    shell.capture_event();
                }
                return;
            }
            _ => return,
        };

        if selection != old {
            tree.state.downcast_mut::<AreaState<Key>>().selection = selection;
            self.apply(tree, layout, renderer, selection);
            shell.request_redraw();
        }
    }

    fn mouse_interaction(
        &self,
        tree: &Tree,
        layout: Layout<'_>,
        cursor: mouse::Cursor,
        viewport: &Rectangle,
        renderer: &Renderer,
    ) -> mouse::Interaction {
        let state = tree.state.downcast_ref::<AreaState<Key>>();
        if state.dragging && state.selection.is_some_and(|s| s.range().is_some()) {
            return mouse::Interaction::Text;
        }
        self.content.as_widget().mouse_interaction(&tree.children[0], layout, cursor, viewport, renderer)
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
        self.content.as_widget().draw(&tree.children[0], renderer, theme, style, layout, cursor, viewport);
    }

    fn overlay<'b>(
        &'b mut self,
        tree: &'b mut Tree,
        layout: Layout<'b>,
        renderer: &Renderer,
        viewport: &Rectangle,
        translation: Vector,
    ) -> Option<overlay::Element<'b, Message, Theme, Renderer>> {
        self.content.as_widget_mut().overlay(&mut tree.children[0], layout, renderer, viewport, translation)
    }
}

impl<'a, Message: 'a, Key: Copy + PartialEq + 'static> From<Area<'a, Message, Key>> for Element<'a, Message> {
    fn from(area: Area<'a, Message, Key>) -> Self {
        Element::new(area)
    }
}

/// Draws parsed markdown like `iced::widget::markdown::view`, selectable, with
/// links underlined and code blocks in the code font.
pub fn markdown<'a>(items: &'a [markdown::Item], settings: impl Into<markdown::Settings>) -> Element<'a, Uri> {
    markdown::view_with(items, settings, &Viewer { paragraphs: Break::Paragraph })
}

/// Draws markdown items as iced's default viewer does, out of [`Selectable`]s.
struct Viewer {
    /// How paragraphs are set apart when copied: closer inside lists and tables.
    paragraphs: Break,
}

/// A piece of text from parsed markdown.
fn styled<'a>(text: &markdown::Text, settings: markdown::Settings, before: Break) -> Selectable<'a, Uri> {
    rich(text.spans(settings.style)).before(before).on_link(|uri| uri)
}

impl Viewer {
    /// A list, given what to draw in front of each of its bullets.
    fn list<'a>(
        &self,
        settings: markdown::Settings,
        bullets: &'a [markdown::Bullet],
        marker: impl Fn(usize, &'a markdown::Bullet, Break) -> Element<'a, Uri>,
    ) -> iced::widget::Column<'a, Uri> {
        let inner = markdown::Settings { spacing: settings.spacing * 0.6, ..settings };
        column(bullets.iter().enumerate().map(|(i, bullet)| {
            let (markdown::Bullet::Point { items } | markdown::Bullet::Task { items, .. }) = bullet;
            let before = if i == 0 { self.paragraphs } else { Break::Line };
            let content = markdown::view_with(items, inner, &Viewer { paragraphs: Break::Line });
            row![marker(i, bullet, before), content].spacing(settings.spacing).into()
        }))
        .spacing(settings.spacing * 0.75)
    }
}

impl<'a> markdown::Viewer<'a, Uri> for Viewer {
    fn on_link_click(url: Uri) -> Uri {
        url
    }

    fn heading(
        &self,
        settings: markdown::Settings,
        level: &'a HeadingLevel,
        text: &'a markdown::Text,
        index: usize,
    ) -> Element<'a, Uri> {
        let size = match level {
            HeadingLevel::H1 => settings.h1_size,
            HeadingLevel::H2 => settings.h2_size,
            HeadingLevel::H3 => settings.h3_size,
            HeadingLevel::H4 => settings.h4_size,
            HeadingLevel::H5 => settings.h5_size,
            HeadingLevel::H6 => settings.h6_size,
        };
        let above = if index > 0 { settings.text_size / 2.0 } else { Pixels::ZERO };
        container(styled(text, settings, self.paragraphs).size(size)).padding(padding::top(above)).into()
    }

    fn paragraph(&self, settings: markdown::Settings, text: &markdown::Text) -> Element<'a, Uri> {
        styled(text, settings, self.paragraphs).size(settings.text_size).into()
    }

    fn code_block(
        &self,
        settings: markdown::Settings,
        _language: Option<&'a str>,
        _code: &'a str,
        lines: &'a [markdown::Text],
    ) -> Element<'a, Uri> {
        // Each span carries its font, so set it there rather than on the text.
        let mut code = settings;
        code.style.font = settings.style.code_block_font;
        let lines = column(lines.iter().enumerate().map(|(i, line)| {
            styled(line, code, if i == 0 { self.paragraphs } else { Break::Line })
                .size(settings.code_size)
                .into()
        }));
        let bar = scrollable::Scrollbar::default().width(settings.code_size / 2).scroller_width(settings.code_size / 2);
        container(
            scrollable(container(lines).padding(settings.code_size)).direction(scrollable::Direction::Horizontal(bar)),
        )
        .width(Fill)
        .padding(settings.code_size / 4)
        .class(Theme::code_block())
        .into()
    }

    fn unordered_list(&self, settings: markdown::Settings, bullets: &'a [markdown::Bullet]) -> Element<'a, Uri> {
        self.list(settings, bullets, |_, bullet, before| match bullet {
            markdown::Bullet::Point { .. } => plain("•").size(settings.text_size).before(before).into(),
            markdown::Bullet::Task { done, .. } => container(checkbox(*done).size(settings.text_size))
                .center_y(text::LineHeight::default().to_absolute(settings.text_size))
                .into(),
        })
        .padding([0.0, settings.spacing.0])
        .into()
    }

    fn ordered_list(
        &self,
        settings: markdown::Settings,
        start: u64,
        bullets: &'a [markdown::Bullet],
    ) -> Element<'a, Uri> {
        let digits = ((start + bullets.len() as u64).max(1) as f32).log10().ceil();
        self.list(settings, bullets, |i, _, before| {
            plain(format!("{}.", i as u64 + start))
                .size(settings.text_size)
                .align_x(alignment::Horizontal::Right)
                .width(settings.text_size * ((digits / 2.0).ceil() + 1.0))
                .before(before)
                .into()
        })
        .into()
    }

    fn table(
        &self,
        settings: markdown::Settings,
        columns: &'a [markdown::Column],
        rows: &'a [markdown::Row],
    ) -> Element<'a, Uri> {
        markdown::table(&Viewer { paragraphs: Break::Cell }, settings, columns, rows)
    }
}

#[cfg(test)]
mod tests;
