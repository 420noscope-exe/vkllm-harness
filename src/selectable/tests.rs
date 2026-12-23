// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Pasquale Nicola Popolizio
//! Selecting and copying, driven with real mouse and key events.

use super::*;
use iced::advanced::clipboard;
use iced::advanced::renderer::Headless;
use iced::keyboard::{key, Key, Location, Modifiers};

const SIZE: Size = Size::new(600.0, 400.0);

const SAMPLE: &str = "\
# Title

First with **bold**, `code` and [a link](https://example.com/).

- one
- two

3. three

```
let a = 1;

let b = 2;
```

| A | B |
|---|---|
| c | d |

> quoted
";

#[derive(Default)]
struct Copied(Option<String>);

impl Clipboard for Copied {
    fn read(&self, _kind: clipboard::Kind) -> Option<String> {
        None
    }

    fn write(&mut self, _kind: clipboard::Kind, contents: String) {
        self.0 = Some(contents);
    }
}

/// A window showing one element, which can be rebuilt as an app does.
struct Window<'a> {
    element: Element<'a, Uri>,
    tree: Tree,
    node: layout::Node,
    renderer: Renderer,
    cursor: Point,
    clicked: Vec<Uri>,
}

impl<'a> Window<'a> {
    fn new(element: impl Into<Element<'a, Uri>>) -> Self {
        let renderer = <Renderer as Headless>::new(Font::default(), Pixels(16.0), Some("tiny-skia"));
        let element = element.into();
        let mut window = Self {
            tree: Tree::new(&element),
            element,
            node: layout::Node::default(),
            renderer: iced::futures::executor::block_on(renderer).expect("a software renderer"),
            cursor: Point::ORIGIN,
            clicked: Vec::new(),
        };
        window.layout();
        window
    }

    fn layout(&mut self) {
        let limits = layout::Limits::new(Size::ZERO, SIZE);
        self.node = self.element.as_widget_mut().layout(&mut self.tree, &self.renderer, &limits);
    }

    fn rebuild(&mut self, element: impl Into<Element<'a, Uri>>) {
        self.element = element.into();
        self.tree.diff(&self.element);
        self.layout();
    }

    fn send(&mut self, event: Event) -> Option<String> {
        let mut copied = Copied::default();
        let mut shell = Shell::new(&mut self.clicked);
        self.element.as_widget_mut().update(
            &mut self.tree,
            &event,
            Layout::new(&self.node),
            mouse::Cursor::Available(self.cursor),
            &self.renderer,
            &mut copied,
            &mut shell,
            &Rectangle::with_size(SIZE),
        );
        copied.0
    }

    fn move_to(&mut self, x: f32, y: f32) {
        self.cursor = Point::new(x, y);
        self.send(Event::Mouse(mouse::Event::CursorMoved { position: self.cursor }));
    }

    fn press(&mut self, x: f32, y: f32) {
        self.move_to(x, y);
        self.send(Event::Mouse(mouse::Event::ButtonPressed(mouse::Button::Left)));
    }

    fn release(&mut self) {
        self.send(Event::Mouse(mouse::Event::ButtonReleased(mouse::Button::Left)));
    }

    fn click(&mut self, x: f32, y: f32) {
        self.press(x, y);
        self.release();
    }

    fn drag(&mut self, from: (f32, f32), to: (f32, f32)) {
        self.press(from.0, from.1);
        self.move_to(to.0, to.1);
        self.release();
    }

    fn copy(&mut self) -> Option<String> {
        self.send(Event::Keyboard(keyboard::Event::KeyPressed {
            key: Key::Character("c".into()),
            modified_key: Key::Character("c".into()),
            physical_key: key::Physical::Code(key::Code::KeyC),
            location: Location::Standard,
            modifiers: Modifiers::COMMAND,
            text: None,
            repeat: false,
        }))
    }

    fn pixels(&mut self) -> Vec<u8> {
        self.renderer.reset(Rectangle::with_size(SIZE));
        let style = renderer::Style { text_color: Color::WHITE };
        self.element.as_widget().draw(
            &self.tree,
            &mut self.renderer,
            &Theme::TokyoNight,
            &style,
            Layout::new(&self.node),
            mouse::Cursor::Unavailable,
            &Rectangle::with_size(SIZE),
        );
        let size = Size::new(SIZE.width as u32, SIZE.height as u32);
        self.renderer.screenshot(size, 1.0, Color::BLACK)
    }
}

fn lines<'a>(key: u8, texts: &[&'a str]) -> Area<'a, Uri, u8> {
    area(key, column(texts.iter().map(|t| plain(*t).into())).width(Fill))
}

/// The middle of the nth line of unstyled text.
fn line(n: usize) -> f32 {
    let height = core_text::LineHeight::default().to_absolute(Pixels(16.0)).0;
    height * (n as f32 + 0.5)
}

#[test]
fn a_drag_copies_across_texts() {
    let mut window = Window::new(lines(0, &["first", "second\nthird", "last"]));
    assert_eq!(window.copy(), None);
    window.drag((0.0, line(0)), (500.0, line(3)));
    assert_eq!(window.copy().as_deref(), Some("first\n\nsecond\nthird\n\nlast"));
    // Upwards, and out of the window.
    window.drag((500.0, line(1)), (-50.0, -50.0));
    assert_eq!(window.copy().as_deref(), Some("first\n\nsecond"));
}

#[test]
fn clicks_select_words_and_lines_or_nothing() {
    let mut window = Window::new(lines(0, &["héllo wörld", "next"]));
    window.click(12.0, line(0));
    assert_eq!(window.copy(), None);
    window.click(12.0, line(0));
    assert_eq!(window.copy().as_deref(), Some("héllo"));
    window.click(12.0, line(0));
    assert_eq!(window.copy().as_deref(), Some("héllo wörld"));
    window.click(300.0, line(1));
    assert_eq!(window.copy(), None);
}

#[test]
fn shift_click_extends() {
    let mut window = Window::new(lines(0, &["first", "last"]));
    window.click(0.0, line(0));
    window.send(Event::Keyboard(keyboard::Event::ModifiersChanged(Modifiers::SHIFT)));
    window.click(500.0, line(1));
    assert_eq!(window.copy().as_deref(), Some("first\n\nlast"));
}

#[test]
fn the_selection_survives_new_text_but_not_another_session() {
    let mut window = Window::new(lines(0, &["first", "last"]));
    window.drag((0.0, line(0)), (500.0, line(1)));
    window.rebuild(lines(0, &["first", "last and more", "new"]));
    assert_eq!(window.copy().as_deref(), Some("first\n\nlast"));
    // Less text than was selected.
    window.rebuild(lines(0, &["fi"]));
    assert_eq!(window.copy().as_deref(), Some("fi"));
    window.rebuild(lines(1, &["other", "session"]));
    assert_eq!(window.copy(), None);
}

#[test]
fn selecting_does_not_scroll() {
    let long: Vec<String> = (0..100).map(|i| format!("line {i}")).collect();
    let texts: Vec<&str> = long.iter().map(String::as_str).collect();
    let view = || scrollable(lines(0, &texts)).anchor_bottom().width(Fill).height(Fill);
    let mut window = Window::new(view());
    window.move_to(10.0, 10.0);
    window.send(Event::Mouse(mouse::Event::WheelScrolled { delta: mouse::ScrollDelta::Pixels { x: 0.0, y: 500.0 } }));
    let before = window.pixels();
    window.drag((0.0, 200.0), (500.0, 200.0));
    let copied = window.copy().expect("a selected line");
    assert!(copied.starts_with("line ") && !copied.contains('\n'), "{copied:?}");
    assert_ne!(window.pixels(), before, "the selection shows");
    // Clicking drops the selection: the same text is in the same place.
    window.rebuild(view());
    window.click(300.0, 200.0);
    assert_eq!(window.copy(), None);
    assert!(window.pixels() == before, "the view moved");
}

#[test]
fn links_open_on_click_but_not_on_drag() {
    let content = markdown::Content::parse("[example](https://example.com/)");
    let mut window = Window::new(area(0, markdown(content.items(), &Theme::TokyoNight)));
    window.drag((2.0, line(0)), (500.0, line(0)));
    assert!(window.clicked.is_empty());
    assert_eq!(window.copy().as_deref(), Some("example"));
    window.click(20.0, line(0));
    assert_eq!(window.clicked, ["https://example.com/"]);
}

#[test]
fn markdown_looks_like_iced_draws_it_and_copies_as_text() {
    let content = markdown::Content::parse(SAMPLE);
    let theme = Theme::TokyoNight;
    // Links and code blocks are meant to look different.
    let same = SAMPLE.replace("[a link](https://example.com/)", "a link").replace("```", "");
    let same = markdown::Content::parse(&same);
    let mut stock = Window::new(iced::widget::markdown::view(same.items(), &theme));
    let mut window = Window::new(area(0, markdown(same.items(), &theme)));
    assert!(window.pixels() == stock.pixels(), "the look changed");

    let mut window = Window::new(area(0, markdown(content.items(), &theme)));

    window.drag((0.0, 0.0), (599.0, 5000.0));
    let expected = "Title\n\nFirst with bold, code and a link.\n\n• one\n• two\n\n3. three\n\n\
                    let a = 1;\n\nlet b = 2;\nA\tB\nc\td\n\nquoted";
    assert_eq!(window.copy().as_deref(), Some(expected));
}
