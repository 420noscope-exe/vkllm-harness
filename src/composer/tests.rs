// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Pasquale Nicola Popolizio
//! Typing and scrolling in the message box, driven with real events.

use super::*;
use iced::advanced::clipboard;
use iced::advanced::renderer::Headless;
use iced::keyboard::{self, key, Key, Location, Modifiers};
use iced::time::Instant;
use iced::{Font, Pixels, Point};
use text_editor::{Action, Binding, Content, KeyPress, Motion, Status};

#[derive(Debug, Clone)]
enum Message {
    Action(Action),
    Send,
}

/// A window with nothing but a message box, updated as the app does it.
struct Window {
    content: Content,
    tree: Tree,
    renderer: Renderer,
    cursor: Point,
    sent: usize,
}

/// What the box looks like: its height, its text's height and the scroll.
#[derive(Debug, Default, Clone, Copy, PartialEq)]
struct View {
    height: f32,
    text_height: f32,
    scroll: f32,
    focused: bool,
}

impl Operation for View {
    fn traverse(&mut self, operate: &mut dyn FnMut(&mut dyn Operation)) {
        operate(self);
    }

    fn scrollable(&mut self, _: Option<&Id>, bounds: Rectangle, content: Rectangle, by: Vector, _: &mut dyn Scrollable) {
        (self.height, self.text_height, self.scroll) = (bounds.height, content.height, by.y);
    }

    fn focusable(&mut self, _: Option<&Id>, _: Rectangle, state: &mut dyn Focusable) {
        self.focused = state.is_focused();
    }
}

impl Window {
    fn new(text: &str) -> Self {
        let renderer = <Renderer as Headless>::new(Font::default(), Pixels(16.0), Some("tiny-skia"));
        let mut window = Self {
            content: Content::with_text(text),
            tree: Tree::empty(),
            renderer: iced::futures::executor::block_on(renderer).expect("a software renderer"),
            cursor: Point::new(100.0, 20.0),
            sent: 0,
        };
        window.redraw();
        window
    }

    fn with<T>(&mut self, f: impl FnOnce(&mut Element<'_, Message>, &mut Tree, Layout<'_>, &Renderer) -> T) -> T {
        let mut element = composer("Reply…", &self.content, Message::Action, Some(Message::Send));
        self.tree.diff(&element);
        let limits = layout::Limits::new(Size::ZERO, Size::new(400.0, 600.0));
        let node = element.as_widget_mut().layout(&mut self.tree, &self.renderer, &limits);
        f(&mut element, &mut self.tree, Layout::new(&node), &self.renderer)
    }

    fn update(&mut self, event: Event) {
        let cursor = mouse::Cursor::Available(self.cursor);
        let mut messages = Vec::new();
        self.with(|element, tree, layout, renderer| {
            element.as_widget_mut().update(
                tree,
                &event,
                layout,
                cursor,
                renderer,
                &mut clipboard::Null,
                &mut Shell::new(&mut messages),
                &Rectangle::with_size(Size::INFINITE),
            );
        });
        for message in messages {
            match message {
                Message::Action(action) => self.content.perform(action),
                Message::Send => self.sent += 1,
            }
        }
    }

    fn redraw(&mut self) {
        self.update(Event::Window(window::Event::RedrawRequested(Instant::now())));
    }

    fn send(&mut self, event: Event) {
        self.update(event);
        self.redraw();
    }

    fn press_mouse(&mut self, x: f32, y: f32) {
        self.cursor = Point::new(x, y);
        self.send(Event::Mouse(mouse::Event::ButtonPressed(mouse::Button::Left)));
        self.send(Event::Mouse(mouse::Event::ButtonReleased(mouse::Button::Left)));
    }

    fn wheel(&mut self, y: f32) {
        self.send(Event::Mouse(mouse::Event::WheelScrolled { delta: mouse::ScrollDelta::Pixels { x: 0.0, y } }));
    }

    fn key(&mut self, named: key::Named, modifiers: Modifiers) {
        self.send(Event::Keyboard(keyboard::Event::KeyPressed {
            key: Key::Named(named),
            modified_key: Key::Named(named),
            physical_key: key::Physical::Unidentified(key::NativeCode::Unidentified),
            location: Location::Standard,
            modifiers,
            text: None,
            repeat: false,
        }));
    }

    fn view(&mut self) -> View {
        let mut view = View::default();
        self.with(|element, tree, layout, renderer| {
            element.as_widget_mut().operate(tree, layout, renderer, &mut view);
        });
        view
    }
}

fn lines(count: usize) -> String {
    (1..=count).map(|i| format!("line {i}")).collect::<Vec<_>>().join("\n")
}

#[test]
fn scrolling_keeps_the_height() {
    let mut window = Window::new(&lines(30));
    let start = window.view();
    assert_eq!((start.height, start.scroll), (MAX_HEIGHT, 0.0));
    assert!(start.text_height > 600.0);
    for by in [-30.0, -100.0, -5000.0, 45.0, 5000.0] {
        window.wheel(by);
        let view = window.view();
        assert_eq!((view.height, view.text_height), (start.height, start.text_height));
    }
    window.wheel(-5000.0);
    // The end is reachable, with no empty space after it.
    assert!((window.view().scroll - (start.text_height - start.height)).abs() < 0.5);
}

#[test]
fn a_box_that_fits_its_text_does_not_scroll() {
    for count in [1, 3, 8] {
        let mut window = Window::new(&lines(count));
        let start = window.view();
        assert_eq!(start.height, start.text_height, "{count} lines");
        window.wheel(-200.0);
        assert_eq!(window.view(), start);
    }
}

#[test]
fn the_view_follows_the_caret() {
    let mut window = Window::new("");
    window.press_mouse(100.0, 20.0);
    for _ in 0..20 {
        window.key(key::Named::Enter, Modifiers::SHIFT);
    }
    let end = window.view();
    assert_eq!(end.height, MAX_HEIGHT);
    assert!((end.scroll - (end.text_height - end.height)).abs() < 0.5, "{end:?}");
    // Scrolling away stays put until the caret moves again.
    window.wheel(5000.0);
    assert_eq!(window.view().scroll, 0.0);
    window.redraw();
    assert_eq!(window.view().scroll, 0.0);
    window.key(key::Named::ArrowUp, Modifiers::empty());
    assert!(window.view().scroll > 100.0);
    for _ in 0..20 {
        window.key(key::Named::ArrowUp, Modifiers::empty());
    }
    assert_eq!(window.view().scroll, 0.0);
    // Selecting with the keyboard is followed too.
    for _ in 0..20 {
        window.key(key::Named::ArrowDown, Modifiers::SHIFT);
    }
    assert!((window.view().scroll - end.scroll).abs() < 0.5);
}

#[test]
fn wrapped_lines_are_followed() {
    let mut window = Window::new(&"several words that wrap ".repeat(60));
    window.press_mouse(100.0, 20.0);
    window.content.perform(Action::Move(Motion::DocumentEnd));
    window.redraw();
    let view = window.view();
    assert!((view.scroll - (view.text_height - view.height)).abs() < 0.5, "{view:?}");
}

#[test]
fn the_scrollbar_can_be_dragged_and_keeps_the_focus() {
    let mut window = Window::new(&lines(30));
    window.press_mouse(100.0, 20.0);
    assert!(window.view().focused);
    window.press_mouse(395.0, 150.0);
    let view = window.view();
    assert!(view.scroll > 100.0, "{view:?}");
    assert!(view.focused);
    // Elsewhere, a click still takes the focus away.
    window.press_mouse(100.0, 500.0);
    assert!(!window.view().focused);
}

#[test]
fn shift_enter_adds_a_line_and_enter_sends() {
    let mut window = Window::new("");
    window.key(key::Named::Enter, Modifiers::empty());
    assert_eq!(window.sent, 0, "not focused yet");
    window.press_mouse(100.0, 20.0);
    window.key(key::Named::Enter, Modifiers::SHIFT);
    assert_eq!((window.content.line_count(), window.sent), (2, 0));
    window.key(key::Named::Enter, Modifiers::empty());
    assert_eq!((window.content.line_count(), window.sent), (2, 1));
}

fn press(named: key::Named, modifiers: Modifiers) -> KeyPress {
    KeyPress {
        key: Key::Named(named),
        modified_key: Key::Named(named),
        physical_key: key::Physical::Unidentified(key::NativeCode::Unidentified),
        modifiers,
        text: None,
        status: Status::Focused { is_hovered: false },
    }
}

#[test]
fn enter_with_nothing_to_send_does_nothing() {
    assert!(binding::<Message>(press(key::Named::Enter, Modifiers::empty()), false, None).is_none());
    assert!(matches!(
        binding::<Message>(press(key::Named::Enter, Modifiers::SHIFT), false, None),
        Some(Binding::Enter)
    ));
}

#[test]
fn word_delete_spares_an_existing_selection() {
    let key = || press(key::Named::Backspace, Modifiers::CTRL | Modifiers::ALT);
    assert!(matches!(binding::<Message>(key(), false, None), Some(Binding::Sequence(_))));
    assert!(matches!(binding::<Message>(key(), true, None), Some(Binding::Backspace)));
}
