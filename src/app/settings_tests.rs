// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Pasquale Nicola Popolizio
//! Saving from the settings screen.

use super::*;

/// An app with its own empty store, showing Settings.
struct Fixture {
    app: App,
    dir: PathBuf,
}

impl Fixture {
    fn new() -> Self {
        let dir = std::env::temp_dir().join(format!("vkllm-test-{}", Uuid::new_v4()));
        let (mut app, _) = App::with_store(Store::at(dir.join("c"), dir.join("s")));
        let _ = app.update(Message::SettingsOpened);
        Self { app, dir }
    }

    fn save_address(&mut self, address: &str) {
        let _ = self.app.update(Message::AddressChanged(address.into()));
        let _ = self.app.update(Message::SettingsSaved);
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

#[test]
fn saving_keeps_settings_open() {
    let mut f = Fixture::new();
    f.app.search_status = Some(Ok("old".into()));
    f.save_address("127.0.0.1:18434");
    assert!(f.app.screen == Screen::Settings);
    assert_eq!(f.app.store.load_settings().server_address, "http://127.0.0.1:18434");
    // Both servers are checked again.
    assert!(matches!(f.app.models, Models::Loading));
    assert!(f.app.search_status.is_none());
}

#[test]
fn a_good_save_clears_the_last_error() {
    let mut f = Fixture::new();
    f.save_address(" ");
    assert!(f.app.error.is_some());
    assert!(f.app.screen == Screen::Settings);
    f.save_address("127.0.0.1:18434");
    assert!(f.app.error.is_none());
}

#[test]
fn late_answers_from_a_replaced_address_are_ignored() {
    let mut f = Fixture::new();
    f.save_address("127.0.0.1:1");
    let old = f.app.settings.server_address.clone();
    f.save_address("127.0.0.1:18434");
    let new = f.app.settings.server_address.clone();
    let _ = f.app.update(Message::ModelsLoaded(new, Ok(Vec::new())));
    let _ = f.app.update(Message::ModelsLoaded(old, Err("timed out".into())));
    assert!(matches!(f.app.models, Models::Loaded(_)));

    let search = f.app.settings.search_address.clone();
    let _ = f.app.update(Message::SearchChecked("http://old".into(), Err("timed out".into())));
    assert!(f.app.search_status.is_none());
    let _ = f.app.update(Message::SearchChecked(search, Ok("1".into())));
    assert!(matches!(f.app.search_status, Some(Ok(_))));
}
