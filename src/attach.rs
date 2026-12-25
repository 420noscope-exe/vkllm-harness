// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Pasquale Nicola Popolizio
//! Turning files the user picks or drops into message attachments.

use crate::api::Attachment;
use base64::Engine;
use std::path::{Path, PathBuf};

/// Largest image we'll send. Vision models downscale anyway.
const MAX_IMAGE_BYTES: u64 = 20 * 1024 * 1024;
/// Largest text file we'll inline into a message.
const MAX_TEXT_BYTES: u64 = 1024 * 1024;

const IMAGE_EXTENSIONS: &[&str] = &["png", "jpg", "jpeg", "webp", "gif", "bmp"];

pub fn is_image(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| IMAGE_EXTENSIONS.contains(&e.to_ascii_lowercase().as_str()))
}

/// Opens the system file picker. Returns no paths if the user cancels.
pub async fn pick_files() -> Vec<PathBuf> {
    rfd::AsyncFileDialog::new()
        .set_title("Attach files")
        .pick_files()
        .await
        .unwrap_or_default()
        .into_iter()
        .map(|f| f.path().to_path_buf())
        .collect()
}

/// Reads each file into an attachment, or explains why it can't be attached.
pub async fn load(paths: Vec<PathBuf>) -> Vec<Result<Attachment, String>> {
    paths.into_iter().map(|path| load_one(&path)).collect()
}

fn load_one(path: &Path) -> Result<Attachment, String> {
    let name = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| path.display().to_string());
    let metadata = std::fs::metadata(path).map_err(|e| format!("Could not read {name}: {e}"))?;
    if metadata.is_dir() {
        return Err(format!("{name} is a folder. Grant folder access in session settings instead."));
    }

    if is_image(path) {
        if metadata.len() > MAX_IMAGE_BYTES {
            return Err(format!("{name} is larger than 20 MB."));
        }
        let bytes = std::fs::read(path).map_err(|e| format!("Could not read {name}: {e}"))?;
        let data = base64::engine::general_purpose::STANDARD.encode(bytes);
        return Ok(Attachment::Image { name, data });
    }

    if metadata.len() > MAX_TEXT_BYTES {
        return Err(format!("{name} is larger than 1 MB, too big to send as text."));
    }
    let bytes = std::fs::read(path).map_err(|e| format!("Could not read {name}: {e}"))?;
    match String::from_utf8(bytes) {
        Ok(text) => Ok(Attachment::File { name, text }),
        Err(_) => Err(format!("{name} isn't a text file or an image, so it can't be attached yet.")),
    }
}

/// Asks where to save a generated image and writes the PNG there.
pub async fn save_image(data: String) -> Result<Option<PathBuf>, String> {
    let Some(file) = rfd::AsyncFileDialog::new()
        .set_title("Save image")
        .set_file_name("image.png")
        .add_filter("PNG image", &["png"])
        .save_file()
        .await
    else {
        return Ok(None);
    };
    let bytes = base64::engine::general_purpose::STANDARD.decode(data).map_err(|e| format!("Image data is damaged: {e}"))?;
    let path = file.path().to_path_buf();
    std::fs::write(&path, bytes).map_err(|e| format!("Could not save {}: {e}", path.display()))?;
    Ok(Some(path))
}

/// Decodes an image attachment for display.
pub fn image_handle(attachment: &Attachment) -> Option<iced::widget::image::Handle> {
    match attachment {
        Attachment::Image { data, .. } => base64::engine::general_purpose::STANDARD
            .decode(data)
            .ok()
            .map(iced::widget::image::Handle::from_bytes),
        Attachment::File { .. } => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loads_text_images_and_rejects_binary() {
        let dir = std::env::temp_dir().join(format!("vkllm-attach-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("notes.md"), "# hi").unwrap();
        std::fs::write(dir.join("pic.PNG"), [137u8, 80, 78, 71]).unwrap();
        std::fs::write(dir.join("blob.bin"), [0u8, 159, 146, 150]).unwrap();

        assert!(matches!(load_one(&dir.join("notes.md")), Ok(Attachment::File { text, .. }) if text == "# hi"));
        assert!(matches!(load_one(&dir.join("pic.PNG")), Ok(Attachment::Image { data, .. }) if data == "iVBORw=="));
        assert!(load_one(&dir.join("blob.bin")).is_err());
        assert!(load_one(&dir).is_err());
        let _ = std::fs::remove_dir_all(dir);
    }
}
