//! Saved conversations on disk: `<data dir>/freakychat/sessions/<name>.json`.
//!
//! The conversation text is small and saved after every turn under the name `last`.
//! The KV cache of the last conversation is saved separately at exit (see the worker's
//! snapshot commands), so resuming does not have to read the history again.

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use std::fs;
use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt};
use std::io::Write;
use std::path::{Path, PathBuf};

pub const LAST: &str = "last";
const VERSION: u32 = 1;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SavedMessage {
    /// "user", "assistant" or "system"
    pub role: String,
    pub label: String,
    pub content: String,
    pub meta: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SavedChat {
    pub version: u32,
    /// Identity of the conversation; a KV snapshot is only valid for the chat it was taken from.
    pub chat_id: u64,
    pub model_path: PathBuf,
    pub model_name: String,
    pub saved_at_unix: u64,
    pub messages: Vec<SavedMessage>,
}

impl SavedChat {
    pub fn new(chat_id: u64, model_path: PathBuf, model_name: String, messages: Vec<SavedMessage>) -> Self {
        Self { version: VERSION, chat_id, model_path, model_name, saved_at_unix: unix_now(), messages }
    }
}

pub fn unix_now() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// A fresh conversation identity.
pub fn new_chat_id() -> u64 {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);
    nanos ^ ((std::process::id() as u64) << 32)
}

pub fn sessions_dir() -> PathBuf {
    dirs::data_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join("freakychat")
        .join("sessions")
}

/// Session names become file names: letters, digits, `-` and `_` only.
pub fn validate_name(name: &str) -> Result<()> {
    let ok = !name.is_empty()
        && name.len() <= 64
        && name.chars().all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_');
    if !ok {
        bail!("Session names use letters, digits, '-' and '_' (at most 64 characters)");
    }
    Ok(())
}

/// Write `bytes` to `path` so a crash never leaves a half-written file behind.
pub fn write_atomic(path: &Path, bytes: &[u8]) -> Result<()> {
    let dir = path.parent().context("path has no parent directory")?;
    fs::DirBuilder::new().recursive(true).mode(0o700).create(dir).with_context(|| format!("cannot create {}", dir.display()))?;
    // A temp name of our own, created exclusively: two FreakyChat processes saving the same
    // session never write through each other's file.
    let tmp = path.with_extension(format!("tmp{}", std::process::id()));
    let _ = fs::remove_file(&tmp);
    let written = (|| -> Result<()> {
        // Chats are private: readable by their owner only.
        let mut f = fs::OpenOptions::new().write(true).create_new(true).mode(0o600).open(&tmp)
            .with_context(|| format!("cannot write {}", tmp.display()))?;
        f.write_all(bytes)?;
        f.sync_all()?;
        fs::rename(&tmp, path).with_context(|| format!("cannot replace {}", path.display()))
    })();
    if written.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    written
}

pub fn save_in(dir: &Path, name: &str, chat: &SavedChat) -> Result<PathBuf> {
    validate_name(name)?;
    let path = dir.join(format!("{name}.json"));
    write_atomic(&path, serde_json::to_string(chat)?.as_bytes())?;
    Ok(path)
}

pub fn load_in(dir: &Path, name: &str) -> Result<SavedChat> {
    validate_name(name)?;
    let path = dir.join(format!("{name}.json"));
    let text = fs::read_to_string(&path).with_context(|| format!("No saved session '{name}'"))?;
    let chat: SavedChat = serde_json::from_str(&text).with_context(|| format!("Session '{name}' is not readable"))?;
    if chat.version != VERSION {
        bail!("Session '{name}' was saved by another version (format {})", chat.version);
    }
    Ok(chat)
}

/// Saved sessions, newest first: (name, turns, model, saved_at_unix).
pub fn list_in(dir: &Path) -> Vec<(String, usize, String, u64)> {
    let Ok(entries) = fs::read_dir(dir) else { return Vec::new() };
    let mut out: Vec<(String, usize, String, u64)> = entries
        .flatten()
        .filter_map(|e| {
            let path = e.path();
            if path.extension()? != "json" {
                return None;
            }
            let name = path.file_stem()?.to_str()?.to_string();
            let chat = load_in(dir, &name).ok()?;
            let turns = chat.messages.iter().filter(|m| m.role != "system").count();
            Some((name, turns, chat.model_name, chat.saved_at_unix))
        })
        .collect();
    out.sort_by(|a, b| b.3.cmp(&a.3));
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("freakychat_store_{tag}_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        dir
    }

    #[test]
    fn save_load_list_round_trip() {
        let dir = temp_dir("roundtrip");
        let chat = SavedChat::new(
            42,
            PathBuf::from("/models/m.gguf"),
            "M".into(),
            vec![
                SavedMessage { role: "user".into(), label: "you".into(), content: "merhaba 🚀".into(), meta: None },
                SavedMessage { role: "assistant".into(), label: "M".into(), content: "<think>x</think>selam".into(), meta: Some("3 tok".into()) },
                SavedMessage { role: "system".into(), label: "system".into(), content: "note".into(), meta: None },
            ],
        );
        save_in(&dir, "work-notes_1", &chat).unwrap();
        save_in(&dir, LAST, &chat).unwrap();
        assert_eq!(load_in(&dir, "work-notes_1").unwrap(), chat);
        let listed = list_in(&dir);
        assert_eq!(listed.len(), 2);
        assert_eq!(listed[0].1, 2, "system messages are not counted as turns");
        // Saving again replaces the file and leaves no temp file behind.
        save_in(&dir, LAST, &chat).unwrap();
        let files: Vec<_> = fs::read_dir(&dir).unwrap().flatten().map(|e| e.file_name()).collect();
        assert_eq!(files.len(), 2, "{files:?}");
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn names_cannot_escape_the_sessions_directory() {
        let dir = temp_dir("names");
        for bad in ["", "../x", "a/b", "a.b", "x y", "..", &"n".repeat(65)] {
            assert!(validate_name(bad).is_err(), "{bad:?}");
            assert!(load_in(&dir, bad).is_err());
        }
        assert!(validate_name("ok-Name_2").is_ok());
    }

    #[test]
    fn unreadable_and_foreign_files_are_reported_not_trusted() {
        let dir = temp_dir("bad");
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("broken.json"), "{not json").unwrap();
        fs::write(dir.join("old.json"), r#"{"version":99,"chat_id":1,"model_path":"m","model_name":"m","saved_at_unix":0,"messages":[]}"#).unwrap();
        assert!(load_in(&dir, "broken").is_err());
        assert!(load_in(&dir, "old").unwrap_err().to_string().contains("another version"));
        assert!(load_in(&dir, "missing").is_err());
        assert!(list_in(&dir).is_empty());
        fs::remove_dir_all(&dir).unwrap();
    }
}
