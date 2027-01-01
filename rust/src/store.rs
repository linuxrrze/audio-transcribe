//! Session folders: `<sessions>/<time>_<name>` with `transcript.json`, `session.toml` and the
//! recording `audio.flac`, the same as the Python app's.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use serde_json::{json, Value};

use crate::asr::Whisper;
use crate::config::Config;
use crate::diarize::Diarizer;
use crate::model::Transcript;
use crate::pipeline::{Engines, Progress};
use crate::{audio, pipeline};

pub const TRANSCRIPT: &str = "transcript.json";

/// The transcript file of a session folder; a file is taken as it is.
pub fn transcript_path(session: &Path) -> PathBuf {
    if session.is_dir() { session.join(TRANSCRIPT) } else { session.to_path_buf() }
}

pub fn title(transcript: &Transcript, session: &Path) -> String {
    match transcript.meta.get("title").and_then(Value::as_str) {
        Some(title) if !title.is_empty() => title.to_string(),
        _ => session.file_name().unwrap_or_default().to_string_lossy().into_owned(),
    }
}

/// The session folders, newest first.
pub fn list(root: &Path) -> Vec<PathBuf> {
    let mut found: Vec<PathBuf> =
        std::fs::read_dir(root).into_iter().flatten().flatten().map(|e| e.path()).filter(|p| p.join(TRANSCRIPT).is_file()).collect();
    found.sort_by(|a, b| b.file_name().cmp(&a.file_name()));
    found
}

fn slug(name: &str) -> String {
    let mut out = String::new();
    for c in name.chars() {
        if c.is_alphanumeric() || "_.-".contains(c) {
            out.push(c);
        } else if !out.ends_with('-') {
            out.push('-');
        }
    }
    let out: String = out.trim_matches('-').chars().take(60).collect();
    if out.is_empty() { "session".into() } else { out }
}

fn new_dir(root: &Path, name: &str) -> Result<PathBuf> {
    std::fs::create_dir_all(root).with_context(|| format!("{}", root.display()))?;
    let base = format!("{}_{}", chrono::Local::now().format("%Y-%m-%d_%H%M%S"), slug(name));
    for n in 1.. {
        let path = root.join(if n == 1 { base.clone() } else { format!("{base}-{n}") });
        match std::fs::create_dir(&path) {
            Ok(()) => return Ok(path),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(e) => return Err(e).with_context(|| format!("{}", path.display())),
        }
    }
    unreachable!("there are always more numbers")
}

/// Transcribes an audio or video file without storing anything.
pub fn transcribe(file: &Path, config: &Config, diarize: bool, speakers: Option<usize>, progress: Progress) -> Result<(Vec<f32>, Transcript)> {
    let samples = audio::load(file)?;
    progress(pipeline::Stage::Diarize, 0.0)?;
    let mut transcript = Engines::load(config, diarize)?.transcribe(&samples, speakers, progress)?;
    let source = std::path::absolute(file)?.to_string_lossy().into_owned();
    transcript.meta.insert("title".into(), json!(stem(file)));
    transcript.meta.insert("source".into(), json!(source));
    transcript.meta.insert("asr_model".into(), json!(config.asr.model));
    Ok((samples, transcript))
}

fn stem(file: &Path) -> String {
    file.file_stem().unwrap_or_default().to_string_lossy().into_owned()
}

/// Stores a transcribed file as a new session; returns its folder.
pub fn save(file: &Path, samples: &[f32], transcript: &Transcript, config: &Config, keep_audio: bool) -> Result<PathBuf> {
    let dir = new_dir(&config.sessions_dir()?, &stem(file))?;
    if keep_audio {
        audio::save_flac(&dir.join("audio.flac"), samples)?;
    }
    let mut meta = toml::Table::new();
    let mut set = |key: &str, value: &str| meta.insert(key.into(), value.into());
    set("source", transcript.meta.get("source").and_then(Value::as_str).unwrap_or_default());
    set("asr_engine", Whisper::NAME);
    set("asr_model", &config.asr.model);
    if transcript.meta.get("diarizer").is_some_and(|d| !d.is_null()) {
        set("diarizer", Diarizer::NAME);
        set("embedding_model", &config.speakers.embedding_model);
    }
    meta.insert("languages".into(), config.asr.languages.clone().into());
    std::fs::write(dir.join("session.toml"), toml::to_string(&meta)?)?;
    transcript.save(&dir.join(TRANSCRIPT))?; // last: a folder with it is complete
    Ok(dir)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::align::{tests::word, words_to_segments};

    #[test]
    fn names_become_folder_names() {
        assert_eq!(slug("Jour fixe: März/2"), "Jour-fixe-März-2");
        assert_eq!(slug("???"), "session");
    }

    #[test]
    fn a_session_is_stored_and_listed() {
        let root = tempfile::tempdir().unwrap();
        let config = Config { sessions_dir: root.path().to_string_lossy().into_owned(), ..Default::default() };
        let mut transcript = Transcript::new(words_to_segments([word(" Grüße!", 0.0, 1.0)], Some("de")), Vec::new(), Default::default());
        transcript.number_segments();
        let first = save(Path::new("/x/Talk 1.mp3"), &[0.0; 1600], &transcript, &config, true).unwrap();
        let second = save(Path::new("/x/Talk 1.mp3"), &[0.0; 1600], &transcript, &config, false).unwrap();
        assert_ne!(first, second);
        assert!(first.join("audio.flac").is_file() && !second.join("audio.flac").exists());
        assert_eq!(list(root.path()).len(), 2);
        let back = Transcript::load(&transcript_path(&first)).unwrap();
        assert_eq!(back.segments, transcript.segments);
        assert!(!first.join("transcript.json.tmp").exists());
    }
}
