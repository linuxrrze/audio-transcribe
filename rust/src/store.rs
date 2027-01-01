//! Session folders: `<sessions>/<time>_<name>` with `transcript.json`, `session.toml` and the
//! recording `audio.flac`, the same as the Python app's.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use serde_json::{json, Value};

use crate::asr::Whisper;
use crate::config::Config;
use crate::diarize::Diarizer;
use crate::identity::{self, Exemplars, Match};
use crate::model::Transcript;
use crate::pipeline::{Engines, Progress};
use crate::voiceprints::Voiceprints;
use crate::{audio, pipeline};

pub const TRANSCRIPT: &str = "transcript.json";
const AUDIO: &str = "audio.flac";
const META: &str = "session.toml";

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

/// A transcript whose segments all have ids.
pub fn load_numbered(path: &Path) -> Result<Transcript> {
    let mut transcript = Transcript::load(path)?;
    if transcript.segments.iter().any(|s| s.id.is_empty()) {
        transcript.number_segments();
        transcript.save(path)?;
    }
    Ok(transcript)
}

/// What the list shows about a session.
pub struct Info {
    pub path: PathBuf,
    pub title: String,
    pub seconds: f64,
    pub speakers: usize,
}

/// None if the session cannot be read.
pub fn info(session: &Path) -> Option<Info> {
    #[derive(serde::Deserialize)]
    struct End {
        t1: f64,
    }
    #[derive(serde::Deserialize)]
    struct Head {
        #[serde(default)]
        meta: serde_json::Map<String, Value>,
        #[serde(default)]
        speakers: Vec<serde::de::IgnoredAny>,
        #[serde(default)]
        segments: Vec<End>,
    }
    let head: Head = serde_json::from_slice(&std::fs::read(transcript_path(session)).ok()?).ok()?;
    let title = head.meta.get("title").and_then(Value::as_str).filter(|t| !t.is_empty()).map(String::from);
    Some(Info {
        title: title.unwrap_or_else(|| session.file_name().unwrap_or_default().to_string_lossy().into_owned()),
        seconds: head.meta.get("duration_s").and_then(Value::as_f64).or(head.segments.last().map(|s| s.t1)).unwrap_or_default(),
        speakers: head.speakers.len(),
        path: session.into(),
    })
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

/// A transcribed file, before it is stored.
pub struct Transcribed {
    pub samples: Vec<f32>,
    pub transcript: Transcript,
    /// The speakers' voices, if they may be stored
    exemplars: Option<Exemplars>,
    pub matches: Vec<(String, Match)>,
    /// What went wrong with known people or voices; the transcript is complete without that
    pub warning: Option<String>,
}

/// Transcribes an audio or video file without storing anything.
pub fn transcribe(file: &Path, config: &Config, diarize: bool, speakers: Option<usize>, progress: Progress) -> Result<Transcribed> {
    let samples = audio::load(file)?;
    progress(pipeline::Stage::Diarize, 0.0)?;
    let source = std::path::absolute(file)?.to_string_lossy().into_owned();
    let engines = Engines::load(config, diarize)?;
    let title = json!(stem(file));
    run(engines, samples, config, speakers, progress, |t| {
        t.meta.insert("title".into(), title);
        t.meta.insert("source".into(), json!(source));
    })
}

/// `prepare` gets the transcript before its speakers are compared with known people.
fn run(mut engines: Engines, samples: Vec<f32>, config: &Config, speakers: Option<usize>, progress: Progress, prepare: impl FnOnce(&mut Transcript)) -> Result<Transcribed> {
    let mut transcript = engines.transcribe(&samples, speakers, progress)?;
    prepare(&mut transcript);
    transcript.meta.insert("asr_model".into(), json!(config.asr.model));
    let channels = [(String::new(), samples)];
    let mut done = Transcribed { samples: Vec::new(), transcript, exemplars: None, matches: Vec::new(), warning: None };
    if let Err(e) = recognise(&engines, &channels, config, &mut done) {
        done.warning = Some(format!("{e:#}"));
    }
    let [(_, samples)] = channels;
    Ok(Transcribed { samples, ..done })
}

/// Transcribes a session's recording again, with the settings of today. The old transcript
/// is kept in `versions/`; names given to speakers stay. Returns a warning, if any.
pub fn refine(session: &Path, config: &Config, speakers: Option<usize>, progress: Progress) -> Result<Option<String>> {
    let path = transcript_path(session);
    let old = Transcript::load(&path)?;
    let mut channels = recording(session)?;
    anyhow::ensure!(channels.len() == 1, "This session has several channels, which only the Python app can transcribe again so far");
    progress(pipeline::Stage::Diarize, 0.0)?;
    let done = run(Engines::load(config, true)?, channels.remove(0).1, config, speakers, progress, |new| {
        new.take_speakers_of(&old);
        let mut meta = old.meta.clone();
        meta.extend(std::mem::take(&mut new.meta));
        meta.insert("refined".into(), json!(true));
        new.meta = meta;
    })?;
    keep_version(&path)?;
    // The old voices belong to the old lines
    Exemplars::forget(session)?;
    if let Some(exemplars) = &done.exemplars {
        exemplars.save(session)?;
    }
    done.transcript.save(&path)?;
    Ok(done.warning)
}

fn recognise(engines: &Engines, channels: &identity::Channels, config: &Config, done: &mut Transcribed) -> Result<()> {
    let settings = &config.speakers;
    if !settings.identify_known && !settings.store_voiceprints {
        return Ok(());
    }
    let Some(mut exemplars) = engines.exemplars(channels, &done.transcript)?.filter(|e| !e.items.is_empty()) else { return Ok(()) };
    let mut result = Ok(());
    if settings.identify_known {
        let found = config.voiceprints().and_then(|p| Voiceprints::open(&p)).and_then(|db| identity::identify(&mut done.transcript, &mut exemplars, settings, &db));
        result = found.map(|matches| done.matches = matches).context("Known people were not recognised");
    }
    // also if that failed: it can be done again later
    if settings.store_voiceprints {
        match identity::may_store(settings) {
            Ok(()) => done.exemplars = Some(exemplars),
            Err(e) => result = result.and(Err(e.context("The voices were not stored with the session"))),
        }
    }
    result
}

fn stem(file: &Path) -> String {
    file.file_stem().unwrap_or_default().to_string_lossy().into_owned()
}

/// Stores a transcribed file as a new session; returns its folder.
pub fn save(file: &Path, done: &Transcribed, config: &Config, keep_audio: bool) -> Result<PathBuf> {
    let transcript = &done.transcript;
    let dir = new_dir(&config.sessions_dir()?, &stem(file))?;
    if keep_audio {
        audio::save_flac(&dir.join(AUDIO), &done.samples)?;
    }
    if let Some(exemplars) = &done.exemplars {
        exemplars.save(&dir)?;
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
    std::fs::write(dir.join(META), toml::to_string(&meta)?)?;
    transcript.save(&dir.join(TRANSCRIPT))?; // last: a folder with it is complete
    Ok(dir)
}

/// A session's audio by channel: its recording, or the file it was made from.
pub fn recording(session: &Path) -> Result<Vec<(String, Vec<f32>)>> {
    let mut found = Vec::new();
    for entry in std::fs::read_dir(session)?.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        let channel = if name == AUDIO { Some("") } else { name.strip_prefix("audio-").and_then(|n| n.strip_suffix(".flac")) };
        if let Some(channel) = channel {
            found.push((channel.to_string(), audio::load(&entry.path())?));
        }
    }
    found.sort_by(|a, b| a.0.cmp(&b.0));
    if found.is_empty() {
        let meta: toml::Table = std::fs::read_to_string(session.join(META)).unwrap_or_default().parse()?;
        let source = meta.get("source").and_then(|s| s.as_str()).map(PathBuf::from).filter(|s| s.is_file());
        found.push((String::new(), audio::load(&source.context("This session has no audio any more")?)?));
    }
    Ok(found)
}

/// Copies a transcript into `versions/`, named by when it was last written.
pub fn keep_version(path: &Path) -> Result<()> {
    let written: chrono::DateTime<chrono::Local> = std::fs::metadata(path)?.modified()?.into();
    let folder = path.parent().context("no folder")?.join("versions");
    std::fs::create_dir_all(&folder)?;
    let base = format!("{}.{}", stem(path), written.format("%Y-%m-%d_%H%M%S"));
    let target = (0..).map(|n| folder.join(if n == 0 { format!("{base}.json") } else { format!("{base}_{n}.json") })).find(|p| !p.exists());
    std::fs::copy(path, target.expect("there are always more numbers"))?;
    Ok(())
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
        let done = Transcribed { samples: vec![0.0; 1600], transcript, exemplars: None, matches: Vec::new(), warning: None };
        let first = save(Path::new("/x/Talk 1.mp3"), &done, &config, true).unwrap();
        let second = save(Path::new("/x/Talk 1.mp3"), &done, &config, false).unwrap();
        assert_ne!(first, second);
        assert!(first.join("audio.flac").is_file() && !second.join("audio.flac").exists());
        assert_eq!(list(root.path()).len(), 2);
        let shown = info(&second).unwrap();
        assert_eq!((shown.seconds, shown.speakers, shown.title), (1.0, 0, second.file_name().unwrap().to_string_lossy().into_owned()));
        let back = Transcript::load(&transcript_path(&first)).unwrap();
        assert_eq!(back.segments, done.transcript.segments);
        assert_eq!(recording(&first).unwrap()[0].1.len(), 1600);
        assert!(recording(&second).is_err()); // the file is gone
        keep_version(&transcript_path(&first)).unwrap();
        keep_version(&transcript_path(&first)).unwrap();
        assert_eq!(std::fs::read_dir(first.join("versions")).unwrap().count(), 2);
        assert!(!first.join("transcript.json.tmp").exists());
    }
}
