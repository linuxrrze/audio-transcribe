//! Session folders: `<sessions>/<time>_<name>` with `transcript.json`, `session.toml` and the
//! recording `audio.flac`, the same as the Python app's.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use serde_json::{json, Map, Value};

use crate::asr::Whisper;
use crate::config::Config;
use crate::diarize::Diarizer;
use crate::identity::{self, Exemplars, Match};
use crate::live::{load_parts, recording_names, suppress_echo};
use crate::model::{Segment, Speaker, Transcript};
use crate::pipeline::{Engines, Progress};
use crate::voiceprints::Voiceprints;
use crate::{audio, pipeline};

pub const TRANSCRIPT: &str = "transcript.json";
/// The transcript of a recording in progress. It stays, also if the recording was interrupted.
pub const LIVE_TRANSCRIPT: &str = "transcript.live.json";
const META: &str = "session.toml";

/// The transcript file of a session folder; a file is taken as it is. A recording that was
/// interrupted has only the live one.
pub fn transcript_path(session: &Path) -> PathBuf {
    if !session.is_dir() {
        return session.to_path_buf();
    }
    let (last, live) = (session.join(TRANSCRIPT), session.join(LIVE_TRANSCRIPT));
    if live.is_file() && !last.exists() { live } else { last }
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
    /// It was recorded, not transcribed from a file
    pub recorded: bool,
    /// Transcribed again after the recording, or later
    pub refined: bool,
    /// There is only what was written during the recording: it goes on, or was interrupted
    pub unfinished: bool,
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
    let live = session.join(LIVE_TRANSCRIPT).is_file();
    Some(Info {
        recorded: live || head.meta.get("channels").and_then(Value::as_array).is_some_and(|c| !c.is_empty()),
        refined: head.meta.get("refined").and_then(Value::as_bool).unwrap_or_default(),
        unfinished: live && !session.join(TRANSCRIPT).exists(),
        title: title.unwrap_or_else(|| session.file_name().unwrap_or_default().to_string_lossy().into_owned()),
        seconds: head.meta.get("duration_s").and_then(Value::as_f64).or(head.segments.last().map(|s| s.t1)).unwrap_or_default(),
        speakers: head.speakers.len(),
        path: session.into(),
    })
}

/// The session folders, newest first.
pub fn list(root: &Path) -> Vec<PathBuf> {
    let mut found: Vec<PathBuf> =
        std::fs::read_dir(root).into_iter().flatten().flatten().map(|e| e.path()).filter(|p| p.is_dir() && transcript_path(p).is_file()).collect();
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

pub(crate) fn new_dir(root: &Path, name: &str) -> Result<PathBuf> {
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

impl Transcribed {
    pub(crate) fn new(transcript: Transcript) -> Self {
        Self { samples: Vec::new(), transcript, exemplars: None, matches: Vec::new(), warning: None }
    }
}

/// Transcribes an audio or video file without storing anything.
pub fn transcribe(file: &Path, config: &Config, diarize: bool, speakers: Option<usize>, progress: Progress) -> Result<Transcribed> {
    let samples = audio::load(file)?;
    progress(pipeline::Stage::Diarize, 0.0)?;
    let source = std::path::absolute(file)?.to_string_lossy().into_owned();
    let mut engines = Engines::load(config, diarize)?;
    let mut transcript = engines.transcribe(&samples, speakers, progress)?;
    for (key, value) in [("title", stem(file)), ("source", source), ("asr_model", config.asr.model.clone())] {
        transcript.meta.insert(key.into(), json!(value));
    }
    let channels = [(String::new(), samples)];
    let mut done = recognised(&engines, &channels, config, transcript);
    let [(_, samples)] = channels;
    done.samples = samples;
    Ok(done)
}

/// Transcribes a session's recording again, with the settings of today. The old transcript
/// is kept in `versions/`; names given to speakers stay. `speakers` is how many there are on
/// each channel. Returns a warning, if any.
pub fn refine(session: &Path, config: &Config, speakers: Option<usize>, progress: Progress) -> Result<Option<String>> {
    let old = Transcript::load(&transcript_path(session))?;
    let (channels, original) = sound(session)?;
    progress(pipeline::Stage::Diarize, 0.0)?;
    let mut engines = Engines::load(config, true)?;
    let transcript = again(&mut engines, &channels, &old, config, speakers, progress)?;
    let done = recognised(&engines, &channels, config, transcript);
    if original && config.keep_file_audio {
        audio::save_flac(&session.join(recording_names("").1), &channels[0].1)?;
    }
    let path = session.join(TRANSCRIPT);
    if path.exists() {
        keep_version(&path)?;
    }
    // The old voices belong to the old lines
    Exemplars::forget(session)?;
    if let Some(exemplars) = &done.exemplars {
        exemplars.save(session, config.speakers.encrypt_voiceprints)?;
    }
    done.transcript.save(&path)?;
    Ok(done.warning)
}

/// Transcribes a recording that has the transcript `old` already, each channel on its own,
/// with this number of `speakers` if that is known.
pub(crate) fn again(engines: &mut Engines, channels: &identity::Channels, old: &Transcript, config: &Config, speakers: Option<usize>, progress: Progress) -> Result<Transcript> {
    let several = channels.len() > 1;
    let (mut segments, mut people): (Vec<Segment>, Vec<Speaker>) = Default::default();
    let (mut meta, mut found) = (old.meta.clone(), Map::new());
    for (channel, samples) in channels {
        if samples.is_empty() {
            continue;
        }
        let mut new = engines.transcribe(samples, speakers, &mut *progress)?;
        let mut before = old.clone();
        if several {
            before.segments.retain(|s| s.channel_id == *channel);
        }
        new.take_speakers_of(&before, &people);
        if several {
            new.segments.iter_mut().for_each(|s| s.channel_id = channel.clone());
        }
        segments.append(&mut new.segments);
        for speaker in new.speakers {
            if !people.iter().any(|s| s.id == speaker.id) {
                people.push(speaker);
            }
        }
        add_meta(&mut found, new.meta);
    }
    meta.extend(found);
    if several {
        meta.insert("echo_segments_dropped".into(), json!(suppress_echo(&mut segments)));
    }
    meta.insert("asr_model".into(), json!(config.asr.model));
    meta.insert("refined".into(), json!(true));
    segments.sort_by(|a, b| a.t0.total_cmp(&b.t0));
    people.retain(|p| segments.iter().any(|s| s.speaker_id.as_ref() == Some(&p.id)));
    people.sort_by_key(|s| s.id.trim_start_matches('S').parse::<u32>().unwrap_or(u32::MAX));
    let mut all = Transcript::new(segments, people, meta);
    all.number_segments();
    Ok(all)
}

/// Adds what is known about another channel: its speakers; times add up, and the recording is
/// as long as its longest channel.
fn add_meta(all: &mut Map<String, Value>, new: Map<String, Value>) {
    for (key, value) in new {
        let number = |v: &Value| v.as_f64().unwrap_or_default();
        match (all.get_mut(&key), value) {
            (Some(Value::Object(old)), Value::Object(new)) if key == "timings" => {
                new.iter().for_each(|(k, v)| drop(old.insert(k.clone(), json!(((old.get(k).map_or(0.0, number) + number(v)) * 100.0).round() / 100.0))));
            }
            (Some(Value::Object(old)), Value::Object(new)) => old.extend(new),
            (Some(Value::Array(old)), Value::Array(new)) if key == "per_turn_language" => old.extend(new),
            (Some(old), new) if key == "duration_s" => *old = json!(number(old).max(number(&new))),
            (_, value) => drop(all.insert(key, value)),
        }
    }
}

fn recognised(engines: &Engines, channels: &identity::Channels, config: &Config, transcript: Transcript) -> Transcribed {
    let mut done = Transcribed::new(transcript);
    if let Some(diarizer) = engines.diarizer() {
        if let Err(e) = recognise(&mut |clip| diarizer.embed(clip), channels, config, &mut done) {
            done.warning = Some(format!("{e:#}"));
        }
    }
    done
}

/// Finds the voices of a transcript's speakers and who they are. `embed` gives the voice in
/// a piece of audio.
pub(crate) fn recognise(embed: &mut dyn FnMut(&[f32]) -> Result<Vec<f32>>, channels: &identity::Channels, config: &Config, done: &mut Transcribed) -> Result<()> {
    let settings = &config.speakers;
    if !settings.identify_known && !settings.store_voiceprints {
        return Ok(());
    }
    let mut exemplars = identity::extract(channels, &done.transcript, &settings.embedding_model, embed)?;
    if exemplars.items.is_empty() {
        return Ok(());
    }
    let mut result = Ok(());
    if settings.identify_known {
        let found = Voiceprints::of(config).and_then(|db| identity::identify(&mut done.transcript, &mut exemplars, settings, &db));
        result = found.map(|matches| done.matches = matches).context(tr!("Known people were not recognised", "Bekannte Personen wurden nicht erkannt"));
    }
    // also if that failed: it can be done again later
    if settings.store_voiceprints {
        // Without a key it must not fail at the end, when the transcript is to be stored
        match if settings.encrypt_voiceprints { Voiceprints::of(config).and_then(|db| db.cipher()).map(drop) } else { Ok(()) } {
            Ok(()) => done.exemplars = Some(exemplars),
            Err(e) => result = result.and(Err(e.context(tr!("The voices were not stored with the session", "Die Stimmen wurden nicht mit der Sitzung gespeichert")))),
        }
    }
    result
}

fn stem(file: &Path) -> String {
    file.file_stem().unwrap_or_default().to_string_lossy().into_owned()
}

/// Stores a transcribed file as a new session; returns its folder.
pub fn save(file: &Path, done: &Transcribed, config: &Config, keep_audio: bool) -> Result<PathBuf> {
    let dir = new_dir(&config.sessions_dir()?, &stem(file))?;
    if keep_audio {
        audio::save_flac(&dir.join(recording_names("").1), &done.samples)?;
    }
    write(&dir, done, config)?;
    Ok(dir)
}

/// Writes all but the recording into a session's folder.
pub(crate) fn write(dir: &Path, done: &Transcribed, config: &Config) -> Result<()> {
    let transcript = &done.transcript;
    if let Some(exemplars) = &done.exemplars {
        exemplars.save(dir, config.speakers.encrypt_voiceprints)?;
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
    transcript.save(&dir.join(TRANSCRIPT)) // last: a folder with it is complete
}

/// A session's audio by channel: its recording, or the file it was made from.
pub fn recording(session: &Path) -> Result<Vec<(String, Vec<f32>)>> {
    Ok(sound(session)?.0)
}

/// A channel's name, and what it recorded.
type Channel = (String, Vec<f32>);

/// Also whether it is from the original file, as the session has no recording.
fn sound(session: &Path) -> Result<(Vec<Channel>, bool)> {
    let mut found: Vec<(String, Vec<f32>)> = Vec::new();
    for entry in std::fs::read_dir(session)?.flatten() {
        let (path, name) = (entry.path(), entry.file_name().to_string_lossy().into_owned());
        let parts = path.is_dir(); // of a recording that was interrupted
        let Some(name) = (if parts { Some(name.as_str()) } else { name.strip_suffix(".flac") }) else { continue };
        let Some(channel) = (if name == "audio" { Some("") } else { name.strip_prefix("audio-") }) else { continue };
        if parts && session.join(recording_names(channel).1).exists() {
            continue;
        }
        found.push((channel.to_string(), if parts { load_parts(&path)? } else { audio::load(&path)? }));
    }
    found.retain(|f| !f.1.is_empty());
    found.sort_by(|a, b| a.0.cmp(&b.0));
    let original = found.is_empty();
    if original {
        let meta: toml::Table = std::fs::read_to_string(session.join(META)).unwrap_or_default().parse()?;
        let source = meta.get("source").and_then(|s| s.as_str()).map(PathBuf::from).filter(|s| s.is_file());
        found.push((String::new(), audio::load(&source.context(tr!("This session has no audio any more", "Zu dieser Sitzung gibt es keinen Ton mehr"))?)?));
    }
    Ok((found, original))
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
    fn channels_are_described_together() {
        let object = |v: Value| v.as_object().unwrap().clone();
        let mut all = Map::new();
        add_meta(&mut all, object(json!({"duration_s": 3.5, "speaker_languages": {"S1": "de"}, "timings": {"diarize_s": 0.1}, "per_turn_language": ["S1"], "diarizer": "x"})));
        add_meta(&mut all, object(json!({"duration_s": 3.0, "speaker_languages": {"S2": "en"}, "timings": {"diarize_s": 0.2}, "per_turn_language": [], "diarizer": "x"})));
        let expected = json!({"duration_s": 3.5, "speaker_languages": {"S1": "de", "S2": "en"}, "timings": {"diarize_s": 0.3}, "per_turn_language": ["S1"], "diarizer": "x"});
        assert_eq!(Value::Object(all), expected);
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
        std::fs::write(root.path().join("zzz.txt"), "no session").unwrap();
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
        // A recording that was interrupted, then one that is complete
        let state = || info(&second).map(|i| (i.recorded, i.refined, i.unfinished)).unwrap();
        assert_eq!(state(), (false, false, false));
        std::fs::rename(second.join(TRANSCRIPT), second.join(LIVE_TRANSCRIPT)).unwrap();
        assert_eq!(state(), (true, false, true));
        let mut complete = done.transcript.clone();
        complete.meta.extend([("refined".to_string(), json!(true)), ("channels".to_string(), json!(["mic"]))]);
        complete.save(&second.join(TRANSCRIPT)).unwrap();
        assert_eq!(state(), (true, true, false));
    }
}
