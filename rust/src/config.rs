//! The configuration, read from the same `config.toml` as the Python app. Settings that
//! nothing here uses yet are left alone: this only reads.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

const APP_NAME: &str = "transcribe";

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct Asr {
    /// A whisper.cpp model name ("small") or the path of a ggml file
    pub model: String,
    /// auto | cpu | gpu
    pub device: String,
    pub languages: Vec<String>,
    pub beam_size: i32,
    /// 0 = at most 8 of the computer's
    pub cpu_threads: i32,
    pub style_prompt: bool,
    pub vad_threshold: f32,
    pub vad_threshold_narrowband: f32,
    pub vocabulary: Vec<String>,
    pub corrections: BTreeMap<String, String>,
}

impl Default for Asr {
    fn default() -> Self {
        Self {
            model: "small".into(),
            device: "auto".into(),
            languages: vec!["de".into(), "en".into()],
            beam_size: 5,
            cpu_threads: 0,
            style_prompt: true,
            vad_threshold: 0.5,
            vad_threshold_narrowband: 0.25,
            vocabulary: Vec::new(),
            corrections: BTreeMap::new(),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct Speakers {
    pub segmentation_model: String,
    pub embedding_model: String,
    pub diarize_threshold: f32,
    pub resegment: bool,
    /// How similar a voice must be to be the same speaker during a live transcription
    pub live_threshold: f32,
    pub live_threshold_narrowband: f32,
    /// estimate | silhouette
    pub speaker_count: String,
    pub min_speaker_share: f64,
    /// 0 = half the CPU cores
    pub num_threads: i32,
    /// Label speakers who match stored voiceprints
    pub identify_known: bool,
    /// Join speakers who were recognised as the same person
    pub merge_known: bool,
    /// Off: nothing about voices is ever stored
    pub store_voiceprints: bool,
    pub encrypt_voiceprints: bool,
    pub match_threshold_high: f64,
    pub match_threshold_low: f64,
    pub match_margin: f64,
    pub max_exemplars_per_person: usize,
}

impl Default for Speakers {
    fn default() -> Self {
        Self {
            segmentation_model: "pyannote-segmentation-3.0".into(),
            embedding_model: "nemo-titanet-small".into(),
            diarize_threshold: 0.5,
            resegment: true,
            live_threshold: 0.4,
            live_threshold_narrowband: 0.6,
            speaker_count: "estimate".into(),
            min_speaker_share: 0.03,
            num_threads: 0,
            identify_known: true,
            merge_known: true,
            store_voiceprints: true,
            encrypt_voiceprints: false,
            match_threshold_high: 0.75,
            match_threshold_low: 0.60,
            match_margin: 0.10,
            max_exemplars_per_person: 30,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct Live {
    /// Seconds of new audio between two transcriptions
    pub step: f64,
    /// The pause in seconds that ends an utterance
    pub end_silence: f64,
    /// Seconds after which an utterance is passed on although it goes on
    pub max_buffer: f64,
    pub beam_size: i32,
    /// Transcribe the recording again at the end
    pub refine: bool,
    /// The Whisper model for that; empty: the same
    pub refine_model: String,
}

impl Default for Live {
    fn default() -> Self {
        Self { step: 1.0, end_silence: 0.4, max_buffer: 12.0, beam_size: 1, refine: true, refine_model: String::new() }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct Ui {
    /// auto (the system's) | en | de
    pub language: String,
}

impl Default for Ui {
    fn default() -> Self {
        Self { language: "auto".into() }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct Config {
    pub asr: Asr,
    pub speakers: Speakers,
    pub live: Live,
    pub ui: Ui,
    pub sessions_dir: String,
    pub keep_file_audio: bool,
    /// Another database of known people than the usual one; not a setting
    #[serde(skip)]
    pub voiceprints: Option<PathBuf>,
    /// Where the settings are saved; without it they are not
    #[serde(skip)]
    pub file: Option<PathBuf>,
}

impl Default for Config {
    fn default() -> Self {
        Self { asr: Asr::default(), speakers: Speakers::default(), live: Live::default(), ui: Ui::default(), sessions_dir: String::new(), keep_file_audio: true, voiceprints: None, file: None }
    }
}

impl Config {
    pub fn load() -> Result<Self> {
        let path = app_folder(dirs::config_dir())?.join("config.toml");
        Ok(Self { file: Some(path.clone()), ..if path.exists() { Self::read(&path)? } else { Self::default() } })
    }

    pub fn read(path: &Path) -> Result<Self> {
        toml::from_str(&std::fs::read_to_string(path)?).with_context(|| format!("{}", path.display()))
    }

    /// Writes what differs from the file. All else in it stays: comments, and the settings
    /// that only the Python app has.
    pub fn save(&self) -> Result<()> {
        let Some(path) = &self.file else { return Ok(()) };
        let text = if path.exists() { std::fs::read_to_string(path)? } else { String::new() };
        let mut document: toml_edit::DocumentMut = text.parse().with_context(|| format!("{}", path.display()))?;
        let old = toml::Table::try_from(toml::from_str::<Self>(&text)?)?;
        change(document.as_table_mut(), &old, &toml::Table::try_from(self)?)?;
        std::fs::create_dir_all(path.parent().context("no folder")?)?;
        // The old file stays complete until the new one is
        let new = path.with_extension("toml.tmp");
        std::fs::write(&new, document.to_string())?;
        Ok(std::fs::rename(new, path)?)
    }

    pub fn voiceprints(&self) -> Result<PathBuf> {
        match &self.voiceprints {
            Some(path) => Ok(path.clone()),
            None => Ok(app_folder(dirs::data_dir())?.join("voiceprints.sqlite")),
        }
    }

    pub fn sessions_dir(&self) -> Result<PathBuf> {
        if !self.sessions_dir.is_empty() {
            return Ok(PathBuf::from(&self.sessions_dir));
        }
        Ok(app_folder(dirs::data_dir())?.join("sessions"))
    }
}

/// This app's folder in one of the user's, the same as the Python app's.
pub(crate) fn app_folder(user: Option<PathBuf>) -> Result<PathBuf> {
    // There: %LOCALAPPDATA%\\<company>\\<app>, and the app's name for want of a company
    let user = if cfg!(windows) { dirs::data_local_dir().map(|dir| dir.join(APP_NAME)) } else { user };
    Ok(user.context(tr!("the user has no folder for settings and data", "Es gibt keinen Ordner für Einstellungen und Daten"))?.join(APP_NAME))
}

fn change(document: &mut toml_edit::Table, old: &toml::Table, new: &toml::Table) -> Result<()> {
    for (key, value) in new.iter().filter(|(key, value)| old.get(*key) != Some(value)) {
        match (value, old.get(key)) {
            // the sections; the corrections are one setting
            (toml::Value::Table(new), Some(toml::Value::Table(old))) if key != "corrections" => {
                let section = document.entry(key).or_insert(toml_edit::table());
                change(section.as_table_mut().with_context(|| tr!("[{key}] is not a section", "[{key}] ist kein Abschnitt"))?, old, new)?;
            }
            _ => document[key] = item(value)?,
        }
    }
    Ok(())
}

fn item(value: &toml::Value) -> Result<toml_edit::Item> {
    use toml::Value;
    Ok(match value {
        // from f32, which 0.05 is not exact in
        Value::Float(f) => toml_edit::value((f * 1e6).round() / 1e6),
        Value::Integer(i) => toml_edit::value(*i),
        Value::Boolean(b) => toml_edit::value(*b),
        Value::String(s) => toml_edit::value(s),
        Value::Array(a) => toml_edit::value(a.iter().filter_map(Value::as_str).collect::<toml_edit::Array>()),
        Value::Table(t) => {
            let mut table = toml_edit::Table::new();
            t.iter().try_for_each(|(k, v)| item(v).map(|v| drop(table.insert(k, v))))?;
            toml_edit::Item::Table(table)
        }
        Value::Datetime(_) => anyhow::bail!("no setting is a date"),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn settings_of_the_python_app_are_read() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.toml");
        std::fs::write(&path, "sessions_dir = \"/x\"\n[asr]\nengine = \"faster-whisper\"\nmodel = \"base\"\n[asr.corrections]\nFanfress = \"Fentriss\"\n[live]\nstep = 1.0\n").unwrap();
        let c = Config::read(&path).unwrap();
        assert_eq!((c.asr.model.as_str(), c.asr.beam_size, c.asr.corrections["Fanfress"].as_str()), ("base", 5, "Fentriss"));
        assert_eq!(c.sessions_dir().unwrap(), PathBuf::from("/x"));
        assert!(c.keep_file_audio);
    }

    #[test]
    fn saving_changes_only_what_differs() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("new/config.toml");
        let new = Config { file: Some(path.clone()), ..Default::default() };
        new.save().unwrap();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "");
        let text = "keep_file_audio = true # yes\n\n[asr]\n# mine\nengine = \"faster-whisper\"\nmodel = \"base\"\n\n[live]\nstep = 1.0\n";
        std::fs::write(&path, text).unwrap();
        let mut c = Config { file: Some(path.clone()), ..Config::read(&path).unwrap() };
        c.save().unwrap();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), text);
        c.asr.model = "small".into();
        c.asr.languages = vec!["en".into()];
        c.asr.corrections.insert("Fan Fress".into(), "Fentriss".into());
        c.speakers.diarize_threshold = 0.45;
        c.save().unwrap();
        let saved = std::fs::read_to_string(&path).unwrap();
        assert!(["# yes", "# mine\nengine = \"faster-whisper\"\nmodel = \"small\"", "step = 1.0", "languages = [\"en\"]", "[speakers]\ndiarize_threshold = 0.45\n", "[asr.corrections]\n\"Fan Fress\" = \"Fentriss\""].iter().all(|x| saved.contains(x)), "{saved}");
        let mut back = Config::read(&path).unwrap();
        assert_eq!((back.asr.corrections.len(), back.speakers.diarize_threshold), (1, 0.45));
        back.file = Some(path.clone());
        back.asr.corrections.clear();
        back.save().unwrap();
        assert!(Config::read(&path).unwrap().asr.corrections.is_empty());
    }
}
