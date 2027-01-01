//! The configuration, read from the same `config.toml` as the Python app. Settings that
//! nothing here uses yet are left alone: this only reads.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use serde::Deserialize;

pub(crate) const APP_NAME: &str = "transcribe";

#[derive(Clone, Debug, Deserialize)]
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

#[derive(Clone, Debug, Deserialize)]
#[serde(default)]
pub struct Speakers {
    pub segmentation_model: String,
    pub embedding_model: String,
    pub diarize_threshold: f32,
    pub resegment: bool,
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

#[derive(Clone, Debug, Deserialize)]
#[serde(default)]
pub struct Config {
    pub asr: Asr,
    pub speakers: Speakers,
    pub sessions_dir: String,
    pub keep_file_audio: bool,
    /// Another database of known people than the usual one; not a setting
    #[serde(skip)]
    pub voiceprints: Option<PathBuf>,
}

impl Default for Config {
    fn default() -> Self {
        Self { asr: Asr::default(), speakers: Speakers::default(), sessions_dir: String::new(), keep_file_audio: true, voiceprints: None }
    }
}

impl Config {
    pub fn load() -> Result<Self> {
        let path = dirs::config_dir().context("no configuration folder")?.join(APP_NAME).join("config.toml");
        if !path.exists() {
            return Ok(Self::default());
        }
        Self::read(&path)
    }

    pub fn read(path: &Path) -> Result<Self> {
        toml::from_str(&std::fs::read_to_string(path)?).with_context(|| format!("{}", path.display()))
    }

    pub fn voiceprints(&self) -> Result<PathBuf> {
        match &self.voiceprints {
            Some(path) => Ok(path.clone()),
            None => Ok(dirs::data_dir().context("no data folder")?.join(APP_NAME).join("voiceprints.sqlite")),
        }
    }

    pub fn sessions_dir(&self) -> Result<PathBuf> {
        if !self.sessions_dir.is_empty() {
            return Ok(PathBuf::from(&self.sessions_dir));
        }
        Ok(dirs::data_dir().context("no data folder")?.join(APP_NAME).join("sessions"))
    }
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
}
