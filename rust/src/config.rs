//! The configuration, read from the same `config.toml` as the Python app. Settings that
//! nothing here uses yet are left alone: this only reads.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use serde::Deserialize;

const APP_NAME: &str = "transcribe";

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
}

impl Default for Config {
    fn default() -> Self {
        Self { asr: Asr::default(), speakers: Speakers::default(), sessions_dir: String::new(), keep_file_audio: true }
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

    pub fn sessions_dir(&self) -> Result<PathBuf> {
        if !self.sessions_dir.is_empty() {
            return Ok(PathBuf::from(&self.sessions_dir));
        }
        Ok(dirs::data_dir().context("no data folder")?.join(APP_NAME).join("sessions"))
    }
}

fn models_dir() -> Result<PathBuf> {
    if let Some(dir) = std::env::var_os("TRANSCRIBE_MODELS_DIR").filter(|d| !d.is_empty()) {
        return Ok(PathBuf::from(dir));
    }
    Ok(dirs::cache_dir().context("no cache folder")?.join(APP_NAME).join("models"))
}

/// The model files, where the Python app downloads them to.
pub fn whisper_model(name: &str) -> Result<PathBuf> {
    if name.ends_with(".bin") {
        return present(PathBuf::from(name), name, "");
    }
    present(models_dir()?.join("whisper.cpp").join(format!("ggml-{name}.bin")), &format!("ggml:{name}"), &python_app(&format!("ggml:{name}")))
}

pub fn vad_model() -> Result<PathBuf> {
    present(models_dir()?.join("whisper.cpp").join("ggml-silero-v6.2.0.bin"), "ggml-silero-v6.2.0.bin", "Get it from https://huggingface.co/ggml-org/whisper-vad")
}

/// A speech model in ONNX format: the only such file in its folder, or `model.onnx` of an
/// unpacked archive.
pub fn onnx_model(name: &str) -> Result<PathBuf> {
    let dir = models_dir()?.join(name);
    let mut folders = vec![dir.clone()];
    while let Some(folder) = folders.pop() {
        let mut files: Vec<PathBuf> = Vec::new();
        for entry in std::fs::read_dir(&folder).into_iter().flatten().flatten() {
            let path = entry.path();
            if path.is_dir() {
                folders.push(path);
            } else if path.extension().is_some_and(|e| e == "onnx") {
                files.push(path);
            }
        }
        files.sort();
        if let Some(model) = files.iter().find(|f| f.file_name().is_some_and(|n| n == "model.onnx")).or(files.first()) {
            return Ok(model.clone());
        }
    }
    present(dir, name, &python_app(name))
}

fn python_app(model: &str) -> String {
    format!("Download it with the Python app: models download {model}")
}

fn present(path: PathBuf, name: &str, how: &str) -> Result<PathBuf> {
    if !path.is_file() {
        bail!("The model {name} is missing ({}). {how}", path.display());
    }
    Ok(path)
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
