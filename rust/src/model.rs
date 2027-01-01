//! The transcript, stored as `transcript.json` in a session folder (schema version 1, the
//! same as the Python app: it refuses files with unknown fields).

use std::path::Path;

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

pub const SCHEMA_VERSION: u32 = 1;

fn one() -> f64 {
    1.0
}

fn default_channel() -> String {
    "default".into()
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Word {
    pub text: String,
    pub t0: f64,
    pub t1: f64,
    #[serde(default = "one")]
    pub confidence: f64,
    #[serde(default)]
    pub speaker_id: Option<String>,
    /// Several people talk at once
    #[serde(default)]
    pub overlap: bool,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Segment {
    pub t0: f64,
    pub t1: f64,
    #[serde(default)]
    pub words: Vec<Word>,
    #[serde(default)]
    pub speaker_id: Option<String>,
    #[serde(default)]
    pub lang: Option<String>,
    #[serde(default = "default_channel")]
    pub channel_id: String,
    #[serde(default)]
    pub id: String,
}

impl Segment {
    pub fn text(&self) -> String {
        self.words.iter().map(|w| w.text.as_str()).collect::<String>().trim().to_string()
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Speaker {
    pub id: String,
    pub label: String,
    #[serde(default)]
    pub person_id: Option<i64>,
    /// Named by the user; automatic identification keeps it
    #[serde(default)]
    pub confirmed: bool,
    /// "Is this <name>?"
    #[serde(default)]
    pub suggestion: Option<String>,
    #[serde(default)]
    pub score: Option<f64>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Transcript {
    schema_version: u32,
    #[serde(default)]
    pub meta: Map<String, Value>,
    #[serde(default)]
    pub speakers: Vec<Speaker>,
    #[serde(default)]
    pub segments: Vec<Segment>,
}

impl Transcript {
    pub fn new(segments: Vec<Segment>, speakers: Vec<Speaker>, meta: Map<String, Value>) -> Self {
        Self { schema_version: SCHEMA_VERSION, meta, speakers, segments }
    }

    pub fn load(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path).with_context(|| format!("{}", path.display()))?;
        let t: Self = serde_json::from_str(&text).with_context(|| format!("{}", path.display()))?;
        if t.schema_version != SCHEMA_VERSION {
            bail!("Unsupported transcript schema: {}", t.schema_version);
        }
        Ok(t)
    }

    /// Replaces the file in one step, so that a crash leaves the old or the new one.
    pub fn save(&self, path: &Path) -> Result<()> {
        let tmp = path.with_extension("json.tmp");
        std::fs::write(&tmp, serde_json::to_string_pretty(self)?)?;
        std::fs::rename(&tmp, path)?;
        Ok(())
    }

    pub fn number_segments(&mut self) {
        for (i, segment) in self.segments.iter_mut().enumerate() {
            segment.id = format!("seg-{i}");
        }
    }

    /// How long someone speaks.
    pub fn seconds_of(&self, speaker: &str) -> f64 {
        self.segments.iter().filter(|s| s.speaker_id.as_deref() == Some(speaker)).map(|s| s.t1 - s.t0).sum()
    }

    /// All that `drop` says becomes `keep`'s.
    pub fn merge_speakers(&mut self, keep: &str, drop: &str) {
        let words = self.segments.iter_mut().flat_map(|s| std::iter::once(&mut s.speaker_id).chain(s.words.iter_mut().map(|w| &mut w.speaker_id)));
        words.filter(|id| id.as_deref() == Some(drop)).for_each(|id| *id = Some(keep.into()));
        self.speakers.retain(|s| s.id != drop);
    }

    pub fn speaker_label(&self, id: &str) -> String {
        match self.speakers.iter().find(|s| s.id == id) {
            Some(speaker) => speaker.label.clone(),
            None => format!("Speaker {}", id.trim_start_matches('S')),
        }
    }
}
