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
            bail!(tr!("Unsupported transcript schema: {}", "Unbekannte Version des Transkripts: {}", t.schema_version));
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

    /// Speakers who talk when one of `old` did get that one's id and name. Others get new ids,
    /// none of `taken`.
    pub fn take_speakers_of(&mut self, old: &Transcript, taken: &[Speaker]) {
        let mut shared: Vec<(f64, &str, &str)> = Vec::new();
        for new in &self.speakers {
            for before in &old.speakers {
                let spans = |t: &'_ Transcript, id: &str| t.segments.iter().filter(|s| s.speaker_id.as_deref() == Some(id)).map(|s| (s.t0, s.t1)).collect::<Vec<_>>();
                let theirs = spans(old, &before.id);
                let both = spans(self, &new.id).iter().flat_map(|a| theirs.iter().map(move |b| (a.1.min(b.1) - a.0.max(b.0)).max(0.0))).sum::<f64>();
                if both > 0.0 {
                    shared.push((both, &new.id, &before.id));
                }
            }
        }
        shared.sort_by(|a, b| b.0.total_cmp(&a.0));
        let mut ids: Vec<(String, String)> = Vec::new();
        for (_, new, before) in shared {
            if !ids.iter().any(|i| i.0 == new || i.1 == before) {
                ids.push((new.into(), before.into()));
            }
        }
        for new in &self.speakers {
            if !ids.iter().any(|i| i.0 == new.id) {
                let id = crate::editing::free_speaker(old.speakers.iter().chain(taken).map(|s| s.id.as_str()).chain(ids.iter().map(|i| i.1.as_str())));
                ids.push((new.id.clone(), id));
            }
        }
        let renamed = |id: &str| ids.iter().find(|i| i.0 == id).map(|i| i.1.clone());
        for segment in &mut self.segments {
            segment.speaker_id = segment.speaker_id.as_deref().and_then(renamed);
            segment.words.iter_mut().for_each(|w| w.speaker_id = w.speaker_id.as_deref().and_then(renamed));
        }
        for speaker in &mut self.speakers {
            speaker.id = renamed(&speaker.id).expect("all have an id");
            match old.speakers.iter().find(|s| s.id == speaker.id) {
                Some(before) => *speaker = Speaker { suggestion: None, score: None, ..before.clone() },
                None => speaker.label = format!("Speaker {}", speaker.id.trim_start_matches('S')),
            }
        }
        for key in ["speaker_languages", "speaker_language_probs"] {
            if let Some(Value::Object(by_speaker)) = self.meta.get_mut(key) {
                *by_speaker = std::mem::take(by_speaker).into_iter().map(|(id, v)| (renamed(&id).unwrap_or(id), v)).collect();
            }
        }
        if let Some(Value::Array(ids)) = self.meta.get_mut("per_turn_language") {
            ids.iter_mut().for_each(|id| *id = id.as_str().and_then(renamed).map_or_else(|| id.clone(), Value::String));
        }
        self.speakers.sort_by_key(|s| s.id.trim_start_matches('S').parse::<u32>().unwrap_or(u32::MAX));
    }

    pub fn speaker_label(&self, id: &str) -> String {
        match self.speakers.iter().find(|s| s.id == id) {
            Some(speaker) => speaker.label.clone(),
            None => format!("Speaker {}", id.trim_start_matches('S')),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn speakers_keep_their_names_in_a_new_transcript() {
        let of = |spans: &[(f64, f64, &str)], speakers: &[(&str, &str)]| {
            let segments = spans.iter().map(|(t0, t1, id)| Segment { t0: *t0, t1: *t1, words: Vec::new(), speaker_id: Some(id.to_string()), lang: None, channel_id: "default".into(), id: String::new() });
            let speakers = speakers.iter().map(|(id, label)| Speaker { id: id.to_string(), label: label.to_string(), person_id: None, confirmed: true, suggestion: None, score: None });
            Transcript::new(segments.collect(), speakers.collect(), Default::default())
        };
        let old = of(&[(0.0, 5.0, "S1"), (5.0, 9.0, "S2")], &[("S1", "Anna"), ("S2", "Ben")]);
        // found in another order, and one more
        let mut new = of(&[(0.0, 1.0, "S3"), (1.0, 5.2, "S2"), (5.2, 9.0, "S1")], &[("S1", "Speaker 1"), ("S2", "Speaker 2"), ("S3", "Speaker 3")]);
        new.take_speakers_of(&old, &[]);
        assert_eq!(new.segments.iter().map(|s| s.speaker_id.as_deref().unwrap()).collect::<Vec<_>>(), ["S3", "S1", "S2"]);
        assert_eq!(new.speakers.iter().map(|s| (s.id.as_str(), s.label.as_str())).collect::<Vec<_>>(), [("S1", "Anna"), ("S2", "Ben"), ("S3", "Speaker 3")]);
    }
}
