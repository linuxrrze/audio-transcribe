//! Transcripts as text.

use crate::model::Transcript;

pub fn clock(t: f64) -> String {
    let t = t as u64;
    format!("{:02}:{:02}:{:02}", t / 3600, t / 60 % 60, t % 60)
}

pub fn txt(transcript: &Transcript) -> String {
    let mut out = String::new();
    for segment in &transcript.segments {
        let who = segment.speaker_id.as_deref().map(|id| format!("{}: ", transcript.speaker_label(id))).unwrap_or_default();
        out += &format!("[{}] {who}{}\n", clock(segment.t0), segment.text());
    }
    out
}

pub fn json(transcript: &Transcript) -> anyhow::Result<String> {
    Ok(serde_json::to_string_pretty(transcript)? + "\n")
}
