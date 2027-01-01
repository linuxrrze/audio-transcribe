//! Transcripts as text, subtitles and data.

use crate::lang;
use crate::model::{Segment, Transcript};

#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
pub enum Format {
    Txt,
    Md,
    Srt,
    Vtt,
    Json,
}

impl Format {
    pub const ALL: [Self; 5] = [Self::Txt, Self::Md, Self::Srt, Self::Vtt, Self::Json];

    /// Also the file extension
    pub fn name(self) -> &'static str {
        match self {
            Self::Txt => "txt",
            Self::Md => "md",
            Self::Srt => "srt",
            Self::Vtt => "vtt",
            Self::Json => "json",
        }
    }

    pub fn render(self, t: &Transcript) -> anyhow::Result<String> {
        let speaker = |s: &Segment| s.speaker_id.as_deref().map(|id| lang::label(&t.speaker_label(id)));
        let lines = || t.segments.iter();
        Ok(match self {
            Self::Txt => lines().map(|s| format!("[{}] {}{}\n", clock(s.t0), speaker(s).map(|n| n + ": ").unwrap_or_default(), s.text())).collect(),
            Self::Md => {
                let title = t.meta.get("title").and_then(|t| t.as_str()).filter(|t| !t.is_empty()).map_or_else(|| tr!("Transcript", "Transkript"), String::from);
                let line = |s: &Segment| format!("{}_{}_  \n{}\n", speaker(s).map(|n| format!("**{n}** ")).unwrap_or_default(), clock(s.t0), s.text());
                format!("# {title}\n\n{}", lines().map(line).collect::<Vec<_>>().join("\n"))
            }
            Self::Srt => {
                let block = |(i, s): (usize, &Segment)| format!("{}\n{} --> {}\n{}{}\n", i + 1, time(s.t0, ','), time(s.t1, ','), speaker(s).map(|n| format!("[{n}] ")).unwrap_or_default(), s.text());
                lines().enumerate().map(block).collect::<Vec<_>>().join("\n")
            }
            Self::Vtt => {
                let block = |s: &Segment| format!("\n{} --> {}\n{}{}\n", time(s.t0, '.'), time(s.t1, '.'), speaker(s).map(|n| format!("<v {}>", escaped(&n))).unwrap_or_default(), escaped(&s.text()));
                format!("WEBVTT\n{}", lines().map(block).collect::<String>())
            }
            Self::Json => serde_json::to_string_pretty(t)? + "\n",
        })
    }
}

/// WebVTT reads these as markup.
fn escaped(text: &str) -> String {
    text.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;")
}

pub fn clock(t: f64) -> String {
    let t = t as u64;
    format!("{:02}:{:02}:{:02}", t / 3600, t / 60 % 60, t % 60)
}

fn time(t: f64, point: char) -> String {
    let ms = (t * 1000.0).round() as u64;
    format!("{}{point}{:03}", clock((ms / 1000) as f64), ms % 1000)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::align::{tests::word, words_to_segments};
    use crate::model::Speaker;

    #[test]
    fn all_formats() {
        let mut segments = words_to_segments([word(" Hi!", 0.0, 1.9996)], Some("en"));
        segments[0].speaker_id = Some("S1".into());
        segments.extend(words_to_segments([word(" a", 3661.5, 3662.0), word(" <b.", 3662.0, 3662.25)], Some("en")));
        let speaker = Speaker { id: "S1".into(), label: "Anna".into(), person_id: None, confirmed: true, suggestion: None, score: None };
        let t = Transcript::new(segments, vec![speaker], Default::default());
        let of = |f: Format| f.render(&t).unwrap();
        assert_eq!(of(Format::Txt), "[00:00:00] Anna: Hi!\n[01:01:01] a <b.\n");
        assert_eq!(of(Format::Md), "# Transcript\n\n**Anna** _00:00:00_  \nHi!\n\n_01:01:01_  \na <b.\n");
        assert_eq!(of(Format::Srt), "1\n00:00:00,000 --> 00:00:02,000\n[Anna] Hi!\n\n2\n01:01:01,500 --> 01:01:02,250\na <b.\n");
        assert_eq!(of(Format::Vtt), "WEBVTT\n\n00:00:00.000 --> 00:00:02.000\n<v Anna>Hi!\n\n01:01:01.500 --> 01:01:02.250\na &lt;b.\n");
        assert!(of(Format::Json).starts_with('{'));
    }
}
