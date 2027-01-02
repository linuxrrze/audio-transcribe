//! From audio to transcript: speakers, their languages, speech recognition in pieces of one
//! language, and who said what.
//!
//! Whisper picks one language per call and cannot be told "German or English". So each
//! speaker's language is found first, and turns in the same language are transcribed
//! together.

use std::time::Instant;

use anyhow::Result;
use serde_json::{json, Map, Value};

use crate::align::{assign_speakers, words_to_segments, Turn};
use crate::asr::Whisper;
use crate::bandwidth::is_narrowband;
use crate::config::{Config, Speakers};
use crate::diarize::Diarizer;
use crate::model::{Speaker, Transcript, Word};
use crate::resegment::{resegment, speaker_count, Count};
use crate::vocabulary::Vocabulary;
use crate::{first_max, slice, SAMPLE_RATE};

const PROBE_S: f64 = 30.0; // audio per speaker for finding the language
const MIN_TURN_FOR_LANGUAGE: f64 = 2.0;
const CONFIDENT: f64 = 0.95; // less sure about a speaker: decide for each turn

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    Diarize,
    Language,
    Transcribe,
    Speakers,
}

/// Gets the stage and the share of it that is done; an error cancels.
pub type Progress<'a> = &'a mut dyn FnMut(Stage, f64) -> Result<()>;

/// The loaded models.
pub struct Engines {
    whisper: Whisper,
    diarizer: Option<Diarizer>,
    speakers: Speakers,
    vocabulary: Vocabulary,
    languages: Vec<String>,
}

impl Engines {
    pub fn load(config: &Config, diarize: bool) -> Result<Self> {
        let hints = vocabulary(config).hints();
        let (whisper, diarizer) = std::thread::scope(|scope| {
            let diarizer = scope.spawn(|| diarize.then(|| Diarizer::new(&config.speakers)).transpose());
            (Whisper::new(&config.asr, hints), diarizer.join().expect("loading the speaker models"))
        });
        Self::of(whisper?, diarizer?, config)
    }

    /// With a speech recogniser that is loaded already.
    pub fn with(whisper: Whisper, config: &Config, diarize: bool) -> Result<Self> {
        Self::of(whisper, diarize.then(|| Diarizer::new(&config.speakers)).transpose()?, config)
    }

    fn of(whisper: Whisper, diarizer: Option<Diarizer>, config: &Config) -> Result<Self> {
        anyhow::ensure!(!config.asr.languages.is_empty(), tr!("asr.languages is empty", "asr.languages ist leer"));
        Ok(Self { whisper, diarizer, speakers: config.speakers.clone(), vocabulary: vocabulary(config), languages: config.asr.languages.clone() })
    }

    pub fn transcribe(&mut self, audio: &[f32], num_speakers: Option<usize>, progress: Progress) -> Result<Transcript> {
        let duration = audio.len() as f64 / SAMPLE_RATE as f64;
        let mut timings = Map::new();
        let mut time = |name: &str, since: Instant| timings.insert(name.into(), json!(rounded(since.elapsed().as_secs_f64(), 2)));

        let started = Instant::now();
        let mut turns = Vec::new();
        progress(Stage::Diarize, 0.0)?;
        if let Some(diarizer) = &self.diarizer {
            turns = renumbered(diarizer.diarize(audio, num_speakers, |share| {
                // Not cancellable here; the next report is right after it
                let _ = progress(Stage::Diarize, share);
            })?);
            time("diarize_s", started);
        }
        progress(Stage::Diarize, 1.0)?;

        let started = Instant::now();
        let found = self.find_languages(audio, &turns, duration)?;
        time("language_s", started);
        progress(Stage::Language, 1.0)?;

        let started = Instant::now();
        let mut words = Vec::new();
        for chunk in &found.chunks {
            let part = slice(audio, chunk.t0, chunk.t1);
            let report = |seconds: f64| progress(Stage::Transcribe, ((chunk.t0 + seconds) / duration).min(1.0));
            let mut new = self.whisper.transcribe(part, Some(&chunk.language), report)?;
            new.iter_mut().for_each(|w| {
                w.t0 += chunk.t0;
                w.t1 += chunk.t0;
            });
            words.extend(new);
        }
        time("transcribe_s", started);
        progress(Stage::Transcribe, 1.0)?;

        words = self.vocabulary.correct(words);
        if let (Some(diarizer), false) = (&self.diarizer, turns.is_empty()) {
            assign_speakers(&mut words, &turns);
            if self.speakers.resegment {
                let started = Instant::now();
                progress(Stage::Speakers, 0.0)?;
                let narrowband = is_narrowband(audio);
                let most = speaker_count(&turns, self.speakers.min_speaker_share, narrowband);
                let count = match num_speakers {
                    Some(n) => Count::Exactly(n),
                    None if self.speakers.speaker_count == "silhouette" => Count::UpTo(most),
                    None => Count::Exactly(most),
                };
                resegment(&mut words, audio, narrowband, count, |clip| diarizer.embed(clip))?;
                time("resegment_s", started);
            }
        }
        progress(Stage::Speakers, 1.0)?;

        let names = first_appearance(&words);
        let renamed = |id: &str| names.iter().position(|n| n == id).map(|i| format!("S{}", i + 1));
        for word in &mut words {
            word.speaker_id = word.speaker_id.as_deref().and_then(renamed);
        }
        let mut segments = Vec::new();
        for chunk in &found.chunks {
            let inside = words.iter().filter(|w| w.t0 >= chunk.t0 && w.t0 < chunk.t1).cloned();
            segments.extend(words_to_segments(inside, Some(&chunk.language)));
        }
        let speakers = (1..=names.len())
            .map(|n| Speaker { id: format!("S{n}"), label: format!("Speaker {n}"), person_id: None, confirmed: false, suggestion: None, score: None })
            .collect();
        let meta = json!({
            "duration_s": rounded(duration, 3),
            "languages": self.languages,
            "speaker_languages": found.speakers.iter().filter_map(|s| Some((renamed(&s.id)?, json!(s.language)))).collect::<Map<_, _>>(),
            "speaker_language_probs": found.speakers.iter().filter(|s| !s.probabilities.is_empty())
                .filter_map(|s| Some((renamed(&s.id)?, s.probabilities.iter().map(|(lang, p)| (lang.clone(), json!(rounded(*p, 4)))).collect())))
                .collect::<Map<String, Value>>(),
            "per_turn_language": found.speakers.iter().filter(|s| s.mixed).map(|s| renamed(&s.id).unwrap_or(s.id.clone())).collect::<Vec<_>>(),
            "asr_engine": Whisper::NAME,
            "diarizer": self.diarizer.as_ref().map(|_| Diarizer::NAME),
            "timings": timings,
        });
        let Value::Object(meta) = meta else { unreachable!("meta is an object") };
        let mut transcript = Transcript::new(segments, speakers, meta);
        transcript.number_segments();
        Ok(transcript)
    }

    /// What voices sound like, if speakers are told apart.
    pub fn diarizer(&self) -> Option<&Diarizer> {
        self.diarizer.as_ref()
    }

    fn find_languages(&mut self, audio: &[f32], turns: &[Turn], duration: f64) -> Result<Languages> {
        let mut ids: Vec<&str> = Vec::new();
        for turn in turns {
            if !ids.contains(&turn.speaker.as_str()) {
                ids.push(&turn.speaker);
            }
        }
        if let [only] = self.languages.as_slice() {
            let speakers = ids.iter().map(|id| SpeakerLanguage { id: id.to_string(), language: only.clone(), probabilities: Vec::new(), mixed: false }).collect();
            return Ok(Languages { chunks: vec![Chunk { t0: 0.0, t1: duration, language: only.clone() }], speakers });
        }
        if turns.is_empty() {
            return self.languages_of_regions(audio, duration);
        }
        let mut speakers = Vec::new();
        for id in ids {
            let own: Vec<&Turn> = turns.iter().filter(|t| t.speaker == id).collect();
            let probabilities = self.whisper.detect_language(&probe(audio, own), &self.languages)?;
            let mixed = probabilities.iter().all(|p| p.1 < CONFIDENT);
            speakers.push(SpeakerLanguage { id: id.into(), language: most_likely(&probabilities), probabilities, mixed });
        }
        let mut languages = Vec::new();
        for turn in turns {
            let speaker = speakers.iter().find(|s| s.id == turn.speaker).expect("every speaker was asked about");
            // Someone who mixes languages, or two people taken for one: Whisper would drop
            // or translate the other language
            languages.push(if speaker.mixed && turn.t1 - turn.t0 >= MIN_TURN_FOR_LANGUAGE {
                most_likely(&self.whisper.detect_language(slice(audio, turn.t0, turn.t1), &self.languages)?)
            } else {
                speaker.language.clone()
            });
        }
        let spans: Vec<(f64, f64)> = turns.iter().map(|t| (t.t0, t.t1)).collect();
        Ok(Languages { chunks: plan_chunks(&spans, &languages, duration), speakers })
    }

    /// Without speakers, each stretch of speech has its language; short ones follow the one
    /// before.
    fn languages_of_regions(&mut self, audio: &[f32], duration: f64) -> Result<Languages> {
        let mut regions = self.whisper.speech_regions(audio)?;
        if regions.is_empty() {
            regions.push((0.0, duration));
        }
        let mut found: Vec<Option<String>> = Vec::new();
        for &(t0, t1) in &regions {
            let long = t1 - t0 >= MIN_TURN_FOR_LANGUAGE;
            found.push(long.then(|| self.whisper.detect_language(slice(audio, t0, t1), &self.languages)).transpose()?.map(|p| most_likely(&p)));
        }
        let mut current = match found.iter().flatten().next() {
            Some(language) => language.clone(),
            None => most_likely(&self.whisper.detect_language(slice(audio, 0.0, PROBE_S), &self.languages)?),
        };
        let languages: Vec<String> = found
            .into_iter()
            .map(|language| {
                current = language.unwrap_or_else(|| current.clone());
                current.clone()
            })
            .collect();
        Ok(Languages { chunks: plan_chunks(&regions, &languages, duration), speakers: Vec::new() })
    }
}

pub(crate) fn vocabulary(config: &Config) -> Vocabulary {
    Vocabulary { terms: config.asr.vocabulary.clone(), corrections: config.asr.corrections.clone() }
}

struct Languages {
    chunks: Vec<Chunk>,
    speakers: Vec<SpeakerLanguage>,
}

struct SpeakerLanguage {
    id: String,
    language: String,
    probabilities: Vec<(String, f64)>,
    mixed: bool,
}

/// A part of the recording that is transcribed in one language.
#[derive(Clone, Debug, PartialEq)]
struct Chunk {
    t0: f64,
    t1: f64,
    language: String,
}

fn rounded(value: f64, digits: i32) -> f64 {
    let factor = 10f64.powi(digits);
    (value * factor).round() / factor
}

fn most_likely(probabilities: &[(String, f64)]) -> String {
    first_max(probabilities).unwrap_or_default()
}

/// Speakers become S1, S2, ... in order of first appearance.
fn renumbered(mut turns: Vec<Turn>) -> Vec<Turn> {
    turns.sort_by(|a, b| a.t0.total_cmp(&b.t0));
    let mut known: Vec<String> = Vec::new();
    for turn in &mut turns {
        let number = known.iter().position(|k| *k == turn.speaker).unwrap_or_else(|| {
            known.push(turn.speaker.clone());
            known.len() - 1
        });
        turn.speaker = format!("S{}", number + 1);
    }
    turns
}

fn first_appearance(words: &[Word]) -> Vec<String> {
    let mut sorted: Vec<&Word> = words.iter().collect();
    sorted.sort_by(|a, b| a.t0.total_cmp(&b.t0));
    let mut names: Vec<String> = Vec::new();
    for id in sorted.into_iter().filter_map(|w| w.speaker_id.as_ref()) {
        if !names.contains(id) {
            names.push(id.clone());
        }
    }
    names
}

/// A speaker's longest turns, up to `PROBE_S` together.
fn probe(audio: &[f32], mut turns: Vec<&Turn>) -> Vec<f32> {
    turns.sort_by(|a, b| (b.t1 - b.t0).total_cmp(&(a.t1 - a.t0)));
    let (mut out, mut total) = (Vec::new(), 0.0);
    for turn in turns {
        let take = (turn.t1 - turn.t0).min(PROBE_S - total);
        if take <= 0.0 {
            break;
        }
        out.extend_from_slice(slice(audio, turn.t0, turn.t0 + take));
        total += take;
    }
    out
}

/// Splits the recording where the language changes, in the middle of the gap.
fn plan_chunks(spans: &[(f64, f64)], languages: &[String], duration: f64) -> Vec<Chunk> {
    let mut chunks = Vec::new();
    let (mut start, mut language, mut end) = (0.0, &languages[0], spans[0].1);
    for (&(t0, t1), next) in spans.iter().zip(languages).skip(1) {
        if next != language {
            let cut = if t0 > end { (end + t0) / 2.0 } else { t0 };
            chunks.push(Chunk { t0: start, t1: cut, language: language.clone() });
            (start, language) = (cut, next);
        }
        end = end.max(t1);
    }
    chunks.push(Chunk { t0: start, t1: duration, language: language.clone() });
    chunks
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::align::tests::turn;

    #[test]
    fn chunks_change_with_the_language() {
        let languages = ["de", "de", "en"].map(String::from);
        let chunks = plan_chunks(&[(0.0, 2.0), (2.0, 4.0), (5.0, 9.0)], &languages, 10.0);
        assert_eq!(chunks, [Chunk { t0: 0.0, t1: 4.5, language: "de".into() }, Chunk { t0: 4.5, t1: 10.0, language: "en".into() }]);
    }

    #[test]
    fn speakers_are_numbered_by_first_appearance() {
        let turns = renumbered(vec![turn(5.0, 6.0, "S1"), turn(0.0, 1.0, "S9"), turn(7.0, 8.0, "S9")]);
        assert_eq!(turns.iter().map(|t| t.speaker.as_str()).collect::<Vec<_>>(), ["S1", "S2", "S1"]);
    }

    #[test]
    fn the_probe_takes_the_longest_turns() {
        let audio = vec![0.0; 60 * SAMPLE_RATE];
        let (a, b) = (turn(0.0, 5.0, "S1"), turn(10.0, 40.0, "S1"));
        assert_eq!(probe(&audio, vec![&a, &b]).len(), 30 * SAMPLE_RATE);
        assert_eq!(probe(&audio, vec![&a]).len(), 5 * SAMPLE_RATE);
    }
}
