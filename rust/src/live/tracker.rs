//! Who speaks, decided at once for each sentence: the speaker with the most similar voice so
//! far, or a new one. The transcription after the recording does it better, with all at hand.
//! (`../src/transcribe/speakers/live_tracker.py` has the measurements.)

use std::collections::VecDeque;

use crate::bandwidth::{high_band_ratio, median, CUTOFF};

const MIN_NEW_S: f64 = 1.0; // less speech never makes a new speaker
const MAX_WEIGHT_S: f64 = 3.0; // one sentence counts at most this much

pub struct Tracker {
    threshold: f32,
    /// Voices are more alike on the telephone
    narrowband_threshold: f32,
    most: Option<usize>,
    /// The sum of a speaker's voices; empty before the first
    voices: Vec<(String, Vec<f32>)>,
    last: Option<String>,
}

fn length(v: &[f32]) -> f32 {
    v.iter().map(|x| x * x).sum::<f32>().sqrt().max(f32::MIN_POSITIVE)
}

impl Tracker {
    /// `most`: the number of speakers, if it is known.
    pub fn new(threshold: f32, narrowband_threshold: f32, most: Option<usize>) -> Self {
        Self { threshold, narrowband_threshold, most, voices: Vec::new(), last: None }
    }

    /// The speaker of a sentence. Without a voice (too short) it is the one before.
    pub fn assign(&mut self, voice: Option<&[f32]>, seconds: f64, narrowband: bool) -> String {
        let Some(voice) = voice.filter(|v| !v.is_empty()) else {
            let speaker = match self.last.clone() {
                Some(last) => last,
                None => self.add(),
            };
            self.last = Some(speaker.clone());
            return speaker;
        };
        let scale = length(voice);
        let similarity = |sum: &[f32]| sum.iter().zip(voice).map(|(a, b)| a * b).sum::<f32>() / (scale * length(sum));
        let known = self.voices.iter().filter(|v| !v.1.is_empty()).map(|v| (similarity(&v.1), &v.0));
        let best = known.max_by(|a, b| a.0.total_cmp(&b.0)).map(|(s, id)| (s, id.clone()));
        let threshold = if narrowband { self.narrowband_threshold } else { self.threshold };
        let full = self.most.is_some_and(|n| self.voices.len() >= n);
        let speaker = match best {
            Some((similarity, id)) if similarity >= threshold || seconds < MIN_NEW_S || full => id,
            Some(_) => self.add(),
            // Someone who had only said "Yes" gets this voice
            None => self.voices.first().map(|v| v.0.clone()).unwrap_or_else(|| self.add()),
        };
        let weight = seconds.min(MAX_WEIGHT_S) as f32 / scale;
        let sum = &mut self.voices.iter_mut().find(|v| v.0 == speaker).expect("was added").1;
        sum.resize(voice.len(), 0.0);
        sum.iter_mut().zip(voice).for_each(|(a, b)| *a += weight * b);
        self.last = Some(speaker.clone());
        speaker
    }

    fn add(&mut self) -> String {
        let id = format!("S{}", self.voices.len() + 1);
        self.voices.push((id.clone(), Vec::new()));
        id
    }
}

/// Is a channel a telephone's? Decided by its last sentences, so that one odd one does not
/// change it.
#[derive(Default)]
pub struct Bandwidth(VecDeque<f64>);

impl Bandwidth {
    pub fn is_narrowband(&mut self, audio: &[f32]) -> bool {
        self.0.extend(high_band_ratio(audio));
        if self.0.len() > 15 {
            self.0.pop_front();
        }
        !self.0.is_empty() && median(&mut self.0.iter().copied().collect::<Vec<_>>()) < CUTOFF
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn similar_voices_are_one_speaker() {
        let mut t = Tracker::new(0.4, 0.6, None);
        let (a, b) = ([1.0, 0.1, 0.0], [0.0, 0.1, 1.0]);
        assert_eq!(t.assign(None, 0.2, false), "S1");
        assert_eq!(t.assign(Some(&a), 2.0, false), "S1"); // the one without a voice yet
        assert_eq!(t.assign(Some(&b), 0.5, false), "S1"); // too short for someone new
        assert_eq!(t.assign(Some(&b), 2.0, false), "S2");
        assert_eq!(t.assign(None, 0.2, false), "S2");
        assert_eq!(t.assign(Some(&[1.0, 0.0, 0.2]), 2.0, false), "S1");
        // between the two: on the telephone that is someone else
        assert_eq!(t.assign(Some(&[0.0, 1.0, 0.7]), 2.0, false), "S2");
        assert_eq!(t.assign(Some(&[0.0, 1.0, 0.0]), 2.0, true), "S3");
    }

    #[test]
    fn there_are_no_more_speakers_than_known() {
        let mut t = Tracker::new(0.4, 0.6, Some(1));
        assert_eq!(t.assign(Some(&[1.0, 0.0]), 2.0, false), "S1");
        assert_eq!(t.assign(Some(&[0.0, 1.0]), 9.0, false), "S1");
    }
}
