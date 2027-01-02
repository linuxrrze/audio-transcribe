//! Second pass over the speakers. The diarizer merges quick changes of speaker; the
//! transcript knows where they can be: at sentence ends and pauses. So each phrase gets its
//! own voice embedding, and these are clustered again.
//! (`../src/transcribe/diarize/resegment.py` has the measurements behind the numbers.)

use std::collections::{BTreeMap, BTreeSet};

use anyhow::Result;

use crate::align::{is_sentence_end, Turn};
use crate::cluster::{cluster, cluster_best, normalized};
use crate::model::Word;
use crate::{add, first_max, slice};

const PHRASE_GAP: f64 = 0.5;
/// On the telephone a short phrase says little about the voice, and pauses within a sentence
/// are as often a rough word time.
const PHRASE_GAP_NARROWBAND: f64 = 1.5;
/// There the diarizer splits people into larger pieces, too.
const MIN_SHARE_NARROWBAND: f64 = 0.05;
const MIN_PHRASE: f64 = 0.6; // shorter ones are not reliable and follow another phrase
const MAX_SPEAKERS: usize = 15;
const MIN_SPEAKER_S: f64 = 3.0;
const PAD: f64 = 0.05;

/// How many speakers there are.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Count {
    Exactly(usize),
    /// At most this many; take the number that separates the voices best
    UpTo(usize),
}

/// Speakers of the diarizer with a meaningful amount of speech; the others are most likely
/// pieces of them.
pub fn speaker_count(turns: &[Turn], min_share: f64, narrowband: bool) -> usize {
    let min_share = if narrowband { min_share.max(MIN_SHARE_NARROWBAND) } else { min_share };
    let mut speech: Vec<(&str, f64)> = Vec::new();
    for turn in turns {
        add(&mut speech, turn.speaker.as_str(), turn.t1 - turn.t0);
    }
    let least = MIN_SPEAKER_S.max(min_share * speech.iter().map(|s| s.1).sum::<f64>());
    speech.iter().filter(|s| s.1 >= least).count().clamp(1, MAX_SPEAKERS)
}

/// A phrase: words `from..to`, and the speaker the diarizer gave most of it.
struct Phrase {
    from: usize,
    to: usize,
    t0: f64,
    t1: f64,
    speaker: String,
}

fn phrases(words: &[Word], gap: f64) -> Vec<Phrase> {
    let (mut out, mut from) = (Vec::new(), 0);
    for to in 1..=words.len() {
        if to < words.len() && words[to].t0 - words[to - 1].t1 < gap && !is_sentence_end(&words[to - 1].text) {
            continue;
        }
        let mut weight: Vec<(&str, f64)> = Vec::new();
        for word in &words[from..to] {
            if let Some(speaker) = &word.speaker_id {
                add(&mut weight, speaker, word.t1 - word.t0);
            }
        }
        if let Some(speaker) = first_max(&weight) {
            out.push(Phrase { from, to, t0: words[from].t0, t1: words[to - 1].t1, speaker: speaker.into() });
        }
        from = to;
    }
    out
}

/// Gives the words new speakers; returns how many phrases changed. With too little speech
/// the words keep theirs.
pub fn resegment(words: &mut [Word], audio: &[f32], narrowband: bool, count: Count, mut embed: impl FnMut(&[f32]) -> Result<Vec<f32>>) -> Result<usize> {
    let phrases = phrases(words, if narrowband { PHRASE_GAP_NARROWBAND } else { PHRASE_GAP });
    let long: Vec<usize> = (0..phrases.len()).filter(|i| phrases[*i].t1 - phrases[*i].t0 >= MIN_PHRASE).collect();
    let (k_max, needed) = match count {
        Count::Exactly(k) => (k, 2 * k),
        Count::UpTo(k) => (k, 4),
    };
    if k_max < 2 || long.len() < needed {
        return Ok(0);
    }
    let mut vectors = Vec::with_capacity(long.len());
    for &i in &long {
        vectors.push(embed(slice(audio, phrases[i].t0 - PAD, phrases[i].t1 + PAD))?);
    }
    let x = normalized(&vectors);
    let labels = match count {
        Count::Exactly(k) => cluster(&x, k),
        Count::UpTo(k) => cluster_best(&x, k),
    };
    let names = name_clusters(words, &phrases, &long, &labels);

    let mut new: Vec<Option<&str>> = vec![None; phrases.len()];
    for (&i, label) in long.iter().zip(&labels) {
        new[i] = Some(&names[label]);
    }
    // A short phrase follows the nearest long one of the same diarizer speaker, or of any
    // if that speaker has none (then it is most likely a spurious one)
    let changes: Vec<(usize, usize, String)> = phrases
        .iter()
        .enumerate()
        .map(|(i, phrase)| {
            let same: Vec<usize> = long.iter().copied().filter(|j| phrases[*j].speaker == phrase.speaker).collect();
            let candidates = if same.is_empty() { &long } else { &same };
            let gap = |j: usize| (phrases[j].t0 - phrase.t0).abs();
            let nearest = candidates.iter().copied().min_by(|a, b| gap(*a).total_cmp(&gap(*b)));
            let speaker = new[i].or_else(|| nearest.and_then(|j| new[j])).unwrap_or(&phrase.speaker);
            (phrase.from, phrase.to, speaker.to_string())
        })
        .collect();
    let mut changed = 0;
    for (from, to, speaker) in changes {
        changed += usize::from(words[from..to].iter().any(|w| w.speaker_id.as_deref() != Some(&speaker)));
        words[from..to].iter_mut().for_each(|w| w.speaker_id = Some(speaker.clone()));
    }
    Ok(changed)
}

/// Each cluster keeps the name of the diarizer speaker it shares most speech with, one to
/// one; the others get new names.
fn name_clusters(words: &[Word], phrases: &[Phrase], long: &[usize], labels: &[usize]) -> BTreeMap<usize, String> {
    let mut overlap: Vec<((usize, &str), f64)> = Vec::new();
    for (&i, &label) in long.iter().zip(labels) {
        add(&mut overlap, (label, phrases[i].speaker.as_str()), phrases[i].t1 - phrases[i].t0);
    }
    overlap.sort_by(|a, b| b.1.total_cmp(&a.1));
    let mut names: BTreeMap<usize, String> = BTreeMap::new();
    for ((label, speaker), _) in overlap {
        if !names.contains_key(&label) && !names.values().any(|n| n == speaker) {
            names.insert(label, speaker.to_string());
        }
    }
    let number = |s: &String| s.get(1..).and_then(|n| n.parse::<usize>().ok());
    let mut next = words.iter().filter_map(|w| w.speaker_id.as_ref()).filter_map(number).max().unwrap_or(0);
    for label in labels.iter().copied().collect::<BTreeSet<_>>() {
        names.entry(label).or_insert_with(|| {
            next += 1;
            format!("S{next}")
        });
    }
    names
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::align::tests::{turn, word};
    use crate::SAMPLE_RATE;

    /// Two voices take turns, a sentence each; the samples say which voice it is.
    fn dialogue(sentences: usize) -> (Vec<Word>, Vec<f32>) {
        let mut audio = vec![0.0; sentences * SAMPLE_RATE];
        let words = (0..sentences)
            .map(|i| {
                audio[i * SAMPLE_RATE..(i + 1) * SAMPLE_RATE].fill(if i % 2 == 0 { 1.0 } else { -1.0 });
                Word { speaker_id: Some("S1".into()), ..word(" Yes!", i as f64 + 0.1, i as f64 + 0.9) }
            })
            .collect();
        (words, audio)
    }

    fn embed(clip: &[f32]) -> Result<Vec<f32>> {
        Ok(vec![clip[clip.len() / 2], 0.1])
    }

    #[test]
    fn merged_speakers_are_separated() {
        let (mut words, audio) = dialogue(6);
        assert_eq!(resegment(&mut words, &audio, false, Count::Exactly(2), embed).unwrap(), 3);
        let speakers: Vec<_> = words.iter().map(|w| w.speaker_id.clone().unwrap()).collect();
        assert_eq!(speakers, ["S1", "S2", "S1", "S2", "S1", "S2"]);
    }

    #[test]
    fn too_little_speech_changes_nothing() {
        let (mut words, audio) = dialogue(3);
        assert_eq!(resegment(&mut words, &audio, false, Count::Exactly(2), embed).unwrap(), 0);
        assert_eq!(resegment(&mut words, &audio, false, Count::Exactly(1), embed).unwrap(), 0);
    }

    #[test]
    fn short_phrases_follow_the_nearest_long_one() {
        let (mut words, audio) = dialogue(6);
        words.push(Word { speaker_id: Some("S7".into()), ..word(" Hm.", 5.95, 6.0) });
        resegment(&mut words, &audio, false, Count::Exactly(2), embed).unwrap();
        assert_eq!(words[6].speaker_id, words[5].speaker_id);
    }

    #[test]
    fn crumbs_do_not_count_as_speakers() {
        let turns = [turn(0.0, 100.0, "S1"), turn(100.0, 150.0, "S2"), turn(150.0, 153.5, "S3"), turn(154.0, 155.0, "S4")];
        assert_eq!(speaker_count(&turns, 0.03, false), 2);
        assert_eq!(speaker_count(&turns, 0.0, false), 3);
        assert_eq!(speaker_count(&[], 0.03, false), 1);
        let turns = [turn(0.0, 100.0, "S1"), turn(100.0, 104.5, "S2")];
        assert_eq!((speaker_count(&turns, 0.03, false), speaker_count(&turns, 0.03, true)), (2, 1)); // telephone
    }

    #[test]
    fn short_pauses_do_not_split_phrases_on_the_telephone() {
        let words = [word(" So", 0.0, 0.5), word(" then", 1.5, 2.0), word(" yes", 4.0, 4.5)].map(|w| Word { speaker_id: Some("S1".into()), ..w });
        assert_eq!(phrases(&words, PHRASE_GAP).len(), 3);
        assert_eq!(phrases(&words, PHRASE_GAP_NARROWBAND).len(), 2);
    }
}
