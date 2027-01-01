//! Which speaker said which word, and words grouped into segments.

use crate::model::{Segment, Word};
use crate::{add, first_max};

#[derive(Clone, Debug, PartialEq)]
pub struct Turn {
    pub t0: f64,
    pub t1: f64,
    pub speaker: String,
}

const MAX_GAP: f64 = 0.5;

/// Gives each word the speaker whose turns overlap it most, or the nearest turn's within
/// `MAX_GAP`. `turns` are sorted by start.
pub fn assign_speakers(words: &mut [Word], turns: &[Turn]) {
    for word in words.iter_mut() {
        let mut overlap: Vec<(&str, f64)> = Vec::new();
        for turn in turns.iter().take_while(|t| t.t0 < word.t1) {
            let shared = word.t1.min(turn.t1) - word.t0.max(turn.t0);
            if shared > 0.0 {
                add(&mut overlap, turn.speaker.as_str(), shared);
            }
        }
        if let Some(speaker) = first_max(&overlap) {
            word.speaker_id = Some(speaker.to_string());
            word.overlap = overlap.len() > 1;
            continue;
        }
        let gap = |t: &Turn| (t.t0 - word.t1).abs().min((word.t0 - t.t1).abs());
        if let Some(nearest) = turns.iter().min_by(|a, b| gap(a).total_cmp(&gap(b))).filter(|t| gap(t) <= MAX_GAP) {
            word.speaker_id = Some(nearest.speaker.clone());
        }
    }
    fill_from_neighbours(words, 2.0 * MAX_GAP);
}

/// Words outside every turn take the speaker of the nearer neighbour.
fn fill_from_neighbours(words: &mut [Word], max_gap: f64) {
    for i in 0..words.len() {
        if words[i].speaker_id.is_some() {
            continue;
        }
        let before = i.checked_sub(1).map(|p| (words[i].t0 - words[p].t1, words[p].speaker_id.clone()));
        let after = words[i + 1..].iter().find(|w| w.speaker_id.is_some()).map(|w| (w.t0 - words[i].t1, w.speaker_id.clone()));
        let nearest = [before, after].into_iter().flatten().filter(|(gap, speaker)| speaker.is_some() && *gap <= max_gap);
        if let Some((_, speaker)) = nearest.min_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1))) {
            words[i].speaker_id = speaker;
        }
    }
}

/// Titles and abbreviations whose full stop does not end a sentence.
const ABBREVIATIONS: &[&str] = &[
    "mr", "mrs", "ms", "dr", "prof", "st", "jr", "sr", "vs", "etc", "e.g", "i.e", "no", "hr", "fr", "frl", "nr", "z.b", "bzw", "ca",
    "usw", "evtl", "ggf", "inkl", "sog", "vgl", "d.h", "u.a", "o.k",
];

/// Does a word end a sentence? "." does not after a title, an abbreviation, a single letter
/// or a number.
pub fn is_sentence_end(text: &str) -> bool {
    let t = text.trim();
    if ["?", "!", "?\"", "!\"", "?\u{201c}", "!\u{201c}", "..."].iter().any(|end| t.ends_with(end)) {
        return true;
    }
    if !t.ends_with('.') || t.ends_with("..") {
        return false;
    }
    let stem = t.trim_end_matches('.').trim_start_matches(['"', '\'', '(', '\u{201e}', '\u{201c}']).to_lowercase();
    let number = !stem.is_empty() && stem.chars().all(|c| c.is_ascii_digit());
    !(ABBREVIATIONS.contains(&stem.as_str()) || stem.chars().count() == 1 || number)
}

/// The words by sentence.
pub(crate) fn sentences(words: &[Word]) -> Vec<Vec<Word>> {
    words.split_inclusive(|w| is_sentence_end(&w.text)).map(<[Word]>::to_vec).collect()
}

const MAX_PAUSE: f64 = 1.5;
const MAX_DURATION: f64 = 30.0;

/// Consecutive words of one speaker. A new segment also starts after a long pause and, in
/// long ones, at the next sentence end.
pub fn words_to_segments(words: impl IntoIterator<Item = Word>, lang: Option<&str>) -> Vec<Segment> {
    split_words(words, lang, MAX_PAUSE)
}

pub(crate) fn split_words(words: impl IntoIterator<Item = Word>, lang: Option<&str>, max_pause: f64) -> Vec<Segment> {
    let mut segments: Vec<Segment> = Vec::new();
    for word in words {
        match segments.last_mut().filter(|current| !splits(current, &word, max_pause)) {
            Some(current) => {
                current.t1 = word.t1;
                current.words.push(word);
            }
            None => segments.push(Segment {
                t0: word.t0,
                t1: word.t1,
                speaker_id: word.speaker_id.clone(),
                lang: lang.map(String::from),
                channel_id: "default".into(),
                id: String::new(),
                words: vec![word],
            }),
        }
    }
    segments
}

fn splits(current: &Segment, word: &Word, max_pause: f64) -> bool {
    if current.speaker_id != word.speaker_id || word.t0 - current.t1 > max_pause {
        return true;
    }
    let length = word.t1 - current.t0;
    length > 2.0 * MAX_DURATION || (length > MAX_DURATION && current.words.last().is_some_and(|w| is_sentence_end(&w.text)))
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    pub fn word(text: &str, t0: f64, t1: f64) -> Word {
        Word { text: text.into(), t0, t1, confidence: 1.0, speaker_id: None, overlap: false }
    }

    pub fn turn(t0: f64, t1: f64, speaker: &str) -> Turn {
        Turn { t0, t1, speaker: speaker.into() }
    }

    fn speakers(words: &[Word]) -> Vec<Option<&str>> {
        words.iter().map(|w| w.speaker_id.as_deref()).collect()
    }

    #[test]
    fn the_largest_overlap_wins() {
        let mut words = [word("a", 0.0, 1.0), word("b", 1.8, 2.8), word("c", 3.2, 3.4), word("d", 9.0, 9.5)];
        assign_speakers(&mut words, &[turn(0.0, 2.0, "S1"), turn(2.0, 3.0, "S2")]);
        assert_eq!(speakers(&words), [Some("S1"), Some("S2"), Some("S2"), None]);
        assert!(words[1].overlap && !words[0].overlap);
    }

    #[test]
    fn a_word_outside_every_turn_follows_its_neighbour() {
        let mut words = [word("a", 0.0, 1.0), word("b", 1.7, 1.8), word("c", 4.0, 4.5)];
        assign_speakers(&mut words, &[turn(0.0, 1.0, "S1"), turn(4.0, 5.0, "S2")]);
        assert_eq!(speakers(&words), [Some("S1"), Some("S1"), Some("S2")]);
    }

    #[test]
    fn sentence_ends() {
        for end in ["done.", "what?", "\u{201e}Nein!\u{201c}", "well..."] {
            assert!(is_sentence_end(end), "{end}");
        }
        for inside in ["Dr.", "z.B.", "J.", "3.", "word", "so.."] {
            assert!(!is_sentence_end(inside), "{inside}");
        }
    }

    #[test]
    fn segments_split_at_speakers_pauses_and_long_sentences() {
        let mut words = vec![word("a", 0.0, 1.0), word("b", 1.0, 2.0), word("c", 5.0, 6.0)];
        words[1].speaker_id = Some("S1".into());
        words[2].speaker_id = Some("S1".into());
        assert_eq!(words_to_segments(words, None).len(), 3);
        let long = (0..40).map(|i| word(if i == 34 { "end." } else { "x" }, i as f64, i as f64 + 1.0));
        let lengths: Vec<usize> = words_to_segments(long, Some("en")).iter().map(|s| s.words.len()).collect();
        assert_eq!(lengths, [35, 5]);
    }
}
