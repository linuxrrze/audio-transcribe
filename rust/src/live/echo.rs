//! Without a headset the microphone also hears the loudspeakers: what the others say would
//! be in the transcript twice. A sentence from the microphone is such an echo if the computer
//! played about the same words at that time. Each sentence is looked at on its own, since
//! people answer at once, and the answer must not go with the echo.

use crate::align::sentences;
use crate::model::{Segment, Word};

pub const MICROPHONE: &str = "mic";
const MIN_SIMILARITY: f64 = 0.6;

fn plain(words: &[&Word]) -> Vec<String> {
    let text = words.iter().map(|w| w.text.to_lowercase()).collect::<Vec<_>>().join(" ");
    text.split(|c: char| !c.is_alphanumeric() && c != '_').filter(|w| !w.is_empty()).map(String::from).collect()
}

/// How many words both have in the same order, around the longest common part (the measure
/// of Python's `difflib`).
fn common(a: &[String], b: &[String]) -> usize {
    let (mut best, mut at) = (0, (0, 0));
    for i in 0..a.len() {
        for j in 0..b.len() {
            let n = a[i..].iter().zip(&b[j..]).take_while(|(x, y)| x == y).count();
            if n > best {
                (best, at) = (n, (i, j));
            }
        }
    }
    if best == 0 {
        return 0;
    }
    common(&a[..at.0], &b[..at.1]) + best + common(&a[at.0 + best..], &b[at.1 + best..])
}

pub fn is_echo(words: &[Word], all: &[Segment]) -> bool {
    let (Some(first), Some(last)) = (words.first(), words.last()) else { return false };
    let own = plain(&words.iter().collect::<Vec<_>>());
    // A "yes" somewhere in what is played means little: it has to be there alone, and then
    let short = own.len() <= 2;
    let margin = if short { 0.3 } else { 0.6 };
    let (from, to) = (first.t0 - margin, last.t1 + margin);
    let played = all.iter().filter(|s| s.channel_id != MICROPHONE && s.t1 > from && s.t0 < to).flat_map(|s| &s.words);
    let played = plain(&played.filter(|w| (from..to).contains(&((w.t0 + w.t1) / 2.0))).collect::<Vec<_>>());
    if own.is_empty() || played.is_empty() {
        return false;
    }
    let most = if short { (own.len() + played.len()) as f64 / 2.0 } else { own.len() as f64 };
    common(&own, &played) as f64 / most >= MIN_SIMILARITY
}

/// Removes the echoes; returns how many lines had some.
pub fn suppress(segments: &mut Vec<Segment>) -> usize {
    let mut count = 0;
    let own = |s: &Segment| s.channel_id == MICROPHONE;
    let others: Vec<Segment> = segments.iter().filter(|s| !own(s)).cloned().collect();
    for segment in segments.iter_mut().filter(|s| own(s)) {
        let before = segment.words.len();
        let kept: Vec<Word> = sentences(&segment.words).into_iter().filter(|words| !is_echo(words, &others)).flatten().collect();
        if kept.len() < before {
            count += 1;
            if let (Some(first), Some(last)) = (kept.first(), kept.last()) {
                (segment.t0, segment.t1) = (first.t0, last.t1);
            }
            segment.words = kept;
        }
    }
    segments.retain(|s| !own(s) || !s.words.is_empty());
    count
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::align::tests::word;

    /// The words are spread over the time.
    fn line(channel: &str, text: &str, t0: f64, t1: f64) -> Segment {
        let all: Vec<&str> = text.split(' ').collect();
        let each = (t1 - t0) / all.len() as f64;
        let words = all.iter().enumerate().map(|(i, w)| word(&format!(" {w}"), t0 + each * i as f64, t0 + each * (i + 1) as f64));
        Segment { t0, t1, words: words.collect(), speaker_id: None, lang: None, channel_id: channel.into(), id: format!("{channel}-{t0}") }
    }

    #[test]
    fn the_microphone_repeats_what_the_computer_plays() {
        let mut all = vec![
            line("system", "That works for me. Shall we start with the budget?", 1.0, 4.0),
            line("mic", "shall we start with a budget? Yes, I have all the numbers here.", 2.4, 6.0),
            line("system", "Yes.", 6.2, 6.5),
            line("mic", "Yes.", 6.3, 6.6),
            line("system", "Perfect, yes, then we are done for today.", 8.0, 11.0),
            line("mic", "Yes.", 9.6, 9.9), // while the others go on
            line("mic", "Shall we start with the budget?", 20.0, 22.0), // said again
        ];
        assert_eq!(suppress(&mut all), 2);
        let left: Vec<_> = all.iter().filter(|s| s.channel_id == "mic").map(Segment::text).collect();
        assert_eq!(left, ["Yes, I have all the numbers here.", "Yes.", "Shall we start with the budget?"]);
        assert!(all[1].t0 > 3.9);
    }

    #[test]
    fn common_words_are_counted_as_python_does() {
        let split = |t: &str| t.split(' ').map(String::from).collect::<Vec<_>>();
        // difflib: 2 * 3 / 8 and 2 * 2 / 7
        assert_eq!(common(&split("a b c d"), &split("a x c d")), 3);
        assert_eq!(common(&split("a b c"), &split("c a b x")), 2);
    }
}
