//! Corrections by hand: who said a line, two speakers who are one person, and the text. The
//! voices stored with the session follow, so that nobody's voiceprint gets another's speech.

use std::path::Path;

use anyhow::{ensure, Context, Result};

use crate::identity::Exemplars;
use crate::model::{Segment, Speaker, Transcript, Word};
use crate::store;

/// What a correction did, by the ids of segments and speakers.
#[derive(Debug, Default, PartialEq)]
pub struct Edit {
    /// Lines and their new speaker
    moved: Vec<(String, String)>,
    /// Who became whom
    joined: Option<(String, String)>,
    /// Lines that are gone or now cover other audio
    changed: Vec<String>,
}

/// Gives lines to a speaker of the transcript.
pub fn assign(t: &mut Transcript, segments: &[String], speaker: &str) -> Result<Edit> {
    ensure!(t.speakers.iter().any(|s| s.id == speaker), tr!("There is no speaker {speaker}", "Es gibt keinen Sprecher {speaker}"));
    let mut edit = Edit::default();
    for segment in t.segments.iter_mut().filter(|s| segments.contains(&s.id)) {
        segment.speaker_id = Some(speaker.into());
        segment.words.iter_mut().for_each(|w| w.speaker_id = Some(speaker.into()));
        edit.moved.push((segment.id.clone(), speaker.into()));
    }
    drop_unused_speakers(t);
    Ok(edit)
}

/// Gives lines to somebody new.
pub fn assign_new(t: &mut Transcript, segments: &[String], name: &str) -> Result<Edit> {
    let name = name.trim();
    ensure!(!name.is_empty(), tr!("The name is empty", "Der Name ist leer"));
    let id = free_speaker(t.speakers.iter().map(|s| s.id.as_str()));
    t.speakers.push(Speaker { id: id.clone(), label: name.into(), person_id: None, confirmed: true, suggestion: None, score: None });
    assign(t, segments, &id)
}

pub(crate) fn free_speaker<'a>(ids: impl Iterator<Item = &'a str>) -> String {
    format!("S{}", ids.filter_map(|id| id.strip_prefix('S')?.parse::<u32>().ok()).max().unwrap_or(0) + 1)
}

/// `drop` is the same person as `keep`.
pub fn join(t: &mut Transcript, keep: &str, drop: &str) -> Result<Edit> {
    ensure!(keep != drop, tr!("These are the same speaker", "Das ist derselbe Sprecher"));
    for id in [keep, drop] {
        ensure!(t.speakers.iter().any(|s| s.id == id), tr!("There is no speaker {id}", "Es gibt keinen Sprecher {id}"));
    }
    t.merge_speakers(keep, drop);
    Ok(Edit { joined: Some((drop.into(), keep.into())), ..Default::default() })
}

/// Speakers without any line go, unless the user named them.
fn drop_unused_speakers(t: &mut Transcript) {
    let segments = &t.segments;
    t.speakers.retain(|s| s.confirmed || segments.iter().any(|x| x.speaker_id.as_ref() == Some(&s.id)));
}

/// Replaces a line's text. Each line of `text` becomes one of its own; without any text the
/// line is deleted. Words that stay keep their times.
pub fn set_text(t: &mut Transcript, id: &str, text: &str) -> Result<Edit> {
    let index = t.segments.iter().position(|s| s.id == id).with_context(|| tr!("There is no line {id}", "Es gibt keine Zeile {id}"))?;
    let lines: Vec<Vec<&str>> = text.lines().map(|l| l.split_whitespace().collect()).filter(|l: &Vec<_>| !l.is_empty()).collect();
    let old = t.segments.remove(index);
    if lines.is_empty() {
        drop_unused_speakers(t);
        return Ok(Edit { changed: vec![id.into()], ..Default::default() });
    }
    let mut words = retime(&old, &lines.concat()).into_iter();
    for (n, line) in lines.iter().enumerate() {
        let words: Vec<Word> = words.by_ref().take(line.len()).collect();
        let (t0, t1) = (words[0].t0, words[words.len() - 1].t1);
        let id = if n == 0 { id.to_string() } else { free_segment(t, &format!("{id}.{n}")) };
        t.segments.insert(index + n, Segment { t0, t1, words, id, ..old.clone() });
    }
    // What was learnt from a line that is now several may be of two people
    Ok(Edit { changed: if lines.len() > 1 { vec![id.into()] } else { Vec::new() }, ..Default::default() })
}

fn free_segment(t: &Transcript, id: &str) -> String {
    let taken = |id: &str| t.segments.iter().any(|s| s.id == id);
    if !taken(id) {
        return id.into();
    }
    (2..).map(|n| format!("{id}-{n}")).find(|id| !taken(id)).expect("there are always more numbers")
}

/// Words with the times of the old ones: the same words keep theirs, others share the time
/// of those they replace, or the pause they are put into.
fn retime(old: &Segment, new: &[&str]) -> Vec<Word> {
    let words = &old.words;
    let same = common(&words.iter().map(|w| w.text.trim().to_lowercase()).collect::<Vec<_>>(), &new.iter().map(|w| w.to_lowercase()).collect::<Vec<_>>());
    let mut out: Vec<Word> = Vec::with_capacity(new.len());
    let (mut i, mut j) = (0, 0);
    for (next_i, next_j) in same.into_iter().chain([(words.len(), new.len())]) {
        if j < next_j {
            let (from, to) = if i < next_i {
                (words[i].t0, words[next_i - 1].t1)
            } else {
                (if i > 0 { words[i - 1].t1 } else { old.t0 }, words.get(i).map_or(old.t1, |w| w.t0))
            };
            let from = from.max(out.last().map_or(f64::MIN, |w| w.t1));
            let to = to.max(from);
            let letters = new[j..next_j].iter().map(|w| w.chars().count()).sum::<usize>() as f64;
            let mut t0 = from;
            for word in &new[j..next_j] {
                let end = t0 + (to - from) * word.chars().count() as f64 / letters;
                out.push(Word { text: format!(" {word}"), t0, t1: end.max(t0 + 0.01), confidence: 1.0, speaker_id: old.speaker_id.clone(), overlap: false });
                t0 = end;
            }
        }
        if next_i < words.len() {
            out.push(Word { text: format!(" {}", new[next_j]), ..words[next_i].clone() });
        }
        (i, j) = (next_i + 1, next_j + 1);
    }
    out
}

/// The places of a longest common subsequence.
fn common(a: &[String], b: &[String]) -> Vec<(usize, usize)> {
    let mut length = vec![vec![0u32; b.len() + 1]; a.len() + 1];
    for i in (0..a.len()).rev() {
        for j in (0..b.len()).rev() {
            length[i][j] = if a[i] == b[j] { length[i + 1][j + 1] + 1 } else { length[i + 1][j].max(length[i][j + 1]) };
        }
    }
    let (mut i, mut j, mut out) = (0, 0, Vec::new());
    while i < a.len() && j < b.len() {
        if a[i] == b[j] {
            out.push((i, j));
            (i, j) = (i + 1, j + 1);
        } else if length[i + 1][j] >= length[i][j + 1] {
            i += 1;
        } else {
            j += 1;
        }
    }
    out
}

/// Keeps the voices in step with a correction. Those that can no longer be attributed go:
/// of changed lines, and short lines joined, if one of them went to somebody else.
fn follow(exemplars: &mut Exemplars, edit: &Edit, affected: &[String]) {
    exemplars.items.retain_mut(|e| {
        if let Some((_, keep)) = edit.joined.as_ref().filter(|j| j.0 == e.speaker) {
            e.speaker = keep.clone();
        }
        if e.segment.is_empty() {
            return !affected.contains(&e.speaker);
        }
        if let Some((_, speaker)) = edit.moved.iter().find(|m| m.0 == e.segment) {
            e.speaker = speaker.clone();
        }
        !edit.changed.contains(&e.segment)
    });
}

/// Corrects a session's transcript and stores it.
pub fn session(dir: &Path, change: impl FnOnce(&mut Transcript) -> Result<Edit>) -> Result<()> {
    let path = store::transcript_path(dir);
    let mut transcript = store::load_numbered(&path)?;
    let before: Vec<(String, Option<String>)> = transcript.segments.iter().map(|s| (s.id.clone(), s.speaker_id.clone())).collect();
    let edit = change(&mut transcript)?;
    if let Some(mut exemplars) = Exemplars::load(dir)? {
        let old = exemplars.clone();
        let touched = |id: &String| edit.changed.contains(id) || edit.moved.iter().any(|m| m.0 == *id);
        let stays = |id: &String, speaker: &Option<String>| edit.moved.iter().any(|m| m.0 == *id && Some(&m.1) == speaker.as_ref());
        let affected: Vec<String> = before.iter().filter(|(id, speaker)| touched(id) && !stays(id, speaker)).filter_map(|b| b.1.clone()).collect();
        follow(&mut exemplars, &edit, &affected);
        if exemplars != old {
            exemplars.save(dir, Exemplars::encrypted(dir))?;
        }
    }
    transcript.save(&path)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::align::tests::word;
    use crate::identity::{Exemplar, Kind};

    fn segment(id: &str, speaker: &str, text: &str, t0: f64) -> Segment {
        let mut words: Vec<Word> = text.split(' ').enumerate().map(|(i, w)| word(&format!(" {w}"), t0 + i as f64, t0 + i as f64 + 0.8)).collect();
        words.iter_mut().for_each(|w| w.speaker_id = Some(speaker.into()));
        Segment { t0, t1: words[words.len() - 1].t1, words, speaker_id: Some(speaker.into()), lang: None, channel_id: "default".into(), id: id.into() }
    }

    fn transcript() -> Transcript {
        let speaker = |n: u32| Speaker { id: format!("S{n}"), label: format!("Speaker {n}"), person_id: None, confirmed: false, suggestion: None, score: None };
        Transcript::new(vec![segment("a", "S1", "one two three four", 0.0), segment("b", "S2", "five six", 10.0)], vec![speaker(1), speaker(2)], Default::default())
    }

    fn times(t: &Transcript) -> Vec<(&str, f64, f64)> {
        t.segments[0].words.iter().map(|w| (w.text.as_str(), w.t0, w.t1)).collect()
    }

    #[test]
    fn unchanged_words_keep_their_times() {
        let mut t = transcript();
        assert_eq!(set_text(&mut t, "a", "One 2 three, and four").unwrap(), Edit::default());
        // "2 three, and" share the time of "two three"
        let found = times(&t);
        assert_eq!((found[0], found[4]), ((" One", 0.0, 0.8), (" four", 3.0, 3.8)));
        assert!(found[1].1 == 1.0 && (found[3].2 - 2.8).abs() < 1e-9 && found.windows(2).all(|w| w[0].2 <= w[1].1 + 1e-9));
    }

    #[test]
    fn words_are_added_and_removed() {
        let mut t = transcript();
        set_text(&mut t, "a", "so one four then").unwrap();
        let found = times(&t);
        assert_eq!((found[1], found[2]), ((" one", 0.0, 0.8), (" four", 3.0, 3.8)));
        assert!(found[0].1 == 0.0 && found[3].1 >= 3.8 && found[3].2 > found[3].1);
        let mut empty = transcript();
        empty.segments[0].words.clear();
        set_text(&mut empty, "a", "new text").unwrap();
        assert_eq!(empty.segments[0].text(), "new text");
    }

    #[test]
    fn a_line_is_split_or_deleted() {
        let mut t = transcript();
        assert_eq!(set_text(&mut t, "a", "one two\n\n three four\n").unwrap().changed, ["a"]);
        assert_eq!(t.segments.iter().map(|s| (s.id.as_str(), s.text(), s.t0)).collect::<Vec<_>>(), [("a", "one two".into(), 0.0), ("a.1", "three four".into(), 2.0), ("b", "five six".into(), 10.0)]);
        set_text(&mut t, "b", "  ").unwrap();
        assert_eq!((t.segments.len(), t.speakers.len()), (2, 1));
        assert!(set_text(&mut t, "b", "x").is_err());
    }

    #[test]
    fn lines_get_other_speakers() {
        let mut t = transcript();
        assign(&mut t, &["b".into()], "S1").unwrap();
        assert!(t.speakers.len() == 1 && t.segments[1].words.iter().all(|w| w.speaker_id.as_deref() == Some("S1")));
        assign_new(&mut t, &["a".into()], " Anna ").unwrap();
        assert_eq!((t.speakers[1].id.as_str(), t.speakers[1].label.as_str(), t.speakers[1].confirmed), ("S2", "Anna", true));
        assert!(assign(&mut t, &["a".into()], "S9").is_err() && join(&mut t, "S1", "S1").is_err());
        join(&mut t, "S2", "S1").unwrap();
        assert!((t.seconds_of("S2") - 5.6).abs() < 1e-9);
    }

    #[test]
    fn voices_follow_the_corrections() {
        let dir = tempfile::tempdir().unwrap();
        transcript().save(&dir.path().join(store::TRANSCRIPT)).unwrap();
        let voice = |speaker: &str, segment: &str| Exemplar { speaker: speaker.into(), vector: vec![1.0], seconds: 4.0, segment: segment.into(), kind: Kind::Unknown };
        let stored = Exemplars { model: "m".into(), items: vec![voice("S1", "a"), voice("S1", ""), voice("S2", "b"), voice("S2", "")] };
        let left = |change: &dyn Fn(&mut Transcript) -> Result<Edit>| -> Vec<(String, String)> {
            transcript().save(&dir.path().join(store::TRANSCRIPT)).unwrap();
            stored.save(dir.path(), false).unwrap();
            session(dir.path(), change).unwrap();
            Exemplars::load(dir.path()).unwrap().unwrap().items.into_iter().map(|e| (e.speaker, e.segment)).collect()
        };
        let pairs = |p: &[(&str, &str)]| p.iter().map(|(a, b)| (a.to_string(), b.to_string())).collect::<Vec<_>>();
        assert_eq!(left(&|t| assign(t, &["b".into()], "S1")), pairs(&[("S1", "a"), ("S1", ""), ("S1", "b")]));
        assert_eq!(left(&|t| join(t, "S2", "S1")), pairs(&[("S2", "a"), ("S2", ""), ("S2", "b"), ("S2", "")]));
        assert_eq!(left(&|t| set_text(t, "a", "one\ntwo")), pairs(&[("S2", "b"), ("S2", "")]));
        assert_eq!(left(&|t| set_text(t, "a", "one zwei three four")), pairs(&[("S1", "a"), ("S1", ""), ("S2", "b"), ("S2", "")]));
    }
}
