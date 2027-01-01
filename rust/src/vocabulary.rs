//! Custom vocabulary: hint words for Whisper's prompt, and corrections (`wrong -> right`)
//! of what it still gets wrong. Corrections apply to whole words and may span several.

use std::collections::BTreeMap;
use std::sync::LazyLock;

use regex::Regex;

use crate::model::Word;

/// Hint words compete with the previous text for Whisper's 223 tokens of prompt.
pub const MAX_HINT_CHARS: usize = 600;

static TOKEN: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\w[\w'-]*").unwrap());
static TRAIL: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[^\w']*$").unwrap());

fn normal(text: &str) -> String {
    TOKEN.find_iter(text).map(|m| m.as_str().to_lowercase()).collect::<Vec<_>>().join(" ")
}

#[derive(Clone, Debug, Default)]
pub struct Vocabulary {
    pub terms: Vec<String>,
    pub corrections: BTreeMap<String, String>,
}

impl Vocabulary {
    /// One entry per line, or terms separated by commas; `wrong -> right` is a correction
    /// and `#` starts a comment.
    pub fn parse(text: &str) -> Self {
        let mut out = Self::default();
        for line in text.lines().map(|l| l.split('#').next().unwrap_or_default()) {
            if let Some((wrong, right)) = line.split_once("->").map(|(a, b)| (a.trim(), b.trim())) {
                if !wrong.is_empty() && !right.is_empty() {
                    out.corrections.insert(wrong.into(), right.into());
                }
            } else {
                out.terms.extend(line.split(',').map(str::trim).filter(|t| !t.is_empty()).map(String::from));
            }
        }
        out
    }

    pub fn to_text(&self) -> String {
        let corrections = self.corrections.iter().map(|(wrong, right)| format!("{wrong} -> {right}"));
        self.terms.iter().cloned().chain(corrections).collect::<Vec<_>>().join("\n")
    }

    /// The terms and the targets of the corrections, as far as they fit.
    pub fn hints(&self) -> Option<String> {
        let (words, fitting) = self.hint_words();
        (fitting > 0).then(|| words[..fitting].join(", "))
    }

    /// The words Whisper should know, and how many of them fit.
    pub fn hint_words(&self) -> (Vec<&str>, usize) {
        let mut words: Vec<&str> = Vec::new();
        for term in self.terms.iter().chain(self.corrections.values()) {
            if !words.contains(&term.as_str()) {
                words.push(term);
            }
        }
        let size = words.iter().scan(0, |size, word| {
            *size += word.chars().count() + 2;
            Some(*size)
        });
        let fitting = size.take_while(|size| *size <= MAX_HINT_CHARS).count();
        (words, fitting)
    }

    /// Adds what the other one has; its corrections replace those of the same words.
    pub fn add(&mut self, other: Self) {
        for term in other.terms {
            if !self.terms.contains(&term) {
                self.terms.push(term);
            }
        }
        self.corrections.extend(other.corrections);
    }

    /// Applies the corrections; matching words become one word with their time span.
    pub fn correct(&self, words: Vec<Word>) -> Vec<Word> {
        let mut rules: Vec<(Vec<String>, &str)> = self
            .corrections
            .iter()
            .map(|(wrong, right)| (normal(wrong).split_whitespace().map(String::from).collect(), right.as_str()))
            .filter(|(pattern, _): &(Vec<String>, _)| !pattern.is_empty())
            .collect();
        if rules.is_empty() {
            return words;
        }
        rules.sort_by_key(|(pattern, _)| std::cmp::Reverse(pattern.len()));
        let tokens: Vec<String> = words.iter().map(|w| normal(&w.text)).collect();
        let (mut out, mut i) = (Vec::with_capacity(words.len()), 0);
        while i < words.len() {
            let Some((pattern, right)) = rules.iter().find(|(pattern, _)| tokens[i..].starts_with(pattern)) else {
                out.push(words[i].clone());
                i += 1;
                continue;
            };
            let matched = &words[i..i + pattern.len()];
            let (first, last) = (&matched[0], &matched[matched.len() - 1]);
            let lead = &first.text[..first.text.len() - first.text.trim_start().len()];
            let trail = TRAIL.find(last.text.trim_end()).map_or("", |m| m.as_str());
            out.push(Word {
                text: format!("{lead}{right}{trail}"),
                t1: last.t1,
                confidence: matched.iter().map(|w| w.confidence).fold(f64::INFINITY, f64::min),
                ..first.clone()
            });
            i += pattern.len();
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::align::tests::word;

    #[test]
    fn vocabularies_are_joined_and_hints_counted() {
        let mut v = Vocabulary::parse("Justus\nFan Fress -> Fentriss");
        v.add(Vocabulary::parse("Peter, Justus\nFan Fress -> Fendriss\nBop -> Bob"));
        assert_eq!(v.to_text(), "Justus\nPeter\nBop -> Bob\nFan Fress -> Fendriss");
        assert_eq!(v.hint_words(), (vec!["Justus", "Peter", "Bob", "Fendriss"], 4));
        let long = Vocabulary::parse(&(0..200).map(|i| format!("word{i:03}\n")).collect::<String>());
        assert_eq!((long.hint_words().0.len(), long.hint_words().1), (200, MAX_HINT_CHARS / 9));
        assert_eq!(long.hints().unwrap().split(", ").count(), MAX_HINT_CHARS / 9);
    }

    #[test]
    fn the_text_form_is_read_and_written() {
        let v = Vocabulary::parse("# cast\nJustus, Peter\nDSGVO # law\n\nFan Fress -> Fentriss\n-> x");
        assert_eq!(v.to_text(), "Justus\nPeter\nDSGVO\nFan Fress -> Fentriss");
    }

    #[test]
    fn corrections_span_words_and_keep_punctuation() {
        let v = Vocabulary { terms: vec!["FAU".into()], corrections: [("Mr Fan Fress".to_string(), "Mr. Fentriss".to_string()), ("fau".into(), "FAU".into())].into() };
        let words = vec![word(" Mr.", 0.0, 0.2), word(" fan", 0.2, 0.4), word(" Fress,", 0.4, 0.9), word(" Fau", 1.0, 1.2), word(" ok", 1.2, 1.3)];
        let out = v.correct(words);
        assert_eq!(out.iter().map(|w| w.text.as_str()).collect::<Vec<_>>(), [" Mr. Fentriss,", " FAU", " ok"]);
        assert_eq!((out[0].t0, out[0].t1), (0.0, 0.9));
        assert_eq!(v.hints().unwrap(), "FAU, Mr. Fentriss");
    }
}
