//! Turns one channel's audio into text while it arrives (`../src/transcribe/live/streamer.py`).
//!
//! The buffer starts at the current utterance. About every second it is transcribed again;
//! words that two transcriptions in a row agree on are settled. An utterance ends with a short
//! silence. All decisions depend on the time in the audio, not on the clock: a slow computer
//! transcribes more at once, and nothing is lost.

use anyhow::Result;

use crate::align::split_words;
use crate::asr::{previous_text, Whisper};
use crate::config::Live;
use crate::model::{Segment, Word};
use crate::{slice, SAMPLE_RATE};

const CHECK_S: f64 = 0.3; // how often to look whether the utterance has ended
const MIN_LANGUAGE_S: f64 = 1.5; // speech needed to tell the language before the utterance ends
const IDLE_KEEP_S: f64 = 0.5; // audio kept while nobody speaks
const MAX_PAUSE_S: f64 = 1.0; // a longer one starts another segment
const HISTORY_WORDS: usize = 60;

/// What the streamer needs of a speech recogniser.
pub trait Recognizer {
    fn regions(&mut self, audio: &[f32]) -> Result<Vec<(f64, f64)>>;
    fn language(&mut self, audio: &[f32], languages: &[String]) -> Result<String>;
    /// The words, with times from the start of `audio`; `before` is the text before it.
    fn words(&mut self, audio: &[f32], language: &str, before: Option<&str>) -> Result<Vec<Word>>;
}

pub struct LiveWhisper {
    pub whisper: Whisper,
    pub beam_size: i32,
}

impl Recognizer for LiveWhisper {
    fn regions(&mut self, audio: &[f32]) -> Result<Vec<(f64, f64)>> {
        self.whisper.live_regions(audio)
    }

    fn language(&mut self, audio: &[f32], languages: &[String]) -> Result<String> {
        self.whisper.live_language(audio, languages)
    }

    fn words(&mut self, audio: &[f32], language: &str, before: Option<&str>) -> Result<Vec<Word>> {
        self.whisper.transcribe_live(audio, language, before, self.beam_size)
    }
}

/// LocalAgreement-2 (Macháček et al. 2023): a word is settled once two transcriptions in a
/// row have it, and never changes then.
#[derive(Default)]
struct Agreement {
    settled: Vec<Word>,
    last: Option<Vec<Word>>,
}

const TIME_TOLERANCE: f64 = 0.3;

fn plain(word: &Word) -> String {
    word.text.to_lowercase().chars().filter(|c| c.is_alphanumeric() || *c == '_').collect()
}

impl Agreement {
    /// Returns the newly settled words and those that may still change.
    fn insert(&mut self, words: Vec<Word>) -> (Vec<Word>, &[Word]) {
        let mut fresh = self.without_settled(words);
        let agreed = match &self.last {
            Some(last) => last.iter().zip(&fresh).take_while(|(a, b)| plain(a) == plain(b)).count(),
            None => 0,
        };
        let rest = fresh.split_off(agreed);
        self.settled.extend_from_slice(&fresh);
        (fresh, self.last.insert(rest))
    }

    /// The transcription may start with words that are settled already.
    fn without_settled(&self, mut words: Vec<Word>) -> Vec<Word> {
        let horizon = self.settled.last().map_or(0.0, |w| w.t1) - TIME_TOLERANCE;
        words.retain(|w| w.t1 > horizon);
        let tail: Vec<String> = self.settled[self.settled.len().saturating_sub(5)..].iter().map(plain).collect();
        let head: Vec<String> = words.iter().take(tail.len()).map(plain).collect();
        let same = (1..=head.len()).rev().find(|n| tail[tail.len() - n..] == head[..*n]);
        words.split_off(same.unwrap_or(0))
    }
}

pub enum Output {
    /// What is settled of the current utterance, and what may still change
    Partial(String, String),
    /// A finished segment and its audio
    Segment(Segment, Vec<f32>),
}

pub struct Streamer {
    channel: String,
    languages: Vec<String>,
    config: Live,
    buffer: Vec<f32>,
    /// When the buffer starts
    start: f64,
    since_decode: usize,
    since_check: usize,
    agreement: Agreement,
    words: Vec<Word>,
    language: Option<String>,
    last_language: String,
    /// What was said before, by language
    history: Vec<(String, Vec<Word>)>,
    segments: usize,
    out: Vec<Output>,
}

fn text(words: &[Word]) -> String {
    words.iter().map(|w| w.text.as_str()).collect::<String>().trim().to_string()
}

fn samples(seconds: f64) -> usize {
    (seconds.max(0.0) * SAMPLE_RATE as f64) as usize
}

impl Streamer {
    pub fn new(channel: &str, languages: &[String], config: &Live) -> Self {
        Self {
            channel: channel.into(),
            languages: languages.to_vec(),
            config: config.clone(),
            buffer: Vec::new(),
            start: 0.0,
            since_decode: 0,
            since_check: 0,
            agreement: Agreement::default(),
            words: Vec::new(),
            language: None,
            last_language: languages.first().cloned().unwrap_or_default(),
            history: Vec::new(),
            segments: 0,
            out: Vec::new(),
        }
    }

    fn seconds(&self) -> f64 {
        self.buffer.len() as f64 / SAMPLE_RATE as f64
    }

    pub fn feed(&mut self, audio: &[f32]) {
        self.buffer.extend_from_slice(audio);
        self.since_decode += audio.len();
        self.since_check += audio.len();
    }

    /// Transcribes if there is enough new audio, or if the utterance has ended.
    pub fn update(&mut self, asr: &mut dyn Recognizer) -> Result<Vec<Output>> {
        if self.since_decode >= samples(self.config.step) {
            self.decode(asr, false)?;
        } else if self.since_check >= samples(CHECK_S) {
            self.since_check = 0;
            let regions = asr.regions(&self.buffer)?;
            if !regions.is_empty() && self.end_of_utterance(&regions, false).is_some() {
                self.decode(asr, false)?;
            }
        }
        Ok(std::mem::take(&mut self.out))
    }

    /// The end of the recording: what is left is an utterance, too.
    pub fn finish(&mut self, asr: &mut dyn Recognizer) -> Result<Vec<Output>> {
        if !self.buffer.is_empty() {
            self.decode(asr, true)?;
        }
        Ok(std::mem::take(&mut self.out))
    }

    fn decode(&mut self, asr: &mut dyn Recognizer, last: bool) -> Result<()> {
        (self.since_decode, self.since_check) = (0, 0);
        // There can be several utterances if the computer is slow
        loop {
            let regions = asr.regions(&self.buffer)?;
            let now = self.start + self.seconds();
            if regions.is_empty() {
                if !self.words.is_empty() {
                    self.finalize(true, now);
                }
                self.trim(now - IDLE_KEEP_S);
                return Ok(());
            }
            let cut = self.end_of_utterance(&regions, last);
            let Some(language) = self.utterance_language(asr, &regions, cut)? else { return Ok(()) };
            let audio = cut.map_or(&self.buffer[..], |cut| slice(&self.buffer, 0.0, cut));
            let before = self.history.iter().find(|h| h.0 == language).and_then(|h| previous_text(&h.1));
            let mut words = asr.words(audio, &language, before.as_deref())?;
            for word in &mut words {
                word.t0 += self.start;
                word.t1 += self.start;
            }
            let (settled, pending) = self.agreement.insert(words);
            let pending = text(pending);
            self.words.extend(settled);
            if let Some(cut) = cut {
                self.finalize(true, self.start + cut);
                continue;
            }
            match self.words.last() {
                Some(word) if self.seconds() > self.config.max_buffer => {
                    let end = word.t1;
                    self.finalize(false, end);
                }
                _ => self.out.push(Output::Partial(text(&self.words), pending)),
            }
            return Ok(());
        }
    }

    /// Where the first utterance in the buffer ends, if it does. A pause within the buffer
    /// counts, too: often the next person has started to speak by now.
    fn end_of_utterance(&self, regions: &[(f64, f64)], last: bool) -> Option<f64> {
        let pause = self.config.end_silence;
        if let Some(gap) = regions.windows(2).find(|r| r[1].0 - r[0].1 >= pause) {
            return Some((gap[0].1 + gap[1].0) / 2.0);
        }
        let end = regions.last()?.1;
        if last {
            return Some(self.seconds());
        }
        (self.seconds() - end >= pause).then_some(end + pause / 2.0)
    }

    /// None while there is too little speech to tell: in the wrong language, Whisper
    /// translates instead of writing down what is said.
    fn utterance_language(&mut self, asr: &mut dyn Recognizer, regions: &[(f64, f64)], cut: Option<f64>) -> Result<Option<String>> {
        if let [only] = self.languages.as_slice() {
            return Ok(Some(only.clone()));
        }
        if self.language.is_none() {
            let own = regions.iter().filter(|r| cut.is_none_or(|cut| r.1 <= cut));
            let mut speech: Vec<f32> = own.flat_map(|r| slice(&self.buffer, r.0, r.1)).copied().collect();
            if speech.is_empty() {
                speech = regions.iter().flat_map(|r| slice(&self.buffer, r.0, r.1)).copied().collect();
            }
            if cut.is_none() && speech.len() < samples(MIN_LANGUAGE_S) {
                return Ok(None);
            }
            self.last_language = asr.language(&speech, &self.languages)?;
            self.language = Some(self.last_language.clone());
        }
        Ok(self.language.clone())
    }

    /// Passes on the words before `cut`; with `all`, also those that are not settled.
    fn finalize(&mut self, all: bool, cut: f64) {
        let mut words = std::mem::take(&mut self.words);
        let mut cut = cut;
        if all {
            words.extend(std::mem::take(&mut self.agreement).last.unwrap_or_default());
        }
        words.retain(|w| w.t0 < cut); // later ones belong to the next utterance
        // The next one may be by someone else, in another language
        let language = self.language.take().unwrap_or_else(|| self.last_language.clone());
        if let Some(end) = words.last().map(|w| w.t1) {
            for mut segment in split_words(words.iter().cloned(), Some(&language), MAX_PAUSE_S) {
                self.segments += 1;
                segment.id = format!("{}-{}", self.channel, self.segments);
                segment.channel_id = self.channel.clone();
                let audio = slice(&self.buffer, segment.t0 - self.start, segment.t1 - self.start).to_vec();
                self.out.push(Output::Segment(segment, audio));
            }
            match self.history.iter_mut().find(|h| h.0 == language) {
                Some(h) => {
                    h.1.extend(words);
                    h.1.drain(..h.1.len().saturating_sub(HISTORY_WORDS));
                }
                None => self.history.push((language, words)),
            }
            cut = cut.max(end);
        }
        self.out.push(Output::Partial(String::new(), String::new()));
        self.trim(cut);
    }

    fn trim(&mut self, until: f64) {
        let drop = samples(until - self.start).min(self.buffer.len());
        self.buffer.drain(..drop);
        self.start += drop as f64 / SAMPLE_RATE as f64;
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::align::tests::word;

    fn words(text: &str) -> Vec<Word> {
        text.split(' ').enumerate().map(|(i, t)| word(&format!(" {t}"), i as f64, i as f64 + 0.9)).collect()
    }

    #[test]
    fn words_are_settled_once_two_transcriptions_agree() {
        let mut a = Agreement::default();
        assert_eq!(a.insert(words("Good morning to")).0.len(), 0);
        let (settled, pending) = a.insert(words("good morning, two people"));
        assert_eq!((text(&settled), text(pending)), ("good morning,".into(), "two people".into()));
        // the settled words come again and are left out
        let (settled, pending) = a.insert(words("Good morning two people here"));
        assert_eq!((text(&settled), text(pending)), ("two people".into(), "here".into()));
    }

    /// Hears a tone as speech: one word each half second, named by when it starts.
    pub struct Tones {
        pub decodes: usize,
        /// When the audio starts, which a real recogniser does not know
        pub languages: Vec<String>,
    }

    impl Recognizer for Tones {
        fn regions(&mut self, audio: &[f32]) -> Result<Vec<(f64, f64)>> {
            let mut out: Vec<(f64, f64)> = Vec::new();
            for (i, _) in audio.chunks(160).enumerate().filter(|(_, c)| c.iter().any(|s| s.abs() > 0.1)) {
                let t = i as f64 / 100.0;
                match out.last_mut().filter(|r| t - r.1 < 0.3) {
                    Some(region) => region.1 = t + 0.01,
                    None => out.push((t, t + 0.01)),
                }
            }
            Ok(out)
        }

        fn language(&mut self, audio: &[f32], languages: &[String]) -> Result<String> {
            let high = audio.iter().any(|s| *s > 0.7);
            self.languages.push(languages[usize::from(high)].clone());
            Ok(languages[usize::from(high)].clone())
        }

        fn words(&mut self, audio: &[f32], language: &str, _: Option<&str>) -> Result<Vec<Word>> {
            self.decodes += 1;
            let mut out = Vec::new();
            for (t0, t1) in self.regions(audio)? {
                let count = ((t1 - t0) / 0.5).round() as usize;
                out.extend((0..count).map(|i| word(&format!(" {language}{i}"), t0 + i as f64 * 0.5, t0 + i as f64 * 0.5 + 0.45)));
            }
            Ok(out)
        }
    }

    /// Silence and tones (level, seconds).
    pub fn sound(parts: &[(f32, f64)]) -> Vec<f32> {
        let tone = |(level, seconds): &(f32, f64)| {
            let level = *level;
            (0..samples(*seconds)).map(move |i| level * (i as f32 * 0.3).sin())
        };
        parts.iter().flat_map(tone).collect()
    }

    fn stream(audio: &[f32], config: &Live, languages: &[&str], block: f64) -> (Vec<Segment>, Tones) {
        let languages: Vec<String> = languages.iter().map(|l| l.to_string()).collect();
        let mut asr = Tones { decodes: 0, languages: Vec::new() };
        let mut s = Streamer::new("mic", &languages, config);
        let mut out = Vec::new();
        for part in audio.chunks(samples(block)) {
            s.feed(part);
            out.extend(s.update(&mut asr).unwrap());
        }
        out.extend(s.finish(&mut asr).unwrap());
        let segments = out.into_iter().filter_map(|o| match o {
            Output::Segment(segment, audio) => {
                assert!((audio.len() as f64 / SAMPLE_RATE as f64 - (segment.t1 - segment.t0)).abs() < 0.01);
                Some(segment)
            }
            Output::Partial(..) => None,
        });
        (segments.collect(), asr)
    }

    #[test]
    fn utterances_end_with_a_pause_and_have_their_own_language() {
        let audio = sound(&[(0.0, 1.0), (0.5, 3.0), (0.0, 1.0), (0.9, 2.0), (0.0, 2.0)]);
        // also if all comes late and at once
        for block in [0.1, 20.0] {
            let (segments, asr) = stream(&audio, &Live::default(), &["de", "en"], block);
            let found: Vec<_> = segments.iter().map(|s| (s.id.as_str(), s.lang.as_deref().unwrap(), s.words.len())).collect();
            assert_eq!(found, [("mic-1", "de", 6), ("mic-2", "en", 4)], "{block}");
            assert!((segments[1].t0 - 5.0).abs() < 0.05);
            assert_eq!(asr.languages, ["de", "en"]);
        }
    }

    #[test]
    fn long_speech_is_passed_on_before_it_ends() {
        let (segments, asr) = stream(&sound(&[(0.5, 30.0)]), &Live::default(), &["de"], 0.1);
        assert!(segments.len() > 1);
        let count = segments.iter().map(|s| s.words.len()).sum::<usize>();
        assert!((58..=61).contains(&count), "{count}");
        assert!(segments.windows(2).all(|s| s[0].t1 <= s[1].t0 + 0.1));
        assert!(asr.decodes < 40, "{}", asr.decodes);
    }

    #[test]
    fn silence_costs_nothing() {
        let (segments, asr) = stream(&sound(&[(0.0, 30.0)]), &Live::default(), &["de", "en"], 0.1);
        assert_eq!((segments.len(), asr.decodes, asr.languages.len()), (0, 0, 0));
    }
}
