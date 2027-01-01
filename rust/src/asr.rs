//! Speech recognition with whisper.cpp, linked in. The steps and numbers are those of the
//! Python app's whisper.cpp engine (`../src/transcribe/asr/whisper_cpp.py`), measured there.

use std::collections::HashMap;
use std::sync::LazyLock;

use anyhow::{anyhow, bail, Result};
use regex::Regex;
use whisper_rs::{
    DtwMode, DtwModelPreset, DtwParameters, FullParams, SamplingStrategy, WhisperContext, WhisperContextParameters, WhisperState,
    WhisperTokenId,
};

use crate::bandwidth::median;
use crate::config::Asr;
use crate::model::Word;
use crate::models;
use crate::vad::Vad;
use crate::SAMPLE_RATE;

// Speech regions as in faster-whisper's VAD filter
const VAD_MIN_SILENCE: f64 = 2.0;
const VAD_PAD: f64 = 0.4;
const WINDOW_S: f64 = 28.0; // speech per call (Whisper's window is 30 s)
/// Speech without words from which on it is decoded once more. With 0.5 s, more words come out
/// wrong than are found.
const UNHEARD_S: f64 = 0.8;
const MAX_PROMPT_TOKENS: usize = 220; // whisper.cpp keeps the last 223

/// Whether Whisper knows a language, by its code such as "de".
pub fn knows(language: &str) -> bool {
    language.len() <= 3 && whisper_rs::get_lang_id(language).is_some()
}

/// Whisper copies the style of its prompt: this one has capitals and punctuation.
fn style_prompt(language: &str) -> Option<&'static str> {
    match language {
        "de" => Some("Hallo zusammen. Also, dann fangen wir an."),
        "en" => Some("Hello, everyone. Let's get started."),
        _ => None,
    }
}

/// Word times come from the alignment heads, which are known for the standard models.
fn dtw_preset(model: &str) -> Option<DtwModelPreset> {
    static QUANTISED: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"-q\d.*$").unwrap());
    let name = model.rsplit(['/', '\\']).next()?;
    let name = name.strip_prefix("ggml-").unwrap_or(name);
    let name = QUANTISED.replace(name.strip_suffix(".bin").unwrap_or(name), "").replace('-', ".");
    Some(match name.as_str() {
        "tiny" => DtwModelPreset::Tiny,
        "tiny.en" => DtwModelPreset::TinyEn,
        "base" => DtwModelPreset::Base,
        "base.en" => DtwModelPreset::BaseEn,
        "small" => DtwModelPreset::Small,
        "small.en" => DtwModelPreset::SmallEn,
        "medium" => DtwModelPreset::Medium,
        "medium.en" => DtwModelPreset::MediumEn,
        "large.v1" => DtwModelPreset::LargeV1,
        "large.v2" => DtwModelPreset::LargeV2,
        "large.v3" => DtwModelPreset::LargeV3,
        "large.v3.turbo" => DtwModelPreset::LargeV3Turbo,
        _ => return None,
    })
}

/// How thorough Whisper is.
struct Effort {
    beam_size: i32,
    /// Again at higher temperatures if the result looks bad
    retry: bool,
    /// Encode 30 seconds, which Whisper was trained on, however short the audio is
    whole_window: bool,
}

/// How much Whisper's encoder has to look at for so many samples: 50 positions a second and
/// one second more. (For four seconds of speech that takes a fifth of the time of a whole
/// window, and the text is the same but for words that are cut off at the end.)
fn audio_context(samples: usize) -> i32 {
    let positions = (samples as f64 / SAMPLE_RATE as f64 + 1.0) * 50.0;
    ((positions / 64.0).ceil() as i32 * 64).clamp(64, 1500)
}

pub struct Whisper {
    context: WhisperContext,
    state: WhisperState,
    tokenizer: Tokenizer,
    vad: Vad,
    threads: i32,
    beam_size: i32,
    dtw: bool,
    hints: Option<String>,
    style: bool,
}

impl Whisper {
    pub const NAME: &str = "whisper.cpp";

    pub fn new(asr: &Asr, hints: Option<String>) -> Result<Self> {
        whisper_rs::install_logging_hooks();
        let path = models::whisper(&asr.model)?;
        let preset = dtw_preset(&asr.model);
        let mut params = WhisperContextParameters::default();
        params.use_gpu(match asr.device.as_str() {
            "cpu" => false,
            "auto" | "gpu" | "cuda" => true,
            other => bail!(tr!("asr.device must be auto, cpu or gpu, not {other:?}", "asr.device muss auto, cpu oder gpu sein, nicht {other:?}")),
        });
        // whisper.cpp silently drops DTW when flash attention is on
        params.flash_attn(preset.is_none());
        let dtw = preset.is_some();
        if let Some(model_preset) = preset {
            params.dtw_parameters(DtwParameters { mode: DtwMode::ModelPreset { model_preset }, ..Default::default() });
        }
        let name = path.to_str().ok_or_else(|| anyhow!(tr!("{}: not a valid name", "{}: kein gültiger Name", path.display())))?;
        let context = WhisperContext::new_with_params(name, params)?;
        let state = context.create_state()?;
        let tokenizer = Tokenizer::new((0..context.token_eot()).filter_map(|id| Some((context.token_to_bytes(id).ok()?.to_vec(), id))));
        let cores = std::thread::available_parallelism().map_or(4, |n| n.get());
        let threads = if asr.cpu_threads > 0 { asr.cpu_threads } else { cores.min(8) as i32 };
        let vad = Vad::new(&models::vad()?, asr.vad_threshold, asr.vad_threshold_narrowband)?;
        Ok(Self { context, state, tokenizer, vad, threads, beam_size: asr.beam_size, dtw, hints, style: asr.style_prompt })
    }

    pub fn speech_regions(&mut self, audio: &[f32]) -> Result<Vec<(f64, f64)>> {
        self.vad.regions(audio, 0.5, 0.2)
    }

    /// How likely each of the languages is, in their order; the sum is 1. Uses the first
    /// 30 seconds.
    pub fn detect_language(&mut self, audio: &[f32], languages: &[String]) -> Result<Vec<(String, f64)>> {
        self.state.pcm_to_mel(&audio[..audio.len().min(30 * SAMPLE_RATE)], self.threads as usize)?;
        let (_, all) = self.state.lang_detect(0, self.threads as usize)?;
        let probability = |lang: &String| whisper_rs::get_lang_id(lang).and_then(|id| all.get(id as usize)).map_or(0.0, |p| f64::from(*p));
        let found: Vec<f64> = languages.iter().map(probability).collect();
        let total: f64 = found.iter().sum();
        let share = |p: f64| if total > 0.0 { p / total } else { 1.0 / languages.len() as f64 };
        Ok(languages.iter().cloned().zip(found.into_iter().map(share)).collect())
    }

    /// Hint words first, then the previous text or the style prompt.
    fn prompt(&self, language: Option<&str>, context: Option<&str>) -> String {
        let text = context.or_else(|| language.filter(|_| self.style).and_then(style_prompt));
        [self.hints.as_deref(), text].into_iter().flatten().collect::<Vec<_>>().join(" ")
    }

    /// The words, with times from the start of `audio`. `progress` gets the seconds done and
    /// may cancel with an error.
    ///
    /// Each call to Whisper gets one window of speech without the silence, in which it would
    /// invent text. The previous window's text is the prompt only if it is well-formed:
    /// Whisper copies lower case without punctuation to everything that follows.
    pub fn transcribe(&mut self, audio: &[f32], language: Option<&str>, progress: impl FnMut(f64) -> Result<()>) -> Result<Vec<Word>> {
        let mut words = self.decode(audio, language, None, Effort { beam_size: self.beam_size, retry: true, whole_window: true }, progress)?;
        // Other times are too rough to tell where there are no words
        if self.dtw {
            self.hear_again(audio, language, &mut words)?;
        }
        Ok(words)
    }

    /// Among much speech, whisper.cpp leaves out short sentences now and then. Decodes speech
    /// that got no words again, on its own, and adds its words.
    fn hear_again(&mut self, audio: &[f32], language: Option<&str>, words: &mut Vec<Word>) -> Result<()> {
        const MARGIN: f64 = 0.1;
        let speech = self.vad.regions(audio, 0.2, 0.05)?;
        for (t0, t1) in unheard(&speech, words) {
            let start = (t0 - MARGIN).max(0.0);
            let mut params = self.params(strategy(self.beam_size));
            params.set_language(Some(language.unwrap_or("auto")));
            params.set_temperature_inc(0.2);
            let prompt = self.tokenizer.tokens(&self.prompt(language, None));
            set_prompt(&mut params, &prompt);
            self.state.full(params, crate::slice(audio, start, t1 + MARGIN))?;
            let mut new = tokens_to_words(&self.tokens()?, self.dtw);
            for word in &mut new {
                word.t0 = (word.t0 + start).clamp(t0, t1);
                word.t1 = (word.t1 + start).clamp(word.t0 + 0.01, t1 + MARGIN);
            }
            add_unheard(words, new, (t0 + t1) / 2.0);
        }
        Ok(())
    }

    /// The same for a few seconds of live audio, as fast as possible; `context` is the text
    /// before it.
    pub fn transcribe_live(&mut self, audio: &[f32], language: &str, context: Option<&str>, beam_size: i32) -> Result<Vec<Word>> {
        self.decode(audio, Some(language), context, Effort { beam_size, retry: false, whole_window: false }, |_| Ok(()))
    }

    /// The most likely of the languages for a few seconds of live audio.
    ///
    /// whisper.cpp's own detection encodes 30 seconds, or as much as the call before did.
    /// So this encodes the audio as for a transcription and asks for the language then.
    pub fn live_language(&mut self, audio: &[f32], languages: &[String]) -> Result<String> {
        let audio = &audio[..audio.len().min(30 * SAMPLE_RATE)];
        let mut params = self.params(SamplingStrategy::Greedy { best_of: 1 });
        params.set_language(Some("en")); // any: nothing of this text is used
        params.set_temperature_inc(0.0);
        params.set_single_segment(true);
        params.set_max_tokens(1);
        params.set_audio_ctx(audio_context(audio.len()));
        self.state.full(params, audio)?;
        self.state.decode(&[self.context.token_sot()], 0, self.threads as usize)?;
        let logits = self.state.get_logits()?;
        let score = |lang: &String| whisper_rs::get_lang_id(lang).and_then(|id| logits.get(self.context.token_lang(id) as usize)).map_or(f64::MIN, |l| f64::from(*l));
        let scores: Vec<(String, f64)> = languages.iter().map(|l| (l.clone(), score(l))).collect();
        crate::first_max(&scores).ok_or_else(|| anyhow!(tr!("There are no languages to choose from", "Es gibt keine Sprachen zur Auswahl")))
    }

    /// Forgets how little the live calls encoded, which `detect_language` would also do.
    pub fn end_live(&mut self) -> Result<()> {
        self.state = self.context.create_state()?;
        Ok(())
    }

    /// Speech in live audio: also short pauses count.
    pub fn live_regions(&mut self, audio: &[f32]) -> Result<Vec<(f64, f64)>> {
        self.vad.regions(audio, 0.3, 0.1)
    }

    fn decode(&mut self, audio: &[f32], language: Option<&str>, before: Option<&str>, effort: Effort, mut progress: impl FnMut(f64) -> Result<()>) -> Result<Vec<Word>> {
        let regions = self.vad.regions(audio, VAD_MIN_SILENCE, VAD_PAD)?;
        let (speech, pieces) = cut_speech(audio, &regions);
        if speech.len() < SAMPLE_RATE / 10 {
            return Ok(Vec::new());
        }
        let (mut words, mut context): (Vec<Word>, Option<String>) = (Vec::new(), before.map(String::from));
        let bounds = window_bounds(&speech);
        for (&a, &b) in bounds.iter().zip(&bounds[1..]) {
            let mut prompt = self.tokenizer.tokens(&self.prompt(language, context.as_deref()));
            if context.is_some() && prompt.len() > MAX_PROMPT_TOKENS {
                prompt = self.tokenizer.tokens(&self.prompt(language, None)); // whisper.cpp would cut the hint words
            }
            let mut params = self.params(strategy(effort.beam_size));
            params.set_language(Some(language.unwrap_or("auto")));
            params.set_temperature_inc(if effort.retry { 0.2 } else { 0.0 });
            if !effort.whole_window {
                params.set_audio_ctx(audio_context(b - a));
            }
            set_prompt(&mut params, &prompt);
            self.state.full(params, &speech[a..b])?;
            let start = a as f64 / SAMPLE_RATE as f64;
            let mut window = tokens_to_words(&self.tokens()?, self.dtw);
            for word in &mut window {
                word.t0 = to_original(start + word.t0, &pieces);
                word.t1 = to_original(start + word.t1, &pieces).max(word.t0 + 0.01);
            }
            context = previous_text(&window);
            words.extend(window);
            progress(to_original(b as f64 / SAMPLE_RATE as f64, &pieces))?;
        }
        Ok(words)
    }

    fn params<'a>(&self, strategy: SamplingStrategy) -> FullParams<'a, 'a> {
        let mut params = FullParams::new(strategy);
        params.set_n_threads(self.threads);
        params.set_no_context(true); // nothing from the previous call
        params.set_token_timestamps(true);
        params.set_suppress_nst(true);
        params.set_temperature(0.0);
        params.set_print_progress(false);
        params.set_print_realtime(false);
        params.set_print_timestamps(false);
        params.set_print_special(false);
        params
    }

    /// The text tokens of the last call.
    fn tokens(&self) -> Result<Vec<Token>> {
        let special = self.context.token_eot();
        let mut out = Vec::new();
        for segment in self.state.as_iter() {
            for token in (0..segment.n_tokens()).filter_map(|i| segment.get_token(i)) {
                let data = token.token_data();
                if data.id < special {
                    let seconds = |t: i64| t as f64 / 100.0;
                    out.push(Token { text: token.to_bytes()?.to_vec(), t0: seconds(data.t0), t1: seconds(data.t1), dtw: (data.t_dtw >= 0).then(|| seconds(data.t_dtw)), p: data.p.into() });
                }
            }
        }
        Ok(out)
    }
}

fn strategy(beam_size: i32) -> SamplingStrategy {
    match beam_size {
        ..=1 => SamplingStrategy::Greedy { best_of: 1 },
        beam_size => SamplingStrategy::BeamSearch { beam_size, patience: -1.0 },
    }
}

fn set_prompt<'a>(params: &mut FullParams<'a, 'a>, prompt: &'a [WhisperTokenId]) {
    if !prompt.is_empty() {
        params.set_tokens(prompt);
        // Exactly the prompt, no room for whisper.cpp's own feedback
        params.set_n_max_text_ctx(prompt.len() as i32 + 1);
    }
}

/// The parts of speech in which there are no words for `UNHEARD_S` or longer.
fn unheard(speech: &[(f64, f64)], words: &[Word]) -> Vec<(f64, f64)> {
    let mut out = Vec::new();
    for &(start, end) in speech {
        let mut from = start;
        for word in words.iter().filter(|w| w.t1 > start && w.t0 < end) {
            if word.t0 - from >= UNHEARD_S {
                out.push((from, word.t0));
            }
            from = from.max(word.t1);
        }
        if end - from >= UNHEARD_S {
            out.push((from, end));
        }
    }
    out
}

/// Puts words in at a time, unless Whisper is unsure of them, or they are there already and
/// only their times were wrong.
fn add_unheard(words: &mut Vec<Word>, new: Vec<Word>, time: f64) {
    const SURE: f64 = 0.5;
    let n = new.len();
    if n == 0 || new.iter().map(|w| w.confidence).sum::<f64>() / (n as f64) < SURE {
        return;
    }
    let plain = |words: &[Word]| -> Vec<String> { words.iter().map(|w| w.text.to_lowercase().chars().filter(|c| c.is_alphanumeric()).collect()).collect() };
    let at = words.iter().position(|w| w.t0 > time).unwrap_or(words.len());
    let near = plain(&words[at.saturating_sub(n + 1)..(at + n + 1).min(words.len())]);
    if !near.windows(n).any(|w| w == plain(&new)) {
        words.splice(at..at, new);
    }
}

/// Whisper's tokenizer, as whisper.cpp does it: words, then the longest known pieces.
///
/// whisper.cpp's own must not be called (so no `set_initial_prompt` either): it uses
/// `std::regex`, of which sherpa-onnx's library, built with another compiler, brings copies
/// as well. Linked into one program, they mix and it crashes.
struct Tokenizer(HashMap<Vec<u8>, WhisperTokenId>);

impl Tokenizer {
    fn new(vocabulary: impl Iterator<Item = (Vec<u8>, WhisperTokenId)>) -> Self {
        Self(vocabulary.collect())
    }

    fn tokens(&self, text: &str) -> Vec<WhisperTokenId> {
        static WORDS: LazyLock<regex::bytes::Regex> =
            LazyLock::new(|| regex::bytes::Regex::new(r"(?-u)'s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+").unwrap());
        let text = text.split_whitespace().collect::<Vec<_>>().join(" ");
        let mut out = Vec::new();
        for word in WORDS.find_iter(text.as_bytes()).map(|m| m.as_bytes()) {
            let mut i = 0;
            while i < word.len() {
                match (i + 1..=word.len()).rev().find_map(|j| Some((j, *self.0.get(&word[i..j])?))) {
                    Some((end, id)) => {
                        out.push(id);
                        i = end;
                    }
                    None => i += 1, // whisper.cpp skips unknown bytes, too
                }
            }
        }
        out
    }
}

/// A region of the audio within the speech put together without the pauses (seconds).
#[derive(Clone, Copy, Debug)]
struct Piece {
    original: f64,
    cut: f64,
    length: f64,
}

fn cut_speech(audio: &[f32], regions: &[(f64, f64)]) -> (Vec<f32>, Vec<Piece>) {
    let (mut speech, mut pieces) = (Vec::new(), Vec::new());
    let seconds = |n: usize| n as f64 / SAMPLE_RATE as f64;
    for &(t0, t1) in regions {
        let part = crate::slice(audio, t0, t1);
        if !part.is_empty() {
            pieces.push(Piece { original: t0, cut: seconds(speech.len()), length: seconds(part.len()) });
            speech.extend_from_slice(part);
        }
    }
    (speech, pieces)
}

/// A time in the cut speech as time in the original audio.
fn to_original(t: f64, pieces: &[Piece]) -> f64 {
    match pieces.iter().find(|p| t < p.cut + p.length) {
        Some(p) => p.original + (t - p.cut).max(0.0),
        None => pieces.last().map_or(t, |p| p.original + p.length),
    }
}

/// Where to cut speech into windows of at most `WINDOW_S`: at the quietest 0.1 s of each
/// window's last 8 seconds.
fn window_bounds(speech: &[f32]) -> Vec<usize> {
    let frame = SAMPLE_RATE / 10;
    let max = (WINDOW_S * SAMPLE_RATE as f64) as usize;
    let mut bounds = vec![0];
    let mut last = 0;
    while speech.len() - last > max {
        let low = last + max - 8 * SAMPLE_RATE;
        let energy = |f: &[f32]| f.iter().map(|s| s * s).sum::<f32>();
        let frames = speech[low..last + max].chunks_exact(frame).map(energy).enumerate();
        let quietest = frames.min_by(|a, b| a.1.total_cmp(&b.1)).map_or(0, |f| f.0);
        last = low + quietest * frame + frame / 2;
        bounds.push(last);
    }
    bounds.push(speech.len());
    bounds
}

/// The end of a window's text, in whole sentences, as context for the next window; only if
/// it has capitals and punctuation.
pub(crate) fn previous_text(words: &[Word]) -> Option<String> {
    static BOUNDARY: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[.?!]\s+").unwrap());
    const MAX_CHARS: usize = 200;
    let text: String = words.iter().map(|w| w.text.as_str()).collect();
    let text = text.trim();
    if !text.contains(['.', '?', '!']) || !text.chars().any(|c| c.is_ascii_uppercase() || "ÄÖÜ".contains(c)) {
        return None;
    }
    let Some((cut, _)) = text.char_indices().rev().nth(MAX_CHARS - 1).filter(|(i, _)| *i > 0) else {
        return Some(text.to_string());
    };
    let end = &text[cut..];
    Some(BOUNDARY.find(end).map_or(end, |m| &end[m.end()..]).to_string())
}

/// A part of a word (times in seconds). The bytes can end within a character.
struct Token {
    text: Vec<u8>,
    t0: f64,
    t1: f64,
    /// Where it ends according to the alignment
    dtw: Option<f64>,
    p: f64,
}

/// Puts tokens together to words: a space starts a new one.
///
/// Whisper's own token times are rough, and the last one before a pause is stretched over
/// it, so durations are capped. With `use_dtw` a word ends where the alignment says and
/// starts where the one before ended, or after a pause as long before its end as it can
/// take to say it.
fn tokens_to_words(tokens: &[Token], use_dtw: bool) -> Vec<Word> {
    struct Open {
        text: Vec<u8>,
        t0: f64,
        t1: f64,
        p: Vec<f64>,
        dtw: Option<f64>,
    }
    let mut open: Vec<Open> = Vec::new();
    for token in tokens.iter().filter(|t| !t.text.is_empty()) {
        // Punctuation is not spoken. Part of a character is: it belongs to a letter.
        let spoken = match std::str::from_utf8(&token.text) {
            Ok(text) => text.chars().any(|c| c.is_alphanumeric() || c == '_'),
            Err(_) => true,
        };
        match open.last_mut().filter(|_| token.text[0] != b' ') {
            Some(word) => {
                word.text.extend_from_slice(&token.text);
                word.p.push(token.p);
                if spoken {
                    word.t1 = word.t1.max(token.t1);
                }
            }
            None => open.push(Open { text: token.text.clone(), t0: token.t0, t1: token.t1, p: vec![token.p], dtw: None }),
        }
        if let (true, Some(end), Some(word)) = (spoken, token.dtw, open.last_mut()) {
            word.dtw = Some(end);
        }
    }
    let (mut words, mut ends) = (Vec::new(), Vec::new());
    for word in open {
        let text = String::from_utf8_lossy(&word.text).into_owned();
        let trimmed = text.trim();
        if trimmed.is_empty() || (trimmed.starts_with('[') && trimmed.find(']') == Some(trimmed.len() - 1)) {
            continue; // [BLANK_AUDIO]
        }
        let confidence = word.p.iter().sum::<f64>() / word.p.len() as f64;
        words.push(Word { text, t0: word.t0, t1: word.t1.max(word.t0 + 0.01), confidence, speaker_id: None, overlap: false });
        ends.push(word.dtw);
    }
    if words.is_empty() {
        return words;
    }
    if let (true, Some(ends)) = (use_dtw, ends.into_iter().collect::<Option<Vec<f64>>>()) {
        let mut previous = 0.0;
        for (word, end) in words.iter_mut().zip(ends) {
            let letters = word.text.chars().filter(|c| c.is_alphanumeric()).count();
            word.t1 = f64::max(end, previous + 0.01);
            word.t0 = f64::max(previous, end - (0.15 + 0.06 * letters as f64)).min(word.t1 - 0.01);
            previous = word.t1;
        }
        return words;
    }
    let limit = (2.0 * median(&mut words.iter().map(|w| w.t1 - w.t0).collect::<Vec<_>>())).max(0.5);
    words.iter_mut().for_each(|w| w.t1 = w.t1.min(w.t0 + limit));
    words
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::align::tests::word;

    fn token(text: &[u8], t0: f64, t1: f64, dtw: Option<f64>) -> Token {
        Token { text: text.to_vec(), t0, t1, dtw, p: 0.5 }
    }

    #[test]
    fn speech_without_words_is_found() {
        let words = [word(" one", 1.5, 2.0), word(" two", 2.5, 3.0)];
        assert_eq!(unheard(&[(0.5, 4.0), (6.0, 6.7), (8.0, 9.0)], &words), [(0.5, 1.5), (3.0, 4.0), (8.0, 9.0)]);
        assert_eq!(unheard(&[(1.0, 3.5)], &words), []);
    }

    #[test]
    fn words_are_added_once_and_only_if_sure() {
        let texts = |words: &[Word]| words.iter().map(|w| w.text.as_str()).collect::<String>();
        let mut words = vec![word(" Yes.", 0.0, 0.5), word(" Good idea.", 3.0, 4.0)];
        add_unheard(&mut words, vec![word(" Really?", 1.0, 2.0)], 1.5);
        assert_eq!(texts(&words), " Yes. Really? Good idea.");
        add_unheard(&mut words, vec![word(" good idea", 2.2, 2.9)], 2.5);
        add_unheard(&mut words, vec![Word { confidence: 0.3, ..word(" Hm", 2.2, 2.9) }], 2.5);
        add_unheard(&mut words, Vec::new(), 2.5);
        assert_eq!(texts(&words), " Yes. Really? Good idea.");
    }

    #[test]
    fn tokens_become_words_even_when_split_within_a_character() {
        let umlaut = "ü".as_bytes();
        let tokens = [token(b" f", 0.0, 0.1, Some(0.1)), token(&umlaut[..1], 0.1, 0.2, Some(0.2)), token(&umlaut[1..], 0.2, 0.3, Some(0.3)), token(b"r", 0.3, 0.4, Some(0.4)), token(b",", 0.4, 9.0, Some(9.0)), token(b" uns", 9.0, 9.4, Some(9.4))];
        let words = tokens_to_words(&tokens, true);
        assert_eq!(words.iter().map(|w| w.text.as_str()).collect::<Vec<_>>(), [" für,", " uns"]);
        assert_eq!(words[0].t1, 0.4); // the comma is not spoken
        assert!((words[1].t0 - (9.4 - 0.33)).abs() < 1e-9); // the pause is not part of the word
    }

    #[test]
    fn without_alignment_stretched_words_are_capped() {
        let tokens = [token(b" a", 0.0, 0.3, None), token(b" b", 0.3, 0.6, None), token(b" here", 0.6, 26.0, None), token(b" [BLANK_AUDIO]", 26.0, 27.0, None)];
        let words = tokens_to_words(&tokens, true);
        assert_eq!(words.len(), 3);
        assert!((words[2].t1 - 1.2).abs() < 1e-9);
    }

    #[test]
    fn prompts_are_split_into_the_longest_known_pieces() {
        let known = [" Hall", "Hall", "o", " ", ",", " zu", "sammen", "'s", "\u{fc}"];
        let tokenizer = Tokenizer::new(known.iter().enumerate().map(|(i, t)| (t.as_bytes().to_vec(), i as i32)));
        assert_eq!(tokenizer.tokens("Hallo,  zusammen's \u{fc}x"), [1, 2, 4, 5, 6, 7, 3, 8]);
        assert!(tokenizer.tokens("").is_empty());
    }

    #[test]
    fn times_map_back_to_the_original() {
        let audio = vec![0.1; 20 * SAMPLE_RATE];
        let (speech, pieces) = cut_speech(&audio, &[(2.0, 4.0), (10.0, 11.0)]);
        assert_eq!(speech.len(), 3 * SAMPLE_RATE);
        for (t, original) in [(0.0, 2.0), (1.5, 3.5), (2.5, 10.5), (9.0, 11.0)] {
            assert!((to_original(t, &pieces) - original).abs() < 1e-9);
        }
    }

    #[test]
    fn windows_are_cut_in_pauses() {
        let mut speech = vec![0.5; 40 * SAMPLE_RATE];
        speech[25 * SAMPLE_RATE..25 * SAMPLE_RATE + 1600].fill(0.0);
        assert_eq!(window_bounds(&speech), [0, 25 * SAMPLE_RATE + 800, 40 * SAMPLE_RATE]);
        assert_eq!(window_bounds(&speech[..SAMPLE_RATE]), [0, SAMPLE_RATE]);
    }

    #[test]
    fn only_well_formed_text_is_context() {
        assert_eq!(previous_text(&[word(" no capitals.", 0.0, 1.0)]), None);
        assert_eq!(previous_text(&[word(" No punctuation", 0.0, 1.0)]), None);
        assert_eq!(previous_text(&[word(" Good. Morning", 0.0, 1.0)]).unwrap(), "Good. Morning");
        let long = format!("{} Übrig bleibt das.", "Ganz langer Anfang. ".repeat(12));
        let end = previous_text(&[word(&long, 0.0, 1.0)]).unwrap();
        assert!(end.starts_with("Ganz langer Anfang.") && end.ends_with("das.") && end.chars().count() <= 200, "{end}");
    }

    #[test]
    fn model_names_have_alignment_heads() {
        for name in ["small", "/x/ggml-small-q5_1.bin", "large-v3-turbo"] {
            assert!(dtw_preset(name).is_some(), "{name}");
        }
        assert!(dtw_preset("my-model.bin").is_none());
    }
}
