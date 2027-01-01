//! Speech detection: Silero's probabilities (computed by whisper.cpp) and the same rules for
//! turning them into regions as faster-whisper, which the Python app uses.

use std::path::Path;

use anyhow::{anyhow, Result};
use whisper_rs::{WhisperVadContext, WhisperVadContextParams};

use crate::bandwidth::is_narrowband;
use crate::SAMPLE_RATE;

const WINDOW: usize = 512; // samples per probability

pub struct Vad {
    context: WhisperVadContext,
    wideband: f32,
    narrowband: f32,
}

impl Vad {
    pub fn new(model: &Path, wideband: f32, narrowband: f32) -> Result<Self> {
        whisper_rs::install_logging_hooks(); // otherwise it prints a lot
        let path = model.to_str().ok_or_else(|| anyhow!(tr!("{}: not a valid name", "{}: kein gültiger Name", model.display())))?;
        let mut params = WhisperVadContextParams::new();
        params.set_n_threads(1);
        Ok(Self { context: WhisperVadContext::new(path, params)?, wideband, narrowband })
    }

    /// The speech regions in seconds: pauses shorter than `min_silence` belong to them, and
    /// each gets `pad` seconds on both sides.
    pub fn regions(&mut self, audio: &[f32], min_silence: f64, pad: f64) -> Result<Vec<(f64, f64)>> {
        if audio.is_empty() {
            return Ok(Vec::new());
        }
        let threshold = if is_narrowband(audio) { self.narrowband } else { self.wideband };
        self.context.detect_speech(audio)?;
        let samples = |s: f64| (s * SAMPLE_RATE as f64) as usize;
        let found = regions(self.context.probabilities(), audio.len(), threshold, samples(min_silence), samples(pad));
        Ok(found.into_iter().map(|(a, b)| (a as f64 / SAMPLE_RATE as f64, b as f64 / SAMPLE_RATE as f64)).collect())
    }
}

/// Regions in samples. Speech starts at `threshold` and ends once the probability stays
/// 0.15 below it for `min_silence`.
fn regions(probabilities: &[f32], len: usize, threshold: f32, min_silence: usize, pad: usize) -> Vec<(usize, usize)> {
    let low = (threshold - 0.15).max(0.01);
    let (mut out, mut start, mut end) = (Vec::new(), None, None);
    for (i, &p) in probabilities.iter().enumerate() {
        let now = i * WINDOW;
        if p >= threshold {
            end = None;
            start = start.or(Some(now));
        } else if let (true, Some(from)) = (p < low, start) {
            let silent_since = *end.get_or_insert(now);
            if now - silent_since >= min_silence {
                out.push((from, silent_since));
                (start, end) = (None, None);
            }
        }
    }
    if let Some(from) = start.filter(|&s| s < len) {
        out.push((from, len));
    }
    // Padding; a pause too short for both sides is divided between them
    for i in 0..out.len() {
        if i == 0 {
            out[0].0 = out[0].0.saturating_sub(pad);
        }
        if i + 1 < out.len() {
            let silence = out[i + 1].0 - out[i].1;
            let half = if silence < 2 * pad { silence / 2 } else { pad };
            out[i].1 += half;
            out[i + 1].0 -= half;
        } else {
            out[i].1 = (out[i].1 + pad).min(len);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    const LEN: usize = 100 * WINDOW;

    fn probabilities(speech: &[(usize, usize)]) -> Vec<f32> {
        (0..100).map(|i| if speech.iter().any(|&(a, b)| i >= a && i < b) { 0.9 } else { 0.1 }).collect()
    }

    #[test]
    fn regions_are_padded_and_short_pauses_bridged() {
        let p = probabilities(&[(10, 20), (23, 30), (60, 70)]);
        assert_eq!(regions(&p, LEN, 0.5, 5 * WINDOW, 2 * WINDOW), [(8 * WINDOW, 32 * WINDOW), (58 * WINDOW, 72 * WINDOW)]);
    }

    #[test]
    fn padding_never_overlaps() {
        let p = probabilities(&[(10, 20), (30, 40)]);
        assert_eq!(regions(&p, LEN, 0.5, 5 * WINDOW, 8 * WINDOW), [(2 * WINDOW, 25 * WINDOW), (25 * WINDOW, 48 * WINDOW)]);
    }

    #[test]
    fn speech_may_last_until_the_end() {
        assert_eq!(regions(&probabilities(&[(95, 100)]), LEN, 0.5, 5 * WINDOW, WINDOW), [(94 * WINDOW, LEN)]);
        assert!(regions(&probabilities(&[]), LEN, 0.5, 5 * WINDOW, WINDOW).is_empty());
    }
}
