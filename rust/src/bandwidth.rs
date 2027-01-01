//! Telephone audio: does it lack everything above ~3.4 kHz? Speech detection needs another
//! threshold there. (`../src/transcribe/audio/bandwidth.py` has the measurements.)

use crate::SAMPLE_RATE;

pub(crate) const CUTOFF: f64 = 1e-4;
const MIN_LEVEL: f32 = 1e-3; // quieter windows are silence: no evidence

/// Energy above 4 kHz relative to 300-3400 Hz, or `None` without enough signal.
pub fn high_band_ratio(audio: &[f32]) -> Option<f64> {
    let rms = (audio.iter().map(|s| s * s).sum::<f32>() / audio.len().max(1) as f32).sqrt();
    if audio.len() < SAMPLE_RATE / 10 || rms < MIN_LEVEL {
        return None;
    }
    let fft = realfft::RealFftPlanner::<f32>::new().plan_fft_forward(audio.len());
    let mut spectrum = fft.make_output_vec();
    fft.process(&mut audio.to_vec(), &mut spectrum).ok()?;
    let (mut speech, mut high) = (0.0, 0.0);
    for (i, value) in spectrum.iter().enumerate() {
        let f = i as f64 * SAMPLE_RATE as f64 / audio.len() as f64;
        let energy = value.norm_sqr() as f64;
        if f > 300.0 && f < 3400.0 {
            speech += energy;
        } else if f > 4000.0 && f < 7500.0 {
            high += energy;
        }
    }
    (speech > 0.0).then(|| high / speech)
}

/// Median decision over one-second pieces of a recording.
pub fn is_narrowband(audio: &[f32]) -> bool {
    let end = audio.len().saturating_sub(SAMPLE_RATE / 2).max(1);
    let mut ratios: Vec<f64> = (0..end)
        .step_by(SAMPLE_RATE)
        .filter_map(|i| high_band_ratio(&audio[i.min(audio.len())..(i + SAMPLE_RATE).min(audio.len())]))
        .collect();
    !ratios.is_empty() && median(&mut ratios) < CUTOFF
}

/// The middle value, the mean of both for an even count (not for an empty list).
pub(crate) fn median(values: &mut [f64]) -> f64 {
    values.sort_by(f64::total_cmp);
    let n = values.len();
    (values[(n - 1) / 2] + values[n / 2]) / 2.0
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tones(frequencies: &[f32]) -> Vec<f32> {
        (0..3 * SAMPLE_RATE).map(|i| frequencies.iter().map(|f| 0.1 * (i as f32 * f * std::f32::consts::TAU / SAMPLE_RATE as f32).sin()).sum()).collect()
    }

    #[test]
    fn telephone_audio_has_nothing_above_4_khz() {
        assert!(is_narrowband(&tones(&[500.0, 1500.0])));
        assert!(!is_narrowband(&tones(&[500.0, 1500.0, 5000.0])));
    }

    #[test]
    fn silence_is_no_evidence() {
        assert!(!is_narrowband(&vec![0.0; 2 * SAMPLE_RATE]));
        assert!(!is_narrowband(&[]));
    }
}
