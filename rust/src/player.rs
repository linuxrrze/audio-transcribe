//! Playing a recording.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;

use anyhow::{anyhow, bail, Result};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{FromSample, Sample, SampleFormat, SizedSample, StreamConfig};

use crate::SAMPLE_RATE;

/// A recording, 16 kHz mono. 16 bits are enough to listen and need half the memory.
pub struct Recording(Vec<i16>);

impl Recording {
    /// All channels together.
    pub fn mix(channels: Vec<(String, Vec<f32>)>) -> Self {
        let length = channels.iter().map(|c| c.1.len()).max().unwrap_or(0);
        let at = |i: usize| channels.iter().filter_map(|c| c.1.get(i)).sum::<f32>();
        Self((0..length).map(|i| (at(i).clamp(-1.0, 1.0) * 32767.0) as i16).collect())
    }

    pub fn seconds(&self) -> f64 {
        self.0.len() as f64 / SAMPLE_RATE as f64
    }

    /// The signal between samples, by a cubic curve through the four around.
    fn at(&self, position: f64) -> f32 {
        let (i, x) = (position as usize, position.fract() as f32);
        let sample = |i: Option<usize>| i.and_then(|i| self.0.get(i)).map_or(0.0, |s| f32::from(*s) / 32768.0);
        let (a, b, c, d) = (sample(i.checked_sub(1)), sample(Some(i)), sample(Some(i + 1)), sample(Some(i + 2)));
        b + 0.5 * x * (c - a + x * (2.0 * a - 5.0 * b + 4.0 * c - d + x * (3.0 * (b - c) + d - a)))
    }
}

struct Shared {
    recording: Recording,
    /// In samples, as the bits of an f64
    position: AtomicU64,
    failed: AtomicBool,
}

impl Shared {
    fn position(&self) -> f64 {
        f64::from_bits(self.position.load(Ordering::Relaxed))
    }

    fn fill<T: Sample + FromSample<f32>>(&self, out: &mut [T], channels: usize, rate: u32) {
        let (step, before) = (SAMPLE_RATE as f64 / f64::from(rate), self.position());
        let mut position = before;
        for frame in out.chunks_mut(channels) {
            frame.fill(T::from_sample(self.recording.at(position)));
            position += step;
        }
        let end = self.recording.0.len() as f64;
        // not if the user went somewhere else meanwhile
        let _ = self.position.compare_exchange(before.to_bits(), position.min(end).to_bits(), Ordering::Relaxed, Ordering::Relaxed);
    }
}

pub struct Player {
    shared: Arc<Shared>,
    /// Only while it plays
    stream: Option<cpal::Stream>,
}

impl Player {
    pub fn new(recording: Recording) -> Self {
        Self { shared: Arc::new(Shared { recording, position: AtomicU64::new(0f64.to_bits()), failed: AtomicBool::new(false) }), stream: None }
    }

    pub fn play(&mut self) -> Result<()> {
        if self.at_end() {
            self.seek(0.0);
        }
        self.shared.failed.store(false, Ordering::Relaxed);
        let device = cpal::default_host().default_output_device().ok_or_else(|| anyhow!(tr!("There is no sound output", "Es gibt keine Tonausgabe")))?;
        let config = device.default_output_config()?;
        let stream = match config.sample_format() {
            SampleFormat::F32 => self.stream::<f32>(&device, config.into()),
            SampleFormat::I16 => self.stream::<i16>(&device, config.into()),
            SampleFormat::U16 => self.stream::<u16>(&device, config.into()),
            SampleFormat::I32 => self.stream::<i32>(&device, config.into()),
            SampleFormat::U8 => self.stream::<u8>(&device, config.into()),
            other => bail!(tr!("The sound output wants an unknown format ({other})", "Die Tonausgabe verlangt ein unbekanntes Format ({other})")),
        }?;
        stream.play()?;
        self.stream = Some(stream);
        Ok(())
    }

    fn stream<T: SizedSample + FromSample<f32>>(&self, device: &cpal::Device, config: StreamConfig) -> Result<cpal::Stream> {
        let (shared, errors) = (self.shared.clone(), self.shared.clone());
        let (channels, rate) = (config.channels as usize, config.sample_rate);
        let failed = move |e: cpal::Error| {
            use cpal::ErrorKind::{DeviceChanged, RealtimeDenied, Xrun};
            if !matches!(e.kind(), DeviceChanged | RealtimeDenied | Xrun) {
                errors.failed.store(true, Ordering::Relaxed);
            }
        };
        Ok(device.build_output_stream(config, move |out: &mut [T], _: &cpal::OutputCallbackInfo| shared.fill(out, channels, rate), failed, None)?)
    }

    pub fn pause(&mut self) {
        self.stream = None;
    }

    /// Stops at the end, or if the sound output is gone.
    pub fn is_playing(&mut self) -> bool {
        if self.at_end() || self.shared.failed.load(Ordering::Relaxed) {
            self.stream = None;
        }
        self.stream.is_some()
    }

    fn at_end(&self) -> bool {
        self.shared.position() >= self.shared.recording.0.len() as f64
    }

    pub fn seek(&self, seconds: f64) {
        let position = (seconds * SAMPLE_RATE as f64).clamp(0.0, self.shared.recording.0.len() as f64);
        self.shared.position.store(position.to_bits(), Ordering::Relaxed);
    }

    pub fn position(&self) -> f64 {
        self.shared.position() / SAMPLE_RATE as f64
    }

    pub fn seconds(&self) -> f64 {
        self.shared.recording.seconds()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_sound_is_resampled_for_the_output() {
        let tone = |rate: f32, n: usize| -> Vec<f32> { (0..n).map(|i| 0.5 * (i as f32 * 440.0 * std::f32::consts::TAU / rate).sin()).collect() };
        let player = Player::new(Recording::mix(vec![("a".into(), tone(16_000.0, 16_000)), ("b".into(), vec![0.0; 100])]));
        let mut out = vec![0f32; 2 * 4800];
        player.seek(0.1);
        player.shared.fill(&mut out, 2, 48_000);
        assert!((player.position() - 0.2).abs() < 1e-9 && player.seconds() == 1.0);
        let expected = &tone(48_000.0, 9600)[4800..];
        assert!(out.chunks(2).zip(expected).all(|(o, e)| o[0] == o[1] && (o[0] - e).abs() < 0.01));
    }

    #[test]
    fn it_ends_with_silence() {
        let mut player = Player::new(Recording::mix(vec![(String::new(), vec![0.5; 160])]));
        let mut out = vec![1i16; 1000];
        player.shared.fill(&mut out, 1, 16_000);
        assert!(out[0] > 0 && out[999] == 0 && !player.is_playing());
        assert_eq!(player.position(), 0.01);
        player.seek(-5.0);
        assert_eq!(player.position(), 0.0);
    }
}
