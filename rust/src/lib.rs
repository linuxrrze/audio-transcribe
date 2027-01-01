//! Local transcription with speaker identification: the Rust port of the Python app in
//! `../src/transcribe`. Both use the same configuration, model folder and session format.

#[macro_use]
pub mod lang;

pub mod align;
pub mod asr;
pub mod audio;
pub mod bandwidth;
pub mod cluster;
pub mod config;
mod crypto;
pub mod diarize;
pub mod editing;
pub mod export;
#[cfg(feature = "gui")]
pub mod gui;
pub mod identity;
pub mod live;
pub mod model;
pub mod models;
pub mod npz;
pub mod pipeline;
#[cfg(feature = "gui")]
pub mod player;
pub mod resegment;
pub mod setup;
pub mod store;
pub mod vad;
pub mod vocabulary;
pub mod voiceprints;

/// All processing is on 16 kHz mono.
pub const SAMPLE_RATE: usize = 16_000;

/// Packages of whisper.cpp are built for processors with these instructions (from about 2013
/// on); without this check the program would just crash on others.
pub fn check_processor() -> anyhow::Result<()> {
    #[cfg(target_arch = "x86_64")]
    {
        let has = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") && is_x86_feature_detected!("f16c") && is_x86_feature_detected!("bmi2");
        anyhow::ensure!(has, tr!("This computer's processor is too old for Transcribe: it has no AVX2.", "Der Prozessor dieses Computers ist zu alt für Transcribe: Er hat kein AVX2."));
    }
    Ok(())
}

/// The samples between two times, as far as there are any.
pub fn slice(audio: &[f32], t0: f64, t1: f64) -> &[f32] {
    let at = |t: f64| ((t.max(0.0) * SAMPLE_RATE as f64) as usize).min(audio.len());
    &audio[at(t0)..at(t1).max(at(t0))]
}

/// The entry with the largest value, the first one of several (as Python's `max`).
pub(crate) fn first_max<K: Clone>(entries: &[(K, f64)]) -> Option<K> {
    let mut best: Option<&(K, f64)> = None;
    for entry in entries {
        if best.is_none_or(|b| entry.1 > b.1) {
            best = Some(entry);
        }
    }
    best.map(|b| b.0.clone())
}

/// Adds to the entry of `key`; entries keep the order in which they first came up.
pub(crate) fn add<K: PartialEq>(entries: &mut Vec<(K, f64)>, key: K, value: f64) {
    match entries.iter_mut().find(|e| e.0 == key) {
        Some(entry) => entry.1 += value,
        None => entries.push((key, value)),
    }
}
