//! Who speaks when, and what a voice sounds like (sherpa-onnx, the same models as the
//! Python app).

use anyhow::{anyhow, Result};
use sherpa_onnx::{
    FastClusteringConfig, OfflineSpeakerDiarization, OfflineSpeakerDiarizationConfig, OfflineSpeakerSegmentationModelConfig,
    OfflineSpeakerSegmentationPyannoteModelConfig, SpeakerEmbeddingExtractor, SpeakerEmbeddingExtractorConfig,
};

use crate::align::Turn;
use crate::config::Speakers;
use crate::models;
use crate::SAMPLE_RATE;

pub struct Diarizer {
    config: OfflineSpeakerDiarizationConfig,
    embedder: Embedder,
}

/// Turns speech into numbers that are similar for the same voice.
pub struct Embedder(SpeakerEmbeddingExtractor);

fn embedding_config(speakers: &Speakers) -> Result<SpeakerEmbeddingExtractorConfig> {
    let cores = std::thread::available_parallelism().map_or(2, |n| n.get());
    let num_threads = if speakers.num_threads > 0 { speakers.num_threads } else { (cores / 2).max(1) as i32 };
    Ok(SpeakerEmbeddingExtractorConfig { model: Some(file(&speakers.embedding_model)?), num_threads, ..Default::default() })
}

fn file(model: &str) -> Result<String> {
    Ok(models::onnx(model)?.to_string_lossy().into_owned())
}

/// The embedding model fails on more than 122.88 s, and as a C++ exception that ends the whole
/// program. Two minutes say enough about a voice.
const MAX_CLIP: usize = 120 * SAMPLE_RATE;

/// The middle of a clip that is too long for the model.
fn within_limit(clip: &[f32]) -> &[f32] {
    let spare = clip.len().saturating_sub(MAX_CLIP);
    &clip[spare / 2..clip.len() - spare.div_ceil(2)]
}

impl Embedder {
    pub fn new(speakers: &Speakers) -> Result<Self> {
        let extractor = SpeakerEmbeddingExtractor::create(&embedding_config(speakers)?);
        Ok(Self(extractor.ok_or_else(|| anyhow!(tr!("Cannot load {}", "{} kann nicht geladen werden", speakers.embedding_model)))?))
    }

    /// The voice embedding of a clip.
    pub fn embed(&self, clip: &[f32]) -> Result<Vec<f32>> {
        let compute = || {
            let stream = self.0.create_stream()?;
            stream.accept_waveform(SAMPLE_RATE as i32, within_limit(clip));
            stream.input_finished();
            self.0.compute(&stream)
        };
        compute().ok_or_else(|| anyhow!(tr!("Cannot compare voices", "Stimmen können nicht verglichen werden")))
    }
}

impl Diarizer {
    pub const NAME: &str = "sherpa-onnx";

    pub fn new(speakers: &Speakers) -> Result<Self> {
        let embedding = embedding_config(speakers)?;
        let config = OfflineSpeakerDiarizationConfig {
            segmentation: OfflineSpeakerSegmentationModelConfig {
                pyannote: OfflineSpeakerSegmentationPyannoteModelConfig { model: Some(file(&speakers.segmentation_model)?), ..Default::default() },
                num_threads: embedding.num_threads,
                ..Default::default()
            },
            embedding,
            clustering: FastClusteringConfig { num_clusters: -1, threshold: speakers.diarize_threshold, ..Default::default() },
            min_duration_on: 0.3,
            min_duration_off: 0.5,
        };
        Ok(Self { config, embedder: Embedder::new(speakers)? })
    }

    /// The turns, sorted by start. `progress` gets the share done. This cannot be cancelled
    /// in between: sherpa-onnx has no way to.
    pub fn diarize(&self, audio: &[f32], num_speakers: Option<usize>, mut progress: impl FnMut(f64)) -> Result<Vec<Turn>> {
        let mut config = self.config.clone();
        config.clustering.num_clusters = num_speakers.map_or(-1, |n| n as i32);
        let diarizer = OfflineSpeakerDiarization::create(&config).ok_or_else(|| anyhow!(tr!("Cannot load the speaker models", "Die Sprechermodelle können nicht geladen werden")))?;
        let result = diarizer
            .process_with_callback(audio, |done, total| progress(f64::from(done) / f64::from(total.max(1))))
            .ok_or_else(|| anyhow!(tr!("Speaker detection failed", "Die Sprechererkennung ist fehlgeschlagen")))?;
        let turn = |s: sherpa_onnx::OfflineSpeakerDiarizationSegment| Turn { t0: s.start as f64, t1: s.end as f64, speaker: format!("S{}", s.speaker + 1) };
        Ok(result.sort_by_start_time().into_iter().map(turn).collect())
    }

    /// The voice embedding of a clip.
    pub fn embed(&self, clip: &[f32]) -> Result<Vec<f32>> {
        self.embedder.embed(clip)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn long_clips_are_cut_to_their_middle() {
        let mut clip = vec![0.0; MAX_CLIP + 3];
        clip[1] = 1.0;
        assert_eq!(within_limit(&clip).len(), MAX_CLIP);
        assert_eq!(within_limit(&clip)[0], 1.0);
        assert_eq!(within_limit(&clip[..MAX_CLIP]).len(), MAX_CLIP);
        assert!(within_limit(&[]).is_empty());
    }
}
