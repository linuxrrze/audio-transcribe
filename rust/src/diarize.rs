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
    embedder: SpeakerEmbeddingExtractor,
}

impl Diarizer {
    pub const NAME: &str = "sherpa-onnx";

    pub fn new(speakers: &Speakers) -> Result<Self> {
        let cores = std::thread::available_parallelism().map_or(2, |n| n.get());
        let num_threads = if speakers.num_threads > 0 { speakers.num_threads } else { (cores / 2).max(1) as i32 };
        let file = |name: &str| Ok::<_, anyhow::Error>(Some(models::onnx(name)?.to_string_lossy().into_owned()));
        let embedding = SpeakerEmbeddingExtractorConfig { model: file(&speakers.embedding_model)?, num_threads, ..Default::default() };
        let config = OfflineSpeakerDiarizationConfig {
            segmentation: OfflineSpeakerSegmentationModelConfig {
                pyannote: OfflineSpeakerSegmentationPyannoteModelConfig { model: file(&speakers.segmentation_model)?, ..Default::default() },
                num_threads,
                ..Default::default()
            },
            embedding: embedding.clone(),
            clustering: FastClusteringConfig { num_clusters: -1, threshold: speakers.diarize_threshold, ..Default::default() },
            min_duration_on: 0.3,
            min_duration_off: 0.5,
        };
        let embedder = SpeakerEmbeddingExtractor::create(&embedding).ok_or_else(|| anyhow!("Cannot load {}", speakers.embedding_model))?;
        Ok(Self { config, embedder })
    }

    /// The turns, sorted by start. `progress` gets the share done. This cannot be cancelled
    /// in between: sherpa-onnx has no way to.
    pub fn diarize(&self, audio: &[f32], num_speakers: Option<usize>, mut progress: impl FnMut(f64)) -> Result<Vec<Turn>> {
        let mut config = self.config.clone();
        config.clustering.num_clusters = num_speakers.map_or(-1, |n| n as i32);
        let diarizer = OfflineSpeakerDiarization::create(&config).ok_or_else(|| anyhow!("Cannot load the speaker models"))?;
        let result = diarizer
            .process_with_callback(audio, |done, total| progress(f64::from(done) / f64::from(total.max(1))))
            .ok_or_else(|| anyhow!("Speaker detection failed"))?;
        let turn = |s: sherpa_onnx::OfflineSpeakerDiarizationSegment| Turn { t0: s.start as f64, t1: s.end as f64, speaker: format!("S{}", s.speaker + 1) };
        Ok(result.sort_by_start_time().into_iter().map(turn).collect())
    }

    /// The voice embedding of a clip.
    pub fn embed(&self, clip: &[f32]) -> Result<Vec<f32>> {
        let compute = || {
            let stream = self.embedder.create_stream()?;
            stream.accept_waveform(SAMPLE_RATE as i32, clip);
            stream.input_finished();
            self.embedder.compute(&stream)
        };
        compute().ok_or_else(|| anyhow!("Cannot compare voices"))
    }
}
