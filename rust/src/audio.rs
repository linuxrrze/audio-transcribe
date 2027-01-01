//! Reading audio and video files, and storing recordings as FLAC.

use std::fs::File;
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::LazyLock;

use anyhow::{anyhow, bail, Context, Result};
use rubato::audioadapter_buffers::direct::SequentialSliceOfVecs;
use rubato::{Fft, FixedSync, Resampler};
use symphonia::core::codecs::audio::AudioDecoderOptions;
use symphonia::core::codecs::registry::CodecRegistry;
use symphonia::core::errors::Error;
use symphonia::core::formats::probe::Hint;
use symphonia::core::formats::{FormatOptions, TrackType};
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;

use crate::SAMPLE_RATE;

/// Symphonia's decoders, and libopus (WebM, voice messages).
static CODECS: LazyLock<CodecRegistry> = LazyLock::new(|| {
    let mut codecs = CodecRegistry::new();
    symphonia::default::register_enabled_codecs(&mut codecs);
    codecs.register_audio_decoder::<symphonia_adapter_libopus::OpusDecoder>();
    codecs
});

/// A file's first audio track as 16 kHz mono. What cannot be read here (AMR, WMA, Opus with
/// more than two channels) is left to the program ffmpeg, if it is installed.
pub fn load(path: &Path) -> Result<Vec<f32>> {
    decode(path).or_else(|problem| {
        if !path.is_file() {
            return Err(problem);
        }
        match ffmpeg(path) {
            Ok(Some(samples)) => Ok(samples),
            Ok(None) => Err(problem),
            Err(_) => Err(problem.context(tr!("This file cannot be read without the program ffmpeg, which is not installed", "Ohne das Programm ffmpeg, das nicht installiert ist, kann diese Datei nicht gelesen werden"))),
        }
    })
}

/// None if it cannot read the file, either; an error if there is no ffmpeg.
fn ffmpeg(path: &Path) -> std::io::Result<Option<Vec<f32>>> {
    let mut command = Command::new("ffmpeg");
    // Nothing but this file: some formats are lists of other addresses
    command.args(["-nostdin", "-v", "error", "-protocol_whitelist", "file,pipe", "-i"]).arg(std::path::absolute(path)?);
    command.args(["-map", "0:a:0", "-f", "f32le", "-ac", "1", "-ar"]).arg(SAMPLE_RATE.to_string()).arg("pipe:1");
    // No console window on Windows
    #[cfg(windows)]
    std::os::windows::process::CommandExt::creation_flags(&mut command, 0x0800_0000);
    let out = command.stdin(Stdio::null()).stderr(Stdio::null()).output()?;
    let samples: Vec<f32> = out.stdout.as_chunks().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
    Ok((out.status.success() && !samples.is_empty()).then_some(samples))
}

fn decode(path: &Path) -> Result<Vec<f32>> {
    let name = path.display();
    let file = File::open(path).with_context(|| format!("{name}"))?;
    let mut hint = Hint::new();
    if let Some(extension) = path.extension().and_then(|e| e.to_str()) {
        hint.with_extension(extension);
    }
    let stream = MediaSourceStream::new(Box::new(file), Default::default());
    let mut format = symphonia::default::get_probe()
        .probe(&hint, stream, FormatOptions::default(), MetadataOptions::default())
        .map_err(|e| anyhow!(tr!("Cannot read audio from {name}: {e}", "{name} kann nicht als Ton gelesen werden: {e}")))?;
    let track = format.default_track(TrackType::Audio).ok_or_else(|| anyhow!(tr!("{name} contains no audio", "{name} enthält keinen Ton")))?;
    let track_id = track.id;
    let params = track.codec_params.as_ref().and_then(|p| p.audio()).ok_or_else(|| anyhow!(tr!("{name}: unknown audio format", "{name}: unbekanntes Tonformat")))?;
    let mut decoder = CODECS
        .make_audio_decoder(params, &AudioDecoderOptions::default())
        .map_err(|e| anyhow!(tr!("Cannot read audio from {name}: {e}", "{name} kann nicht als Ton gelesen werden: {e}")))?;
    let (mut mono, mut rate, mut frame): (Vec<f32>, u32, Vec<f32>) = (Vec::new(), 0, Vec::new());
    loop {
        let packet = match format.next_packet() {
            Ok(Some(packet)) => packet,
            Ok(None) => break,
            // A file that was cut off: keep what there is
            Err(Error::IoError(e)) if e.kind() == std::io::ErrorKind::UnexpectedEof => break,
            Err(e) => bail!(tr!("Cannot read audio from {name}: {e}", "{name} kann nicht als Ton gelesen werden: {e}")),
        };
        if packet.track_id != track_id {
            continue;
        }
        match decoder.decode(&packet) {
            Ok(buffer) => {
                let (channels, new_rate) = (buffer.spec().channels().count().max(1), buffer.spec().rate());
                if rate != 0 && rate != new_rate {
                    bail!(tr!("{name}: the sample rate changes within the file", "{name}: Die Abtastrate wechselt innerhalb der Datei"));
                }
                rate = new_rate;
                buffer.copy_to_vec_interleaved(&mut frame);
                mono.extend(frame.chunks_exact(channels).map(|c| c.iter().sum::<f32>() / channels as f32));
            }
            Err(Error::DecodeError(_)) => {} // one damaged packet
            Err(e) => bail!(tr!("Cannot read audio from {name}: {e}", "{name} kann nicht als Ton gelesen werden: {e}")),
        }
    }
    if mono.is_empty() {
        bail!(tr!("{name} contains no audio", "{name} enthält keinen Ton"));
    }
    resample(mono, rate as usize)
}

fn resample(audio: Vec<f32>, rate: usize) -> Result<Vec<f32>> {
    if rate == SAMPLE_RATE {
        return Ok(audio);
    }
    let frames = audio.len();
    let mut resampler = Fft::<f32>::new(rate, SAMPLE_RATE, 4096, 1, FixedSync::Both)?;
    let channels = [audio];
    let input = SequentialSliceOfVecs::new(&channels, 1, frames)?;
    Ok(resampler.process_all(&input, frames, None)?.take_data())
}

/// Stores 16 kHz mono audio as 16-bit FLAC.
pub fn save_flac(path: &Path, audio: &[f32]) -> Result<()> {
    use flacenc::component::BitRepr;
    use flacenc::error::Verify;

    let samples: Vec<i32> = audio.iter().map(|s| (s.clamp(-1.0, 1.0) * 32767.0).round() as i32).collect();
    let config = flacenc::config::Encoder::default().into_verified().map_err(|(_, e)| anyhow!("FLAC: {e}"))?;
    let source = flacenc::source::MemSource::from_samples(&samples, 1, 16, SAMPLE_RATE);
    let mut stream = flacenc::encode_with_fixed_block_size(&config, source, config.block_size).map_err(|e| anyhow!("FLAC: {e:?}"))?;
    // flacenc counts the shorter last block as the smallest one, which the format does not:
    // readers then take the file for one with variable blocks
    stream.stream_info_mut().set_block_sizes(config.block_size, config.block_size).map_err(|e| anyhow!("FLAC: {e:?}"))?;
    let mut sink = flacenc::bitsink::ByteSink::new();
    stream.write(&mut sink).map_err(|e| anyhow!("FLAC: {e:?}"))?;
    std::fs::write(path, sink.as_slice())?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tone(rate: usize, seconds: usize) -> Vec<f32> {
        (0..rate * seconds).map(|i| 0.3 * (i as f32 * 440.0 * std::f32::consts::TAU / rate as f32).sin()).collect()
    }

    #[test]
    fn flac_is_stored_and_read_back() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("audio.flac");
        let audio = tone(SAMPLE_RATE, 2);
        save_flac(&path, &audio).unwrap();
        let back = load(&path).unwrap();
        assert_eq!(back.len(), audio.len());
        assert!(back.iter().zip(&audio).all(|(a, b)| (a - b).abs() < 1e-3));
    }

    #[test]
    fn other_sample_rates_keep_length_and_level() {
        let out = resample(tone(44_100, 3), 44_100).unwrap();
        assert!(out.len().abs_diff(3 * SAMPLE_RATE) <= 2, "{}", out.len());
        let middle = &out[SAMPLE_RATE..2 * SAMPLE_RATE];
        let rms = (middle.iter().map(|s| s * s).sum::<f32>() / middle.len() as f32).sqrt();
        assert!((rms - 0.3 / 2f32.sqrt()).abs() < 1e-3, "{rms}");
        // nothing is shifted in time
        let expected = tone(SAMPLE_RATE, 3);
        assert!(middle.iter().zip(&expected[SAMPLE_RATE..]).all(|(a, b)| (a - b).abs() < 0.01));
    }

    #[test]
    fn opus_is_read_from_ogg_and_webm() {
        for name in ["tone.opus", "tone.webm"] {
            let audio = load(&Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data").join(name)).unwrap();
            assert!(audio.len().abs_diff(SAMPLE_RATE) <= 400, "{name}: {}", audio.len()); // WebM keeps some padding
            let crossings = audio[1600..14_400].windows(2).filter(|w| w[0] < 0.0 && w[1] >= 0.0).count();
            assert!(crossings.abs_diff(352) <= 1, "{name}: {crossings}"); // 440 Hz for 0.8 s
        }
    }

    #[test]
    fn what_is_not_audio_is_an_error() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("notes.mp3");
        std::fs::write(&path, "not audio").unwrap();
        assert!(format!("{:#}", load(&path).unwrap_err()).contains("notes.mp3"));
        assert!(load(&dir.path().join("nothing.mp3")).unwrap_err().to_string().contains("nothing.mp3"));
    }
}
