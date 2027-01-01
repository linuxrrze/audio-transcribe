//! Recording while it is transcribed. Every few seconds a part is written; after a crash the
//! parts are still there. At the end they become one file.

use std::path::{Path, PathBuf};

use anyhow::Result;

use crate::{audio, SAMPLE_RATE};

const PART_S: usize = 10;

pub struct Recorder {
    parts: PathBuf,
    merged: PathBuf,
    count: usize,
    part: Vec<f32>,
    samples: usize,
}

/// The folder of the parts and the file they become; `channel` is empty if there is only one.
pub fn names(channel: &str) -> (String, String) {
    let name = if channel.is_empty() { "audio".to_string() } else { format!("audio-{channel}") };
    let file = format!("{name}.flac");
    (name, file)
}

impl Recorder {
    pub fn new(session: &Path, channel: &str) -> Result<Self> {
        let (parts, merged) = names(channel);
        let parts = session.join(parts);
        std::fs::create_dir(&parts)?;
        Ok(Self { parts, merged: session.join(merged), count: 0, part: Vec::new(), samples: 0 })
    }

    pub fn seconds(&self) -> f64 {
        self.samples as f64 / SAMPLE_RATE as f64
    }

    pub fn write(&mut self, samples: &[f32]) -> Result<()> {
        self.samples += samples.len();
        self.part.extend_from_slice(samples);
        while self.part.len() >= PART_S * SAMPLE_RATE {
            let rest = self.part.split_off(PART_S * SAMPLE_RATE);
            let part = std::mem::replace(&mut self.part, rest);
            self.save(&part)?;
        }
        Ok(())
    }

    fn save(&mut self, part: &[f32]) -> Result<()> {
        let file = self.parts.join(format!("part-{:05}.flac", self.count));
        // A part with this name is complete
        let unfinished = file.with_extension("tmp");
        audio::save_flac(&unfinished, part)?;
        std::fs::rename(unfinished, file)?;
        self.count += 1;
        Ok(())
    }

    /// Joins the parts into one file; returns the recording.
    pub fn finish(mut self) -> Result<Vec<f32>> {
        if !self.part.is_empty() {
            let part = std::mem::take(&mut self.part);
            self.save(&part)?;
        }
        let all = load_parts(&self.parts)?;
        if !all.is_empty() {
            audio::save_flac(&self.merged, &all)?;
        }
        for i in 0..self.count {
            std::fs::remove_file(self.parts.join(format!("part-{i:05}.flac")))?;
        }
        std::fs::remove_dir(&self.parts)?;
        Ok(all)
    }
}

/// If the program gives up, the last seconds are kept, too.
impl Drop for Recorder {
    fn drop(&mut self) {
        let part = std::mem::take(&mut self.part);
        if !part.is_empty() {
            let _ = self.save(&part); // nobody is left to tell
        }
    }
}

/// The parts of a recording that was interrupted, up to one that cannot be read.
pub fn load_parts(folder: &Path) -> Result<Vec<f32>> {
    let mut files: Vec<PathBuf> = std::fs::read_dir(folder)?.flatten().map(|e| e.path()).filter(|p| p.extension().is_some_and(|e| e == "flac")).collect();
    files.sort();
    Ok(files.iter().map_while(|f| audio::load(f).ok()).flatten().collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parts_become_one_recording() {
        let dir = tempfile::tempdir().unwrap();
        let mut r = Recorder::new(dir.path(), "mic").unwrap();
        let sound: Vec<f32> = (0..25 * SAMPLE_RATE).map(|i| 0.3 * (i as f32 * 0.05).sin()).collect();
        sound.chunks(1600).for_each(|c| r.write(c).unwrap());
        // what would be left after a crash
        assert_eq!(load_parts(&dir.path().join("audio-mic")).unwrap().len(), 20 * SAMPLE_RATE);
        drop(r);
        assert_eq!(load_parts(&dir.path().join("audio-mic")).unwrap().len(), 25 * SAMPLE_RATE);
        let mut r = Recorder::new(dir.path(), "system").unwrap();
        sound.chunks(1600).for_each(|c| r.write(c).unwrap());
        let all = r.finish().unwrap();
        assert!(all.len() == sound.len() && all.iter().zip(&sound).all(|(a, b)| (a - b).abs() < 1e-3));
        assert!(!dir.path().join("audio-system").exists());
        assert_eq!(audio::load(&dir.path().join("audio-system.flac")).unwrap().len(), sound.len());
    }
}
