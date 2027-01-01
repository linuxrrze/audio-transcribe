//! Where live audio comes from. Every source sends 16 kHz mono from a thread of its own.
//!
//! - Linux: `parec` records the microphone, what an output plays, or a single application
//!   (PulseAudio and PipeWire). Without it there is only the microphone, by ALSA.
//! - Windows and macOS: cpal records microphones, and outputs as well.

use std::collections::VecDeque;
use std::io::Read;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{anyhow, bail, ensure, Context, Result};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{FromSample, Sample, SampleFormat, SizedSample, StreamConfig};
use rubato::audioadapter_buffers::direct::SequentialSliceOfVecs;
use rubato::{Fft, FixedSync, Resampler};

use super::pulse;
use crate::{audio, SAMPLE_RATE};

/// A tenth of a second
const FRAME: usize = SAMPLE_RATE / 10;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Source {
    /// A device by its id or name, or the usual one
    Microphone(Option<String>),
    /// What an output device plays
    Output(Option<String>),
    /// What one application plays (name or process id)
    App(String),
    /// A file at the speed of a recording, for trying things out
    File(PathBuf),
}

/// `app:<name or process id>` stands for an application instead of an output device.
pub const APP: &str = "app:";

impl Source {
    pub fn output(device: Option<String>) -> Self {
        match device.as_deref().and_then(|d| d.strip_prefix(APP)) {
            Some(app) => Self::App(app.trim().into()),
            None => Self::Output(device),
        }
    }
}

impl std::fmt::Display for Source {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let device = |d: &Option<String>| d.clone().unwrap_or_else(|| "default".into());
        match self {
            Self::Microphone(d) => write!(f, "mic:{}", device(d)),
            Self::Output(d) => write!(f, "system:{}", device(d)),
            Self::App(app) => write!(f, "{APP}{app}"),
            Self::File(path) => write!(f, "{}", path.display()),
        }
    }
}

pub enum Sound {
    Samples(Vec<f32>),
    /// Nothing more comes; with the reason if that is a problem
    Ended(Option<String>),
}

type Send2 = Box<dyn FnMut(Sound) -> bool + Send>;

/// A running source. It stops when this is dropped.
pub struct Capture {
    stopped: Arc<AtomicBool>,
    processes: Arc<Mutex<Vec<Child>>>,
    _stream: Option<cpal::Stream>,
}

impl Drop for Capture {
    fn drop(&mut self) {
        self.stopped.store(true, Ordering::SeqCst);
        for child in self.processes.lock().unwrap_or_else(|e| e.into_inner()).iter_mut() {
            let _ = child.kill(); // fails if it has ended
            let _ = child.wait();
        }
    }
}

impl Capture {
    /// `send` returns whether anybody still listens.
    pub fn start(source: &Source, send: impl FnMut(Sound) -> bool + Send + 'static) -> Result<Self> {
        let mut capture = Self { stopped: Arc::default(), processes: Arc::default(), _stream: None };
        let send: Send2 = Box::new(send);
        let pulse = cfg!(target_os = "linux") && pulse::available();
        match source {
            Source::File(path) => capture.play(audio::load(path)?, send),
            Source::Microphone(device) if pulse => capture.parec(pulse::device(device.as_deref().unwrap_or("@DEFAULT_SOURCE@")), send)?,
            Source::Output(device) if pulse => capture.parec(pulse::device(&device.as_ref().map_or("@DEFAULT_MONITOR@".into(), |d| pulse::monitor(d))), send)?,
            Source::App(app) if pulse => {
                ensure!(!app.is_empty(), "Which application? app:<name or process id>");
                capture.application(app.clone(), send);
            }
            Source::App(_) => bail!("A single application can only be recorded on Linux so far, with pactl and parec (pulseaudio-utils)"),
            Source::Output(_) if cfg!(target_os = "linux") => bail!("Recording what the computer plays needs pactl and parec (pulseaudio-utils; PipeWire has the server for it)"),
            Source::Microphone(device) => {
                let device = find(device.as_deref(), true)?;
                let config = device.default_input_config().context("The microphone cannot be used")?;
                capture._stream = Some(stream(&device, &config, send)?);
            }
            Source::Output(device) => {
                // Nothing comes while nothing plays: silence has to be put in between
                let device = find(device.as_deref(), false)?;
                let config = device.default_output_config().context("The output cannot be recorded")?;
                let mixer = Arc::new(Mutex::new(Vec::from([("output".to_string(), Waiting::default())])));
                let (into, failed) = (mixer.clone(), Arc::new(Mutex::new(None)));
                let problem = failed.clone();
                let receive = move |sound| {
                    match sound {
                        Sound::Samples(samples) => lock(&into)[0].1.push(samples),
                        Sound::Ended(reason) => *lock(&problem) = reason,
                    }
                    true
                };
                capture._stream = Some(stream(&device, &config, Box::new(receive))?);
                capture.pace(mixer, failed, send);
            }
        }
        Ok(capture)
    }

    fn play(&self, audio: Vec<f32>, mut send: Send2) {
        let stopped = self.stopped.clone();
        std::thread::spawn(move || {
            let start = Instant::now();
            for (i, part) in audio.chunks(FRAME).enumerate() {
                std::thread::sleep((start + Duration::from_millis(100 * (i as u64 + 1))).saturating_duration_since(Instant::now()));
                if stopped.load(Ordering::SeqCst) || !send(Sound::Samples(part.to_vec())) {
                    return;
                }
            }
            send(Sound::Ended(None));
        });
    }

    fn parec(&self, what: String, send: Send2) -> Result<()> {
        record(&what, &self.stopped, &self.processes, send)
    }

    /// Sends what is waiting, ten times a second, and silence if nothing is.
    fn pace(&self, mixer: Arc<Mutex<Mixed>>, failed: Arc<Mutex<Option<String>>>, mut send: Send2) {
        let stopped = self.stopped.clone();
        std::thread::spawn(move || {
            let start = Instant::now();
            for i in 1.. {
                std::thread::sleep((start + Duration::from_millis(100 * i)).saturating_duration_since(Instant::now()));
                if let Some(reason) = lock(&failed).take() {
                    send(Sound::Ended(Some(reason)));
                    return;
                }
                if stopped.load(Ordering::SeqCst) || !send(Sound::Samples(mix(&mut lock(&mixer)))) {
                    return;
                }
            }
        });
    }

    /// The application may not play yet, pause, or start again: looks for it every second.
    fn application(&self, app: String, send: Send2) {
        let mixer: Arc<Mutex<Mixed>> = Arc::default();
        self.pace(mixer.clone(), Arc::default(), send);
        let (stopped, processes) = (self.stopped.clone(), self.processes.clone());
        std::thread::spawn(move || {
            let mut retry: Vec<(String, Instant)> = Vec::new();
            while !stopped.load(Ordering::SeqCst) {
                lock(&processes).retain_mut(|p| !matches!(p.try_wait(), Ok(Some(_))));
                retry.retain(|r| r.1 > Instant::now());
                for stream in pulse::streams_of(&app, &pulse::streams()) {
                    let key = stream.index.to_string();
                    if retry.iter().any(|r| r.0 == key) || lock(&mixer).iter().any(|m| m.0 == key) {
                        continue;
                    }
                    lock(&mixer).push((key.clone(), Waiting::default()));
                    let (into, name) = (mixer.clone(), key.clone());
                    let receive = move |sound| {
                        if let Some(own) = lock(&into).iter_mut().find(|m| m.0 == name) {
                            match sound {
                                Sound::Samples(samples) => own.1.push(samples),
                                Sound::Ended(_) => own.1.ended = true,
                            }
                        }
                        true
                    };
                    if record(&format!("--monitor-stream={key}"), &stopped, &processes, Box::new(receive)).is_err() {
                        lock(&mixer).retain(|m| m.0 != key);
                    }
                    // Not again at once if it ends: it may be gone in a moment
                    retry.push((key, Instant::now() + Duration::from_secs(3)));
                }
                for _ in 0..10 {
                    if !stopped.load(Ordering::SeqCst) {
                        std::thread::sleep(Duration::from_millis(100));
                    }
                }
            }
        });
    }
}

fn lock<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

/// Runs parec; `what` is its argument for what to record.
fn record(what: &str, stopped: &Arc<AtomicBool>, processes: &Mutex<Vec<Child>>, mut send: Send2) -> Result<()> {
    let mut command = Command::new("parec");
    command.args([what, "--format=float32le", "--channels=1", "--raw", "--latency-msec=100"]).arg(format!("--rate={SAMPLE_RATE}"));
    // Ctrl+C is for this program, which then stops the recording
    #[cfg(unix)]
    std::os::unix::process::CommandExt::process_group(&mut command, 0);
    let mut child = command.stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().context("parec")?;
    let (mut out, mut errors) = (child.stdout.take().context("parec")?, child.stderr.take().context("parec")?);
    {
        let mut processes = lock(processes);
        if stopped.load(Ordering::SeqCst) {
            let _ = child.kill();
        }
        processes.push(child);
    }
    let stopped = stopped.clone();
    std::thread::spawn(move || {
        let problem = std::thread::spawn(move || {
            let mut text = Vec::new();
            let _ = errors.by_ref().take(10_000).read_to_end(&mut text);
            let _ = std::io::copy(&mut errors, &mut std::io::sink());
            String::from_utf8_lossy(&text).trim().to_string()
        });
        let mut bytes = vec![0; FRAME * 4];
        let mut filled = 0;
        loop {
            match out.read(&mut bytes[filled..]) {
                Ok(0) | Err(_) => break,
                Ok(n) => filled += n,
            }
            if filled == bytes.len() {
                let samples = bytes.as_chunks().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
                if stopped.load(Ordering::SeqCst) || !send(Sound::Samples(samples)) {
                    return;
                }
                filled = 0;
            }
        }
        let problem = problem.join().unwrap_or_default();
        if !stopped.load(Ordering::SeqCst) {
            send(Sound::Ended(Some(if problem.is_empty() { "The recording has ended by itself".into() } else { problem })));
        }
    });
    Ok(())
}

// --- Several streams as one ----------------------------------------------------------------

/// Audio that came and was not passed on yet. It is held back a little at first, so that a
/// stream that comes in bursts has no gaps.
#[derive(Default)]
struct Waiting {
    samples: VecDeque<f32>,
    flowing: bool,
    ended: bool,
}

type Mixed = Vec<(String, Waiting)>;

impl Waiting {
    fn push(&mut self, samples: Vec<f32>) {
        self.samples.extend(samples);
        let late = self.samples.len().saturating_sub(SAMPLE_RATE);
        self.samples.drain(..late);
    }

    fn take(&mut self, out: &mut [f32]) {
        self.flowing |= self.samples.len() >= 2 * FRAME || self.ended;
        if self.flowing {
            let n = out.len().min(self.samples.len());
            out.iter_mut().zip(self.samples.drain(..n)).for_each(|(o, s)| *o += s);
            self.flowing = n == out.len();
        }
    }
}

fn mix(streams: &mut Mixed) -> Vec<f32> {
    let mut out = vec![0.0; FRAME];
    streams.iter_mut().for_each(|s| s.1.take(&mut out));
    streams.retain(|s| !s.1.ended || !s.1.samples.is_empty());
    out
}

/// Adds up the channels, each a tenth of a second at a time. One that falls behind is silent.
pub struct MixDown(Vec<VecDeque<f32>>);

impl MixDown {
    pub fn new(channels: usize) -> Self {
        Self(vec![VecDeque::new(); channels])
    }

    pub fn push(&mut self, channel: usize, samples: &[f32]) -> Vec<f32> {
        const MAX_LAG: usize = 3 * FRAME;
        self.0[channel].extend(samples);
        let most = self.0.iter().map(VecDeque::len).max().unwrap_or(0);
        let least = self.0.iter().map(VecDeque::len).min().unwrap_or(0);
        let ready = least.max(most.saturating_sub(MAX_LAG)) / FRAME * FRAME;
        self.take(ready)
    }

    /// What is left at the end.
    pub fn finish(&mut self) -> Vec<f32> {
        self.take(self.0.iter().map(VecDeque::len).max().unwrap_or(0))
    }

    fn take(&mut self, n: usize) -> Vec<f32> {
        let mut out = vec![0.0; n];
        for channel in &mut self.0 {
            let n = n.min(channel.len());
            out.iter_mut().zip(channel.drain(..n)).for_each(|(o, s)| *o += s);
        }
        out.iter_mut().for_each(|s| *s = s.clamp(-1.0, 1.0));
        out
    }
}

// --- cpal ----------------------------------------------------------------------------------

fn name(device: &cpal::Device) -> String {
    device.description().map(|d| d.name().to_string()).unwrap_or_default()
}

fn find(wanted: Option<&str>, input: bool) -> Result<cpal::Device> {
    let host = cpal::default_host();
    let Some(wanted) = wanted else {
        let device = if input { host.default_input_device() } else { host.default_output_device() };
        return device.ok_or_else(|| if input { anyhow!("There is no microphone") } else { anyhow!("There is no sound output") });
    };
    let all: Vec<cpal::Device> = if input { host.input_devices()?.collect() } else { host.output_devices()?.collect() };
    let names: Vec<String> = all.iter().map(name).collect();
    let index = choose(wanted, &names)?;
    all.into_iter().nth(index).context("The device is gone")
}

/// The device with this name, or the only one whose name contains it.
pub(super) fn choose(wanted: &str, names: &[String]) -> Result<usize> {
    if let Some(i) = names.iter().position(|n| n == wanted) {
        return Ok(i);
    }
    let low = wanted.to_lowercase();
    let found: Vec<usize> = (0..names.len()).filter(|i| names[*i].to_lowercase().contains(&low)).collect();
    match found[..] {
        [i] => Ok(i),
        _ => bail!("There is no single device {wanted:?}, but: {}", names.join(", ")),
    }
}

fn stream(device: &cpal::Device, config: &cpal::SupportedStreamConfig, send: Send2) -> Result<cpal::Stream> {
    let rate = config.sample_rate() as usize;
    let (raw, blocks) = channel();
    let plain: StreamConfig = (*config).into();
    let stream = match config.sample_format() {
        SampleFormat::F32 => listen::<f32>(device, plain, raw),
        SampleFormat::I16 => listen::<i16>(device, plain, raw),
        SampleFormat::U16 => listen::<u16>(device, plain, raw),
        SampleFormat::I32 => listen::<i32>(device, plain, raw),
        SampleFormat::U8 => listen::<u8>(device, plain, raw),
        other => bail!("The sound input has an unknown format ({other})"),
    }?;
    let resampler = Stream16k::new(rate)?;
    std::thread::spawn(move || resample(blocks, resampler, send));
    stream.play()?;
    Ok(stream)
}

fn listen<T: SizedSample>(device: &cpal::Device, config: StreamConfig, raw: Sender<Sound>) -> Result<cpal::Stream>
where
    f32: FromSample<T>,
{
    let (channels, failed) = (config.channels.max(1) as usize, raw.clone());
    let heard = move |data: &[T], _: &cpal::InputCallbackInfo| {
        let mono = data.chunks_exact(channels).map(|c| c.iter().map(|s| f32::from_sample(*s)).sum::<f32>() / channels as f32);
        let _ = raw.send(Sound::Samples(mono.collect()));
    };
    let problem = move |e: cpal::Error| {
        use cpal::ErrorKind::{DeviceChanged, RealtimeDenied, Xrun};
        if !matches!(e.kind(), DeviceChanged | RealtimeDenied | Xrun) {
            let _ = failed.send(Sound::Ended(Some(e.to_string())));
        }
    };
    Ok(device.build_input_stream(config, heard, problem, None)?)
}

fn resample(blocks: Receiver<Sound>, mut resampler: Stream16k, mut send: Send2) {
    // Ends when the stream is dropped
    for sound in blocks {
        let (sound, ended) = match sound {
            Sound::Samples(samples) => match resampler.process(&samples) {
                Ok(samples) => (Sound::Samples(samples), false),
                Err(e) => (Sound::Ended(Some(format!("{e:#}"))), true),
            },
            end => (end, true),
        };
        if !send(sound) || ended {
            return;
        }
    }
}

/// Resamples a stream piece by piece.
struct Stream16k {
    resampler: Option<Fft<f32>>,
    waiting: Vec<f32>,
}

impl Stream16k {
    fn new(rate: usize) -> Result<Self> {
        let resampler = (rate != SAMPLE_RATE).then(|| Fft::new(rate, SAMPLE_RATE, 1024, 1, FixedSync::Both)).transpose()?;
        Ok(Self { resampler, waiting: Vec::new() })
    }

    fn process(&mut self, samples: &[f32]) -> Result<Vec<f32>> {
        let Some(resampler) = &mut self.resampler else { return Ok(samples.to_vec()) };
        self.waiting.extend_from_slice(samples);
        let mut out = Vec::new();
        while self.waiting.len() >= resampler.input_frames_next() {
            let n = resampler.input_frames_next();
            let block = [self.waiting.drain(..n).collect::<Vec<f32>>()];
            out.extend(resampler.process(&SequentialSliceOfVecs::new(&block, 1, n)?, None)?.take_data());
        }
        Ok(out)
    }
}

// --- What there is ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Microphone,
    Output,
    App,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Device {
    pub kind: Kind,
    /// What `Source` takes
    pub id: String,
    pub name: String,
    /// The usual device; for an application: it plays now
    pub active: bool,
}

/// The microphones, outputs, and applications that play something.
pub fn devices() -> Vec<Device> {
    if cfg!(target_os = "linux") && pulse::available() {
        return pulse::devices();
    }
    let host = cpal::default_host();
    let of = |kind: Kind, all: Vec<cpal::Device>, usual: Option<cpal::Device>| {
        let usual = usual.map(|d| name(&d));
        all.iter().map(name).map(move |n| Device { kind, active: usual.as_ref() == Some(&n), id: n.clone(), name: n }).collect::<Vec<_>>()
    };
    let mut found = of(Kind::Microphone, host.input_devices().map(Iterator::collect).unwrap_or_default(), host.default_input_device());
    if !cfg!(target_os = "linux") {
        found.extend(of(Kind::Output, host.output_devices().map(Iterator::collect).unwrap_or_default(), host.default_output_device()));
    }
    found
}

/// How loud it is in dB, from -60 (nothing) to 0.
pub fn level(samples: &[f32]) -> f32 {
    let power = samples.iter().map(|s| s * s).sum::<f32>() / samples.len().max(1) as f32;
    (10.0 * power.max(1e-12).log10()).clamp(-60.0, 0.0)
}

/// Shows how loud sources are without recording them.
pub struct Meter {
    /// The last level, or why there is none
    levels: Vec<std::result::Result<f32, String>>,
    heard: Receiver<(usize, Sound)>,
    _captures: Vec<Capture>,
}

impl Meter {
    pub fn start(sources: &[Source]) -> Self {
        let (send, heard) = channel();
        let (mut levels, mut captures) = (Vec::new(), Vec::new());
        for (i, source) in sources.iter().enumerate() {
            let send = send.clone();
            match Capture::start(source, move |sound| send.send((i, sound)).is_ok()) {
                Ok(capture) => {
                    captures.push(capture);
                    levels.push(Ok(-60.0));
                }
                Err(e) => levels.push(Err(format!("{e:#}"))),
            }
        }
        Self { levels, heard, _captures: captures }
    }

    pub fn levels(&mut self) -> &[std::result::Result<f32, String>] {
        for (i, sound) in self.heard.try_iter() {
            self.levels[i] = match sound {
                Sound::Samples(samples) => Ok(level(&samples)),
                Sound::Ended(reason) => Err(reason.unwrap_or_default()),
            };
        }
        &self.levels
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_stream_is_resampled_without_gaps() {
        for rate in [48_000, 44_100, 16_000] {
            let tone = |rate: usize, n: usize| -> Vec<f32> { (0..n).map(|i| 0.5 * (i as f32 * 300.0 * std::f32::consts::TAU / rate as f32).sin()).collect() };
            let mut s = Stream16k::new(rate).unwrap();
            let out: Vec<f32> = tone(rate, 2 * rate).chunks(441).flat_map(|c| s.process(c).unwrap()).collect();
            assert!(out.len().abs_diff(2 * SAMPLE_RATE) < SAMPLE_RATE / 10, "{}", out.len());
            // a tone follows from its last two samples: a gap would show
            let k = 2.0 * (300.0 * std::f32::consts::TAU / SAMPLE_RATE as f32).cos();
            let middle = &out[SAMPLE_RATE / 2..out.len() - 1000];
            assert!(middle.windows(3).all(|w| (w[2] - (k * w[1] - w[0])).abs() < 2e-3), "{rate}");
        }
    }

    #[test]
    fn streams_wait_a_little_and_then_flow() {
        let mut streams: Mixed = vec![("1".into(), Waiting::default()), ("2".into(), Waiting::default())];
        streams[0].1.push(vec![0.25; FRAME]);
        assert!(mix(&mut streams).iter().all(|s| *s == 0.0)); // still waiting
        streams[0].1.push(vec![0.25; FRAME]);
        streams[1].1.push(vec![0.5; 3 * FRAME]);
        assert!(mix(&mut streams).iter().all(|s| *s == 0.75));
        streams[0].1.ended = true;
        mix(&mut streams);
        assert_eq!(streams.len(), 1); // played to its end
    }

    #[test]
    fn channels_are_added_up() {
        let mut m = MixDown::new(2);
        assert!(m.push(0, &[0.25; FRAME]).is_empty());
        assert_eq!(m.push(1, &[0.5; FRAME]), vec![0.75; FRAME]);
        // the second one is silent from now on
        let out: Vec<f32> = (0..10).flat_map(|_| m.push(0, &[0.25; FRAME])).collect();
        assert_eq!(out, vec![0.25; 7 * FRAME]);
        assert_eq!(m.finish().len(), 3 * FRAME);
    }

    #[test]
    fn devices_are_found_by_a_part_of_their_name() {
        let names = ["USB Microphone", "Webcam", "USB Headset"].map(String::from);
        assert_eq!(choose("webcam", &names).unwrap(), 1);
        assert_eq!(choose("USB Headset", &names).unwrap(), 2);
        assert!(choose("usb", &names).is_err() && choose("nothing", &names).is_err());
    }

    #[test]
    fn levels_are_in_decibels() {
        assert_eq!((level(&[]), level(&[0.0; 10]), level(&[1.0; 10])), (-60.0, -60.0, 0.0));
        assert!((level(&[0.1, -0.1]) + 20.0).abs() < 1e-3);
    }

    #[test]
    fn applications_have_a_prefix() {
        assert_eq!(Source::output(Some("app: Firefox".into())), Source::App("Firefox".into()));
        assert_eq!(Source::output(None), Source::Output(None));
    }
}
