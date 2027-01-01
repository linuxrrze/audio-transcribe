//! Live transcription: record, write down what is said while it is said, and tell the
//! speakers apart; then transcribe the recording again with all at hand.
//!
//! With microphone and computer sound as two channels, each has its own recording and
//! streamer. The speakers are common, and echoes in the microphone are left out.

pub mod capture;
mod echo;
pub mod pulse;
mod recorder;
mod streamer;
mod tap;
mod tracker;

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{channel, Receiver, RecvTimeoutError, Sender};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{bail, ensure, Result};
use serde_json::json;

use self::capture::{Capture, MixDown, Sound, Source};
use self::recorder::Recorder;
use self::streamer::{LiveWhisper, Output, Recognizer, Streamer};
use self::tracker::{Bandwidth, Tracker};
use crate::align;
use crate::asr::Whisper;
use crate::config::Config;
use crate::diarize::Embedder;
use crate::identity::{Exemplar, Exemplars, Kind, Recogniser};
use crate::model::{Segment, Speaker, Transcript, Word};
use crate::pipeline::{vocabulary, Engines, Stage};
use crate::store::{self, Transcribed};
use crate::vocabulary::Vocabulary;
use crate::{slice, SAMPLE_RATE};

pub use self::echo::{suppress as suppress_echo, MICROPHONE};
pub(crate) use self::recorder::{load_parts, names as recording_names};

pub const SYSTEM: &str = "system";
const MIN_VOICE_S: f64 = 0.3; // less has no voice
const SAVE_EVERY: Duration = Duration::from_secs(5);
/// Enough to recognise somebody; comparing all of a long meeting again and again is slow
const VOICES_PER_SPEAKER: usize = 40;

/// What to record.
#[derive(Clone, Debug)]
pub struct Plan {
    /// Channels and their sources
    pub sources: Vec<(String, Source)>,
    /// All sources as one channel: less work, but echoes stay
    pub mix: bool,
    pub title: String,
    /// The number of speakers, if it is known
    pub speakers: Option<usize>,
    pub diarize: bool,
}

impl Plan {
    fn channels(&self) -> Vec<String> {
        if self.mix && self.sources.len() > 1 { vec!["mix".into()] } else { self.sources.iter().map(|s| s.0.clone()).collect() }
    }
}

pub enum Event {
    /// The models are loaded; what came meanwhile is not lost
    Running(PathBuf),
    /// The current utterance of a channel: what is settled, and what may still change
    Partial(usize, String, String),
    Line(Segment),
    /// The line with this id was an echo
    Removed(String),
    /// Someone new, or recognised
    Speaker(Speaker),
    /// How loud a channel is (dB)
    Level(usize, f32),
    Warning(String),
    /// After the recording
    Progress(Stage, f64),
}

enum Message {
    Sound(usize, Sound),
    Name(String, String),
    Decline(String),
}

/// Controls a live transcription from other threads.
#[derive(Clone)]
pub struct Control {
    messages: Sender<Message>,
    stop: Arc<AtomicBool>,
    cancel: Arc<AtomicBool>,
}

pub struct Inbox(Receiver<Message>);

impl Control {
    pub fn new() -> (Self, Inbox) {
        let (messages, inbox) = channel();
        (Self { messages, stop: Arc::default(), cancel: Arc::default() }, Inbox(inbox))
    }

    /// Ends the recording.
    pub fn stop(&self) {
        self.stop.store(true, Ordering::SeqCst);
    }

    /// Ends the recording, and the transcription after it: the live transcript stays.
    pub fn cancel(&self) {
        self.cancel.store(true, Ordering::SeqCst);
        self.stop();
    }

    pub fn is_stopped(&self) -> bool {
        self.stop.load(Ordering::SeqCst)
    }

    /// Names a speaker.
    pub fn name(&self, speaker: &str, name: &str) {
        let _ = self.messages.send(Message::Name(speaker.into(), name.into())); // fails once it has ended
    }

    /// The speaker is not the one who was suggested.
    pub fn decline(&self, speaker: &str) {
        let _ = self.messages.send(Message::Decline(speaker.into()));
    }
}

/// Records and transcribes until `control` stops it or the sources end. Returns the session's
/// folder.
pub fn run(plan: &Plan, config: &Config, control: &Control, inbox: Inbox, mut report: impl FnMut(Event)) -> Result<PathBuf> {
    let Inbox(inbox) = inbox;
    ensure!(!plan.sources.is_empty(), tr!("There is nothing to record", "Es gibt nichts aufzunehmen"));
    ensure!(!config.asr.languages.is_empty(), tr!("asr.languages is empty", "asr.languages ist leer"));
    // The sound is kept while the models load
    let mut captures = Vec::new();
    for (i, (_, source)) in plan.sources.iter().enumerate() {
        let messages = control.messages.clone();
        captures.push(Capture::start(source, move |sound| messages.send(Message::Sound(i, sound)).is_ok())?);
    }
    let vocabulary = vocabulary(config);
    let (whisper, voices) = std::thread::scope(|scope| {
        let voices = scope.spawn(|| plan.diarize.then(|| Voices::new(config, plan.speakers)).transpose());
        (Whisper::new(&config.asr, vocabulary.hints()), voices.join().expect("loading the speaker model"))
    });
    let mut asr = LiveWhisper { whisper: whisper?, beam_size: config.live.beam_size };
    let dir = store::new_dir(&config.sessions_dir()?, &plan.title)?;
    let mut session = Session::new(&dir, plan, config, vocabulary, voices?)?;
    if let Some(warning) = session.voices.as_mut().and_then(|v| v.warning.take()) {
        report(Event::Warning(warning));
    }
    report(Event::Running(dir.clone()));

    let mut mixer = (plan.sources.len() > 1 && session.channels.len() == 1).then(|| MixDown::new(plan.sources.len()));
    // A file played as fast as possible is there at once: a second of it at a time
    let fast = plan.sources.iter().any(|s| matches!(s.1, Source::File { fast: true, .. }));
    let at_once = if fast { 10 } else { usize::MAX };
    let mut running = plan.sources.len();
    let mut problems = Vec::new();
    while running > 0 {
        let stopping = control.is_stopped();
        if stopping {
            captures.clear();
            if fast {
                break;
            }
        }
        let first = match inbox.recv_timeout(Duration::from_millis(if stopping { 0 } else { 100 })) {
            Ok(message) => message,
            Err(RecvTimeoutError::Timeout) if !stopping => continue,
            Err(_) => break,
        };
        // All that has come meanwhile, so that a slow computer does not fall behind
        for message in std::iter::once(first).chain(inbox.try_iter()).take(at_once) {
            match message {
                Message::Sound(i, Sound::Samples(samples)) => match &mut mixer {
                    Some(mixer) => session.hear(0, &mixer.push(i, &samples), &mut report)?,
                    None => session.hear(i, &samples, &mut report)?,
                },
                Message::Sound(i, Sound::Ended(problem)) => {
                    running -= 1;
                    if let Some(problem) = problem {
                        let text = format!("{}: {problem}", plan.sources[i].1);
                        report(Event::Warning(text.clone()));
                        problems.push(text);
                    }
                }
                Message::Name(id, name) => session.name(&id, &name, &mut report),
                Message::Decline(id) => session.decline(&id, &mut report),
            }
        }
        session.update(&mut asr, &mut report)?;
    }
    drop(captures);
    if let Some(mut mixer) = mixer {
        session.hear(0, &mixer.finish(), &mut report)?;
    }
    let live = session.finish(&mut asr, &mut report)?;
    if live.recording.iter().all(|c| c.1.is_empty()) {
        // Nothing but what this made: no recording, an empty transcript
        std::fs::remove_file(dir.join(store::LIVE_TRANSCRIPT))?;
        std::fs::remove_dir(&dir)?;
        bail!(tr!("Nothing was recorded. {}", "Nichts wurde aufgenommen. {}", problems.join(" ")));
    }
    // Names that were given at the last moment
    let mut transcript = live.transcript;
    for message in inbox.try_iter() {
        if let Message::Name(id, name) = message {
            confirm(&mut transcript, &id, &name);
        }
    }
    complete(&dir, transcript, live.recording, asr.whisper, live.embedder, plan, config, control, &mut report)?;
    Ok(dir)
}

/// Transcribes the recording again, recognises the speakers, and stores the session.
#[allow(clippy::too_many_arguments)]
fn complete(
    dir: &Path, live: Transcript, recording: Vec<(String, Vec<f32>)>, mut whisper: Whisper, embedder: Option<Embedder>, plan: &Plan, config: &Config,
    control: &Control, report: &mut impl FnMut(Event),
) -> Result<()> {
    let mut done = Transcribed::new(live);
    if config.live.refine && plan.diarize {
        let again = || {
            let model = &config.live.refine_model;
            let mut better = config.clone();
            if !model.is_empty() && *model != config.asr.model {
                better.asr.model = model.clone();
                whisper = Whisper::new(&better.asr, vocabulary(config).hints())?;
            } else {
                whisper.end_live()?;
            }
            let mut progress = |stage, share| {
                ensure!(!control.cancel.load(Ordering::SeqCst), "cancelled");
                report(Event::Progress(stage, share));
                Ok(())
            };
            progress(Stage::Diarize, 0.0)?;
            let mut engines = Engines::with(whisper, &better, true)?;
            // How many there are on all channels tells nothing about each of several
            let speakers = plan.speakers.filter(|_| recording.len() == 1);
            store::again(&mut engines, &recording, &done.transcript, &better, speakers, &mut progress)
        };
        match again() {
            Ok(transcript) => done.transcript = transcript,
            Err(_) if control.cancel.load(Ordering::SeqCst) => {}
            Err(e) => report(Event::Warning(format!("{:#}", e.context(tr!("The recording was not transcribed again", "Die Aufnahme wurde nicht noch einmal transkribiert"))))),
        }
    }
    if let Some(embedder) = embedder {
        if let Err(e) = store::recognise(&mut |clip| embedder.embed(clip), &recording, config, &mut done) {
            report(Event::Warning(format!("{e:#}")));
        }
    }
    store::write(dir, &done, config)
}

/// The speakers' voices during the recording.
struct Voices {
    embedder: Embedder,
    tracker: Tracker,
    known: Option<Recogniser>,
    heard: Exemplars,
    declined: Vec<(String, String)>,
    warning: Option<String>,
}

impl Voices {
    fn new(config: &Config, speakers: Option<usize>) -> Result<Self> {
        let s = &config.speakers;
        let (known, warning) = match Recogniser::new(config) {
            Ok(known) => (known, None),
            Err(e) => (None, Some(format!("{:#}", e.context(tr!("Known people will not be recognised", "Bekannte Personen werden nicht erkannt"))))),
        };
        Ok(Self {
            embedder: Embedder::new(s)?,
            tracker: Tracker::new(s.live_threshold, s.live_threshold_narrowband, speakers),
            known,
            heard: Exemplars { model: s.embedding_model.clone(), items: Vec::new() },
            declined: Vec::new(),
            warning,
        })
    }

    /// The speaker of a sentence.
    fn speaker(&mut self, segment: &Segment, audio: &[f32], narrowband: bool) -> Result<String> {
        let seconds = segment.t1 - segment.t0;
        let voice = (audio.len() as f64 >= MIN_VOICE_S * SAMPLE_RATE as f64).then(|| self.embedder.embed(audio)).transpose()?;
        let speaker = self.tracker.assign(voice.as_deref(), seconds, narrowband);
        if let Some(vector) = voice {
            let kind = if narrowband { Kind::Narrowband } else { Kind::Wideband };
            self.heard.items.push(Exemplar { speaker: speaker.clone(), vector, seconds, segment: segment.id.clone(), kind });
            let own = self.heard.items.iter().filter(|e| e.speaker == speaker).count();
            if own > VOICES_PER_SPEAKER {
                let oldest = self.heard.items.iter().position(|e| e.speaker == speaker);
                oldest.into_iter().for_each(|i| drop(self.heard.items.remove(i)));
            }
        }
        Ok(speaker)
    }

    /// Names the speakers whose voices are known; returns whose name is new.
    fn recognise(&self, transcript: &mut Transcript) -> Vec<Speaker> {
        let Some(known) = &self.known else { return Vec::new() };
        let before = transcript.speakers.clone();
        known.label(transcript, &self.heard);
        for (id, name) in &self.declined {
            transcript.speakers.iter_mut().filter(|s| s.id == *id && s.suggestion.as_ref() == Some(name)).for_each(|s| s.suggestion = None);
        }
        let shown = |s: &Speaker| (s.label.clone(), s.suggestion.clone());
        transcript.speakers.iter().zip(before).filter(|(now, before)| shown(now) != shown(before)).map(|(now, _)| now.clone()).collect()
    }
}

struct Channel {
    name: String,
    streamer: Streamer,
    recorder: Recorder,
    bandwidth: Bandwidth,
    fresh: bool,
}

/// A recording in progress.
struct Session {
    dir: PathBuf,
    channels: Vec<Channel>,
    vocabulary: Vocabulary,
    voices: Option<Voices>,
    transcript: Transcript,
    echoes: usize,
    saved: Instant,
}

struct Recorded {
    transcript: Transcript,
    recording: Vec<(String, Vec<f32>)>,
    embedder: Option<Embedder>,
}

fn confirm(transcript: &mut Transcript, id: &str, name: &str) -> Option<Speaker> {
    let speaker = transcript.speakers.iter_mut().find(|s| s.id == id)?;
    (speaker.label, speaker.confirmed, speaker.suggestion, speaker.person_id) = (name.trim().into(), true, None, None);
    Some(speaker.clone())
}

impl Session {
    fn new(dir: &Path, plan: &Plan, config: &Config, vocabulary: Vocabulary, voices: Option<Voices>) -> Result<Self> {
        let names = plan.channels();
        let source = plan.sources.iter().map(|s| s.1.to_string()).collect::<Vec<_>>().join("+");
        let meta = json!({
            "title": plan.title,
            "source": source,
            "asr_engine": Whisper::NAME,
            "asr_model": config.asr.model,
            "languages": config.asr.languages,
            "channels": names,
        });
        let channel = |name: &String| {
            Ok(Channel {
                streamer: Streamer::new(name, &config.asr.languages, &config.live),
                recorder: Recorder::new(dir, if names.len() > 1 { name } else { "" })?,
                bandwidth: Bandwidth::default(),
                fresh: false,
                name: name.clone(),
            })
        };
        let channels = names.iter().map(channel).collect::<Result<_>>()?;
        let meta = meta.as_object().cloned().unwrap_or_default();
        Ok(Self { dir: dir.into(), channels, vocabulary, voices, transcript: Transcript::new(Vec::new(), Vec::new(), meta), echoes: 0, saved: Instant::now() })
    }

    fn hear(&mut self, channel: usize, samples: &[f32], report: &mut impl FnMut(Event)) -> Result<()> {
        if !samples.is_empty() {
            let c = &mut self.channels[channel];
            c.recorder.write(samples)?;
            c.streamer.feed(samples);
            c.fresh = true;
            report(Event::Level(channel, capture::level(&samples[samples.len().saturating_sub(SAMPLE_RATE / 10)..])));
        }
        Ok(())
    }

    fn update(&mut self, asr: &mut dyn Recognizer, report: &mut impl FnMut(Event)) -> Result<()> {
        for i in 0..self.channels.len() {
            if std::mem::take(&mut self.channels[i].fresh) {
                let output = self.channels[i].streamer.update(asr)?;
                self.take(i, output, report)?;
            }
        }
        if self.saved.elapsed() >= SAVE_EVERY {
            self.save()?;
        }
        Ok(())
    }

    fn save(&mut self) -> Result<()> {
        self.saved = Instant::now();
        self.transcript.save(&self.dir.join(store::LIVE_TRANSCRIPT))
    }

    fn take(&mut self, channel: usize, output: Vec<Output>, report: &mut impl FnMut(Event)) -> Result<()> {
        for output in output {
            match output {
                Output::Partial(settled, pending) => report(Event::Partial(channel, settled, pending)),
                Output::Segment(segment, audio) => self.add(channel, segment, &audio, report)?,
            }
        }
        Ok(())
    }

    fn add(&mut self, channel: usize, mut segment: Segment, audio: &[f32], report: &mut impl FnMut(Event)) -> Result<()> {
        segment.words = self.vocabulary.correct(segment.words);
        let start = segment.t0;
        let (several, microphone) = (self.channels.len() > 1, segment.channel_id == MICROPHONE);
        // People answer each other without a pause: each sentence may be someone else's, or
        // an echo
        let parts = if several || self.voices.is_some() { sentences(segment, audio) } else { vec![(segment, audio)] };
        for (mut segment, audio) in parts {
            if several && microphone && echo::is_echo(&segment.words, &self.transcript.segments) {
                self.echoes += 1;
                continue;
            }
            let Some(voices) = &mut self.voices else {
                self.transcript.segments.push(segment.clone());
                report(Event::Line(segment));
                continue;
            };
            let narrowband = self.channels[channel].bandwidth.is_narrowband(audio);
            let id = voices.speaker(&segment, audio, narrowband)?;
            segment.words.iter_mut().for_each(|w| w.speaker_id = Some(id.clone()));
            segment.speaker_id = Some(id.clone());
            if !self.transcript.speakers.iter().any(|s| s.id == id) {
                let label = format!("Speaker {}", id.trim_start_matches('S'));
                let speaker = Speaker { id, label, person_id: None, confirmed: false, suggestion: None, score: None };
                self.transcript.speakers.push(speaker.clone());
                report(Event::Speaker(speaker));
            }
            self.transcript.segments.push(segment.clone());
            report(Event::Line(segment));
            voices.recognise(&mut self.transcript).into_iter().for_each(|s| report(Event::Speaker(s)));
        }
        if several && !microphone {
            self.withdraw_echoes(start - 1.0, report);
        }
        Ok(())
    }

    /// What the computer played may be known only after the microphone's line: then that one
    /// goes.
    fn withdraw_echoes(&mut self, since: f64, report: &mut impl FnMut(Event)) {
        let near = |s: &Segment| s.channel_id == MICROPHONE && s.t1 > since;
        let all = &self.transcript.segments;
        let echoes: Vec<String> = all.iter().filter(|s| near(s) && echo::is_echo(&s.words, all)).map(|s| s.id.clone()).collect();
        self.transcript.segments.retain(|s| !echoes.contains(&s.id));
        self.echoes += echoes.len();
        echoes.into_iter().for_each(|id| report(Event::Removed(id)));
    }

    fn name(&mut self, id: &str, name: &str, report: &mut impl FnMut(Event)) {
        confirm(&mut self.transcript, id, name).into_iter().for_each(|s| report(Event::Speaker(s)));
    }

    fn decline(&mut self, id: &str, report: &mut impl FnMut(Event)) {
        let Some(speaker) = self.transcript.speakers.iter_mut().find(|s| s.id == id) else { return };
        if let (Some(name), Some(voices)) = (speaker.suggestion.take(), &mut self.voices) {
            voices.declined.push((id.into(), name));
        }
        report(Event::Speaker(speaker.clone()));
    }

    fn finish(mut self, asr: &mut dyn Recognizer, report: &mut impl FnMut(Event)) -> Result<Recorded> {
        for i in 0..self.channels.len() {
            let output = self.channels[i].streamer.finish(asr)?;
            self.take(i, output, report)?;
        }
        let duration = self.channels.iter().map(|c| c.recorder.seconds()).fold(0.0, f64::max);
        let t = &mut self.transcript;
        // The channels finish their lines independently
        t.segments.sort_by(|a, b| a.t0.total_cmp(&b.t0));
        t.speakers.retain(|s| t.segments.iter().any(|segment| segment.speaker_id.as_ref() == Some(&s.id)));
        t.meta.insert("duration_s".into(), json!((duration * 1000.0).round() / 1000.0));
        let several = self.channels.len() > 1;
        if several {
            t.meta.insert("echo_segments_dropped".into(), json!(self.echoes));
        }
        self.save()?;
        let recording = self.channels.into_iter().map(|c| Ok((if several { c.name } else { String::new() }, c.recorder.finish()?)));
        Ok(Recorded { recording: recording.collect::<Result<_>>()?, transcript: self.transcript, embedder: self.voices.map(|v| v.embedder) })
    }
}

/// Splits a segment after each sentence, between the words. The first part keeps the id.
fn sentences(segment: Segment, audio: &[f32]) -> Vec<(Segment, &[f32])> {
    let groups = align::sentences(&segment.words);
    let mut cuts = vec![segment.t0];
    cuts.extend(groups.windows(2).map(|g| (g[0][g[0].len() - 1].t1 + g[1][0].t0) / 2.0));
    cuts.push(segment.t1);
    let part = |(i, words): (usize, Vec<Word>)| {
        let (t0, t1) = (cuts[i], cuts[i + 1]);
        let id = if i == 0 { segment.id.clone() } else { format!("{}.{i}", segment.id) };
        (Segment { t0, t1, words, id, ..segment.clone() }, slice(audio, t0 - segment.t0, t1 - segment.t0))
    };
    groups.into_iter().enumerate().map(part).collect()
}

#[cfg(test)]
mod tests {
    use super::streamer::tests::{sound, Tones};
    use super::*;
    use crate::align::tests::word;
    use crate::align::words_to_segments;

    #[test]
    fn a_segment_is_split_into_sentences() {
        let words = [word(" Ready?", 1.0, 1.5), word(" Yes,", 1.7, 2.0), word(" sure.", 2.0, 2.5), word(" Good", 2.7, 3.0)];
        let mut segment = words_to_segments(words, Some("en")).remove(0);
        segment.id = "mic-1".into();
        let audio = vec![0.0; 2 * SAMPLE_RATE];
        let parts = sentences(segment, &audio);
        let found: Vec<_> = parts.iter().map(|(s, a)| (s.id.as_str(), s.text(), (a.len() as f64 / 1600.0).round())).collect();
        assert_eq!(found, [("mic-1", "Ready?".into(), 6.0), ("mic-1.1", "Yes, sure.".into(), 10.0), ("mic-1.2", "Good".into(), 4.0)]);
    }

    fn plan(channels: &[&str]) -> Plan {
        Plan { sources: channels.iter().map(|c| (c.to_string(), Source::Microphone(None))).collect(), mix: false, title: "Test".into(), speakers: None, diarize: false }
    }

    #[test]
    fn a_session_is_recorded_and_written_down() {
        let dir = tempfile::tempdir().unwrap();
        let mut config = Config::default();
        config.asr.languages = vec!["en".into()];
        let mut asr = Tones { decodes: 0, languages: Vec::new() };
        let vocabulary = Vocabulary { terms: Vec::new(), corrections: [("en0".to_string(), "Hello".to_string())].into() };
        let mut s = Session::new(dir.path(), &plan(&["mic", "system"]), &config, vocabulary, None).unwrap();
        let mut events = Vec::new();
        let mut report = |e| events.push(e);
        // The computer plays something at 1 s, which the microphone repeats, and someone says
        // something else at 4 s
        let channels = [sound(&[(0.0, 1.0), (0.3, 1.0), (0.0, 2.0), (0.3, 2.0), (0.0, 1.0)]), sound(&[(0.0, 1.0), (0.3, 1.0), (0.0, 5.0)])];
        for i in 0..70 {
            for (c, audio) in channels.iter().enumerate() {
                s.hear(c, audio.get(i * 1600..(i + 1) * 1600).unwrap_or_default(), &mut report).unwrap();
            }
            s.update(&mut asr, &mut report).unwrap();
        }
        let done = s.finish(&mut asr, &mut report).unwrap();
        let lines: Vec<_> = done.transcript.segments.iter().map(|s| (s.channel_id.as_str(), s.text())).collect();
        assert_eq!(lines, [("system", "Hello en1".into()), ("mic", "Hello en1 en2 en3".into())]);
        assert_eq!(done.transcript.meta["echo_segments_dropped"], json!(1));
        assert!(events.iter().any(|e| matches!(e, Event::Partial(0, _, pending) if !pending.is_empty())));
        assert_eq!(done.recording.iter().map(|r| (r.0.as_str(), r.1.len())).collect::<Vec<_>>(), [("mic", 7 * SAMPLE_RATE), ("system", 7 * SAMPLE_RATE)]);
        for file in ["audio-mic.flac", "audio-system.flac", store::LIVE_TRANSCRIPT] {
            assert!(dir.path().join(file).is_file(), "{file}");
        }
        // as after a crash before the final transcript
        assert_eq!(store::info(dir.path()).unwrap().title, "Test");
    }
}
