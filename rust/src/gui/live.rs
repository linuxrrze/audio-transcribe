//! Recording in the window.

use std::cell::{Cell, RefCell};
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::thread::JoinHandle;
use std::time::Duration;

use anyhow::{Context, Result};
use slint::{ComponentHandle, Model, VecModel};

use super::{line, model, on_app, report, speakers, App, Line, LiveState, Names};
use crate::export::clock;
use crate::identity;
use crate::live::capture::{devices, Device, Kind, Meter, Source};
use crate::live::{run, Control, Event, Plan, MICROPHONE, SYSTEM};
use crate::model::Transcript;
use crate::voiceprints::Voiceprints;

#[derive(Default)]
pub(super) struct Live {
    /// The ids of the devices in the lists, after the usual one
    microphones: RefCell<Vec<String>>,
    outputs: RefCell<Vec<String>>,
    /// Shows the levels before the recording, and what its sources are
    meter: RefCell<Option<(Meter, Vec<usize>)>>,
    timer: slint::Timer,
    /// Opening devices takes a moment; only the last choice counts
    opening: Cell<u32>,
    recording: RefCell<Option<Recording>>,
}

struct Recording {
    control: Control,
    thread: Option<JoinHandle<()>>,
    /// What the channels are: 0 microphone, 1 computer
    channels: Vec<usize>,
    transcript: Transcript,
    lines: Rc<VecModel<Line>>,
    /// Speakers the user named: their voices are learnt once the recording is complete
    named: Vec<Named>,
}

#[derive(Clone)]
struct Named {
    speaker: String,
    name: String,
    learn: bool,
    consent: bool,
}

fn empty() -> Transcript {
    Transcript::new(Vec::new(), Vec::new(), Default::default())
}

/// A device's id by its place in the list, where the usual one is first.
fn at(ids: &RefCell<Vec<String>>, place: i32) -> Option<String> {
    ids.borrow().get(usize::try_from(place - 1).ok()?).cloned()
}

/// A level from -60 to 0 dB as 0 to 1.
pub(super) fn share(level: f32) -> f32 {
    (level + 60.0) / 60.0
}

impl App {
    pub fn open_live(&self) {
        let w = &self.window;
        self.pause();
        w.set_live_open(true);
        if w.get_live_state() == LiveState::Setup {
            w.set_live_lines(Default::default());
            w.set_live_speakers(Default::default());
            self.watch_levels(true);
        }
    }

    /// Another part of the window is shown. A recording goes on.
    pub(super) fn close_live(&self) {
        self.window.set_live_open(false);
        self.stop_watching();
    }

    pub(super) fn stop_watching(&self) {
        self.live.timer.stop();
        self.live.opening.set(self.live.opening.get() + 1);
        *self.live.meter.borrow_mut() = None;
        self.window.set_levels(model([0.0, 0.0]));
        self.window.set_level_problems(model(["".into(), "".into()]));
    }

    pub(super) fn chosen_microphone(&self) -> Source {
        Source::Microphone(at(&self.live.microphones, self.window.get_microphone()))
    }

    /// Chooses a device that is in the lists.
    pub(super) fn choose_device(&self, device: &Device) {
        let w = &self.window;
        let place = |ids: &RefCell<Vec<String>>| ids.borrow().iter().position(|id| *id == device.id).map_or(0, |i| i as i32 + 1);
        let (mine, other) = if device.kind == Kind::Microphone {
            w.set_microphone(place(&self.live.microphones));
            (0, 1)
        } else {
            w.set_output(place(&self.live.outputs));
            (1, 0)
        };
        if w.get_live_source() == other {
            w.set_live_source(2);
        } else if w.get_live_source() != 2 {
            w.set_live_source(mine);
        }
    }

    /// The chosen source, or sources, and what they are.
    fn sources(&self) -> Vec<(usize, Source)> {
        let w = &self.window;
        let microphone = (0, self.chosen_microphone());
        let output = (1, Source::output(at(&self.live.outputs, w.get_output())));
        match w.get_live_source() {
            0 => vec![microphone],
            1 => vec![output],
            _ => vec![microphone, output],
        }
    }

    /// Shows how loud the chosen sources are, after `refresh` also which devices there are.
    pub(super) fn watch_levels(&self, refresh: bool) {
        if self.window.get_live_state() != LiveState::Setup {
            return;
        }
        self.stop_watching();
        let (opening, sources) = (self.live.opening.get(), self.sources());
        std::thread::spawn(move || {
            let found = refresh.then(devices);
            let (which, sources): (Vec<_>, Vec<_>) = sources.into_iter().unzip();
            let meter = Meter::start(&sources);
            on_app(move |app| {
                if let Some(found) = found {
                    app.offer_devices(&found);
                }
                if app.live.opening.get() != opening || !app.window.get_live_open() {
                    return;
                }
                *app.live.meter.borrow_mut() = Some((meter, which));
                app.live.timer.start(slint::TimerMode::Repeated, Duration::from_millis(100), || {
                    if let Some(app) = super::APP.with(|a| a.borrow().upgrade()) {
                        app.show_levels();
                    }
                });
            });
        });
    }

    fn show_levels(&self) {
        if let Some((meter, which)) = &mut *self.live.meter.borrow_mut() {
            for (i, reading) in which.iter().zip(meter.read()) {
                self.window.get_levels().set_row_data(*i, share(reading.level));
                self.window.get_level_problems().set_row_data(*i, reading.problem.clone().unwrap_or_default().into());
            }
        }
    }

    /// Fills the lists; what was chosen stays chosen if it is still there.
    pub(super) fn offer_devices(&self, found: &[Device]) {
        let w = &self.window;
        let names = w.global::<Names>();
        let offer = |kinds: &[Kind], ids: &RefCell<Vec<String>>, usual: slint::SharedString, chosen: i32| {
            let those: Vec<&Device> = found.iter().filter(|d| kinds.contains(&d.kind)).collect();
            let before = usize::try_from(chosen - 1).ok().and_then(|i| ids.borrow().get(i).cloned());
            let place = before.and_then(|id| those.iter().position(|d| d.id == id)).map_or(0, |i| i as i32 + 1);
            *ids.borrow_mut() = those.iter().map(|d| d.id.clone()).collect();
            let name = |d: &&Device| if d.kind == Kind::App { names.invoke_app(d.name.as_str().into()) } else { d.name.as_str().into() };
            (model(std::iter::once(usual).chain(those.iter().map(name))), place)
        };
        let (rows, place) = offer(&[Kind::Microphone], &self.live.microphones, names.get_usual_microphone(), w.get_microphone());
        w.set_microphones(rows);
        w.set_microphone(place);
        let (rows, place) = offer(&[Kind::Output, Kind::App], &self.live.outputs, names.get_usual_output(), w.get_output());
        w.set_outputs(rows);
        w.set_output(place);
    }

    pub(super) fn start_live(&self) {
        let count = usize::try_from(self.window.get_live_count()).ok().filter(|n| *n > 0);
        self.record(self.sources(), count);
    }

    /// Records what the sources give: 0 is the microphone, 1 the computer.
    pub fn record(&self, sources: Vec<(usize, Source)>, speakers: Option<usize>) {
        match self.find_missing() {
            Ok(missing) if missing.is_empty() => {}
            Ok(_) => return, // the window says so
            Err(e) => return self.fail(&e),
        }
        let w = &self.window;
        self.stop_watching(); // some devices can only be opened once
        self.start(&w.global::<Names>().get_recording(), 0);
        let channels: Vec<usize> = sources.iter().map(|s| s.0).collect();
        let named = |(i, source): (usize, Source)| ([MICROPHONE, SYSTEM][i].to_string(), source);
        let title = w.global::<Names>().get_recording().to_string();
        let plan = Plan { sources: sources.into_iter().map(named).collect(), mix: w.get_live_mix(), title, speakers, diarize: true };
        let (control, inbox) = Control::new();
        let lines = Rc::new(VecModel::default());
        w.set_live_lines(lines.clone().into());
        w.set_live_speakers(Default::default());
        w.set_live_partials(model(channels.iter().map(|_| "".into())));
        w.set_live_clock(clock(0.0).into());
        w.set_live_stopping(false);
        w.set_live_state(LiveState::Loading);
        w.set_live_open(true);
        let (config, for_thread, cancel) = (self.config.borrow().clone(), control.clone(), self.cancel.clone());
        let thread = std::thread::spawn(move || {
            let started = std::time::Instant::now();
            let report = |event| match event {
                Event::Progress(stage, share) => {
                    if report(stage, share, &cancel).is_err() {
                        for_thread.cancel();
                    }
                    on_app(|app| app.window.set_live_stopping(true)); // also if the sources ended
                }
                event => {
                    let seconds = started.elapsed().as_secs_f64();
                    on_app(move |app| app.heard(event, seconds));
                }
            };
            let result = run(&plan, &config, &for_thread, inbox, report);
            on_app(move |app| app.recorded(result));
        });
        *self.live.recording.borrow_mut() = Some(Recording { control, thread: Some(thread), channels, transcript: empty(), lines, named: Vec::new() });
    }

    fn heard(&self, event: Event, seconds: f64) {
        let (w, mut recording) = (&self.window, self.live.recording.borrow_mut());
        let Some(r) = recording.as_mut() else { return };
        match event {
            Event::Running(_) => w.set_live_state(LiveState::Recording),
            Event::Partial(channel, settled, pending) => w.get_live_partials().set_row_data(channel, format!("{settled} {pending}").trim().into()),
            Event::Level(channel, level) => {
                w.get_levels().set_row_data(r.channels.get(channel).copied().unwrap_or(0), share(level));
                if !w.get_live_stopping() {
                    w.set_live_clock(clock(seconds).into());
                }
            }
            Event::Line(segment) => {
                let all = &mut r.transcript.segments;
                let place = all.iter().rposition(|s| s.t0 <= segment.t0).map_or(0, |i| i + 1);
                all.insert(place, segment);
                r.lines.insert(place, line(&r.transcript, place, r.channels.len() > 1));
                r.show(place + 1); // may need its speaker now, or no more
            }
            Event::Removed(id) => {
                if let Some(i) = r.transcript.segments.iter().position(|s| s.id == id) {
                    r.transcript.segments.remove(i);
                    r.lines.remove(i);
                    r.show(i);
                }
            }
            Event::Speaker(speaker) => {
                match r.transcript.speakers.iter_mut().find(|s| s.id == speaker.id) {
                    Some(old) => *old = speaker,
                    None => r.transcript.speakers.push(speaker),
                }
                (0..r.lines.row_count()).for_each(|i| r.show(i));
                w.set_live_speakers(model(speakers(&r.transcript)));
            }
            Event::Warning(text) => w.set_error(text.into()),
            Event::Progress(..) => {}
        }
    }

    pub(super) fn stop_live(&self) {
        if let Some(r) = self.live.recording.borrow().as_ref() {
            r.control.stop();
            self.window.set_live_stopping(true);
        }
    }

    /// The speaker has the name at once; the voice is learnt at the end.
    pub(super) fn name_live(&self, speaker: String, name: String, learn: bool, consent: bool) {
        if let Some(r) = self.live.recording.borrow_mut().as_mut() {
            r.control.name(&speaker, &name);
            r.named.retain(|n| n.speaker != speaker);
            r.named.push(Named { speaker, name, learn, consent });
        }
    }

    pub(super) fn decline_live(&self, speaker: &str) {
        self.live.recording.borrow().iter().for_each(|r| r.control.decline(speaker));
    }

    /// The session is complete, also the transcription after the recording.
    fn recorded(&self, result: Result<PathBuf>) {
        let w = &self.window;
        let Some(recording) = self.live.recording.borrow_mut().take() else { return };
        w.set_live_state(LiveState::Setup);
        w.set_live_stopping(false);
        w.set_live_partials(Default::default());
        let warning = Some(w.get_error().to_string()).filter(|e| !e.is_empty());
        let learn: Vec<Named> = recording.named.into_iter().filter(|n| n.learn).collect();
        match result {
            Ok(dir) if !learn.is_empty() => {
                self.start("", super::LEARNING);
                let config = self.config.borrow().clone();
                std::thread::spawn(move || {
                    let learn_all = || {
                        let db = Voiceprints::of(&config)?;
                        let one = |n: &Named| identity::name_speaker(&dir, &n.speaker, &n.name, n.consent, &config, Some(&db)).with_context(|| tr!("The voice of {} was not learnt", "Die Stimme von {} wurde nicht gelernt", n.name));
                        Ok(learn.iter().filter_map(|n| one(n).err()).map(|e| format!("{e:#}")).collect::<Vec<_>>())
                    };
                    let problems = learn_all().unwrap_or_else(|e: anyhow::Error| vec![format!("{e:#}")]);
                    let text = warning.into_iter().chain(problems).collect::<Vec<_>>().join("\n");
                    on_app(move |app| app.finished(Ok((dir, Some(text))), false));
                });
            }
            result => {
                let failed = result.is_err();
                self.finished(result.map(|dir| (dir, warning)), false);
                if failed {
                    self.watch_levels(false);
                }
            }
        }
    }

    /// The window is closed: the recording ends, and its live transcript stays.
    pub fn end_live(&self) {
        let thread = self.live.recording.borrow_mut().as_mut().and_then(|r| {
            r.control.cancel();
            r.thread.take()
        });
        if let Some(thread) = thread {
            let _ = thread.join(); // it has reported its problems
        }
    }

    /// For trying the window without devices.
    pub fn record_file(&self, file: &Path) {
        self.record(vec![(0, Source::File { path: file.into(), fast: false })], None);
    }
}

impl Recording {
    /// Shows a line again.
    fn show(&self, i: usize) {
        if i < self.lines.row_count() {
            let now = line(&self.transcript, i, self.channels.len() > 1);
            if self.lines.row_data(i).as_ref() != Some(&now) {
                self.lines.set_row_data(i, now);
            }
        }
    }
}
