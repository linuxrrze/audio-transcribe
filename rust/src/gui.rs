//! The window: the sessions, their transcripts, and transcribing a file.

use std::cell::RefCell;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use anyhow::{bail, Result};
use slint::{ComponentHandle, ModelRc, VecModel};

use crate::config::Config;
use crate::export::clock;
use crate::identity;
use crate::model::Transcript;
use crate::models;
use crate::pipeline::Stage;
use crate::store;
use crate::voiceprints::Voiceprints;

slint::include_modules!();

/// The window's stages besides those of a transcription.
const DOWNLOADING: i32 = 5;
const LEARNING: i32 = 6;

pub struct App {
    pub window: AppWindow,
    config: Config,
    sessions: RefCell<Vec<PathBuf>>,
    cancel: Arc<AtomicBool>,
}

thread_local! {
    /// For the worker thread's messages, which run on this (the window's) thread.
    static APP: RefCell<std::rc::Weak<App>> = const { RefCell::new(std::rc::Weak::new()) };
}

/// Runs something on the app, from any thread.
fn on_app(action: impl FnOnce(&App) + Send + 'static) {
    // Fails only when the program is ending
    let _ = slint::invoke_from_event_loop(move || {
        if let Some(app) = APP.with(|a| a.borrow().upgrade()) {
            action(&app);
        }
    });
}

pub fn run() -> Result<()> {
    Ok(App::new(Config::load()?)?.window.run()?)
}

impl App {
    pub fn new(config: Config) -> Result<Rc<Self>> {
        let app = Rc::new(Self { window: AppWindow::new()?, config, sessions: RefCell::default(), cancel: Arc::default() });
        APP.with(|a| *a.borrow_mut() = Rc::downgrade(&app));
        let handler = |action: fn(&App)| {
            let app = Rc::downgrade(&app);
            move || {
                if let Some(app) = app.upgrade() {
                    action(&app);
                }
            }
        };
        app.window.on_transcribe_file(handler(App::choose_file));
        app.window.on_download(handler(App::download));
        app.window.on_dismiss_error(handler(|app| app.window.set_error("".into())));
        app.window.on_cancel(handler(|app| {
            app.cancel.store(true, Ordering::Relaxed);
            app.window.set_cancelling(true);
        }));
        let weak = Rc::downgrade(&app);
        app.window.on_select(move |i| {
            if let Some(app) = weak.upgrade() {
                app.show(i as usize);
            }
        });
        app.window.set_may_learn(identity::may_store(&app.config.speakers).is_ok());
        let weak = Rc::downgrade(&app);
        app.window.on_name_speaker(move |id, name, learn| {
            if let Some(app) = weak.upgrade() {
                app.name_speaker(id.into(), name.into(), learn, learn);
            }
        });
        let weak = Rc::downgrade(&app);
        app.window.on_answer(move |id, name, yes| {
            let Some(app) = weak.upgrade() else { return };
            if yes {
                // Known people agreed when their voice was first stored
                app.name_speaker(id.into(), name.into(), app.window.get_may_learn(), false);
            } else if let Some(dir) = app.session() {
                app.edited(identity::decline_suggestion(&dir, &id).err().map(|e| format!("{e:#}")));
            }
        });
        app.refresh()?;
        app.find_missing()?;
        Ok(app)
    }

    fn refresh(&self) -> Result<()> {
        let sessions = store::list(&self.config.sessions_dir()?);
        let rows: Vec<SessionRow> = sessions.iter().map(|dir| row(dir)).collect();
        *self.sessions.borrow_mut() = sessions;
        self.window.set_sessions(ModelRc::new(VecModel::from(rows)));
        Ok(())
    }

    /// Without its models the window offers their download.
    fn find_missing(&self) -> Result<Vec<String>> {
        let missing = models::missing(&self.config, true)?;
        self.window.set_missing(missing.join(", ").into());
        self.window.set_missing_size(models::total_size(&missing).unwrap_or_default().into());
        Ok(missing)
    }

    /// Opens the session at this place in the list.
    pub fn show(&self, index: usize) {
        let Some(dir) = self.sessions.borrow().get(index).cloned() else { return };
        match Transcript::load(&store::transcript_path(&dir)) {
            Ok(transcript) => {
                let w = &self.window;
                w.set_heading(store::title(&transcript, &dir).into());
                let duration = transcript.meta.get("duration_s").and_then(|d| d.as_f64());
                w.set_length(clock(duration.or(transcript.segments.last().map(|s| s.t1)).unwrap_or_default()).into());
                w.set_speakers(ModelRc::new(VecModel::from(speakers(&transcript))));
                w.set_lines(ModelRc::new(VecModel::from(lines(&transcript))));
                w.set_current(index as i32);
            }
            Err(e) => self.window.set_error(format!("{e:#}").into()),
        }
    }

    /// The folder of the session that is open.
    fn session(&self) -> Option<PathBuf> {
        self.sessions.borrow().get(usize::try_from(self.window.get_current()).ok()?).cloned()
    }

    /// Names a speaker of the open session, and learns the voice if `learn`.
    fn name_speaker(&self, id: String, name: String, learn: bool, consent: bool) {
        let Some(dir) = self.session() else { return };
        self.start(&name, LEARNING);
        let config = self.config.clone();
        // May have to listen to the recording again
        std::thread::spawn(move || {
            let learned = || {
                let db = learn.then(|| Voiceprints::open(&config.voiceprints()?)).transpose()?;
                identity::name_speaker(&dir, &id, &name, consent, &config, db.as_ref())
            };
            let problem = match learned() {
                Ok(_) => None,
                Err(e) if learn => Some(match identity::name_speaker(&dir, &id, &name, false, &config, None) {
                    Ok(_) => format!("The speaker has the name, but the voice was not learnt: {e:#}"),
                    Err(e) => format!("{e:#}"),
                }),
                Err(e) => Some(format!("{e:#}")),
            };
            on_app(move |app| {
                app.window.set_running(false);
                app.edited(problem);
            });
        });
    }

    /// Shows the open session again after a change.
    fn edited(&self, problem: Option<String>) {
        if let Ok(index) = usize::try_from(self.window.get_current()) {
            self.show(index);
        }
        if let Some(problem) = problem {
            self.window.set_error(problem.into());
        }
    }

    fn choose_file(&self) {
        let dialog = rfd::AsyncFileDialog::new().set_parent(&self.window.window().window_handle()).pick_file();
        let result = slint::spawn_local(async move {
            if let (Some(file), Some(app)) = (dialog.await, APP.with(|a| a.borrow().upgrade())) {
                app.transcribe(file.path().to_path_buf());
            }
        });
        if let Err(e) = result {
            self.window.set_error(e.to_string().into());
        }
    }

    /// Transcribes a file in the background and opens the new session.
    pub fn transcribe(&self, file: PathBuf) {
        match self.find_missing() {
            Ok(missing) if missing.is_empty() => {}
            Ok(_) => return, // the window says so
            Err(e) => return self.window.set_error(format!("{e:#}").into()),
        }
        self.start(&file.file_name().unwrap_or_default().to_string_lossy(), 0);
        let (cancel, config) = (self.cancel.clone(), self.config.clone());
        std::thread::spawn(move || {
            let result = transcribe(&file, &config, &cancel);
            let cancelled = cancel.load(Ordering::Relaxed);
            on_app(move |app| app.finished(result, cancelled));
        });
    }

    /// Downloads the missing models in the background.
    pub fn download(&self) {
        let names = match self.find_missing() {
            Ok(names) => names,
            Err(e) => return self.window.set_error(format!("{e:#}").into()),
        };
        self.start("", DOWNLOADING);
        let cancel = self.cancel.clone();
        std::thread::spawn(move || {
            let result = download(&names, &cancel);
            let cancelled = cancel.load(Ordering::Relaxed);
            on_app(move |app| {
                app.window.set_running(false);
                if let (Err(e), false) = (result.and(app.find_missing()), cancelled) {
                    app.window.set_error(format!("{e:#}").into());
                }
            });
        });
    }

    /// Shows the progress of something that can be cancelled.
    fn start(&self, what: &str, stage: i32) {
        let w = &self.window;
        w.set_file(what.into());
        w.set_error("".into());
        w.set_stage(stage);
        w.set_share(0.0);
        w.set_cancelling(false);
        w.set_running(true);
        self.cancel.store(false, Ordering::Relaxed);
    }

    fn finished(&self, result: Result<(PathBuf, Option<String>)>, cancelled: bool) {
        self.window.set_running(false);
        let shown = result.and_then(|(dir, warning)| {
            self.refresh()?;
            let index = self.sessions.borrow().iter().position(|s| *s == dir);
            index.into_iter().for_each(|i| self.show(i));
            self.window.set_error(warning.unwrap_or_default().into());
            Ok(())
        });
        if let (Err(e), false) = (shown, cancelled) {
            self.window.set_error(format!("{e:#}").into());
        }
    }
}

fn download(names: &[String], cancel: &AtomicBool) -> Result<()> {
    for name in names {
        let title = name.clone();
        on_app(move |app| {
            app.window.set_file(title.into());
            app.window.set_share(0.0);
        });
        let mut shown = 0;
        models::download(name, &mut |done, size| {
            if cancel.load(Ordering::Relaxed) {
                bail!("cancelled");
            }
            // not for each of the many small pieces
            let share = (done * 500).checked_div(size).unwrap_or(0);
            if share != shown {
                shown = share;
                on_app(move |app| app.window.set_share(share as f32 / 500.0));
            }
            Ok(())
        })?;
    }
    Ok(())
}

fn transcribe(file: &Path, config: &Config, cancel: &AtomicBool) -> Result<(PathBuf, Option<String>)> {
    let mut report = |stage: Stage, share: f64| {
        if cancel.load(Ordering::Relaxed) {
            bail!("cancelled");
        }
        let stage = match stage {
            Stage::Diarize if share == 0.0 => 0,
            Stage::Diarize => 1,
            Stage::Language => 2,
            Stage::Transcribe => 3,
            Stage::Speakers => 4,
        };
        on_app(move |app| {
            app.window.set_stage(stage);
            app.window.set_share(share as f32);
        });
        Ok(())
    };
    let done = store::transcribe(file, config, true, None, &mut report)?;
    let dir = store::save(file, &done, config, config.keep_file_audio)?;
    Ok((dir, done.warning))
}

fn row(dir: &Path) -> SessionRow {
    let name = dir.file_name().unwrap_or_default().to_string_lossy().into_owned();
    // 2027-01-31_142500_name
    let when = match chrono::NaiveDateTime::parse_from_str(name.get(..17).unwrap_or_default(), "%Y-%m-%d_%H%M%S") {
        Ok(time) => time.format("%Y-%m-%d %H:%M").to_string(),
        Err(_) => String::new(),
    };
    let title = if when.is_empty() { name.as_str() } else { name.get(18..).unwrap_or(&name) };
    SessionRow { title: title.into(), when: when.into() }
}

fn number(id: &str) -> i32 {
    id.get(1..).and_then(|n| n.parse().ok()).unwrap_or_default()
}

/// A speaker's name; empty for "Speaker 1", which the window says in its language.
fn name(transcript: &Transcript, id: &str) -> slint::SharedString {
    let label = transcript.speaker_label(id);
    if label == format!("Speaker {}", number(id)) { Default::default() } else { label.into() }
}

fn speakers(transcript: &Transcript) -> Vec<SpeakerRow> {
    let all: f64 = transcript.speakers.iter().map(|s| transcript.seconds_of(&s.id)).sum();
    let row = |s: &crate::model::Speaker| SpeakerRow {
        id: s.id.as_str().into(),
        voice: number(&s.id),
        name: name(transcript, &s.id),
        share: (100.0 * transcript.seconds_of(&s.id) / all.max(1e-9)).round() as i32,
        suggestion: s.suggestion.clone().unwrap_or_default().into(),
    };
    transcript.speakers.iter().map(row).collect()
}

fn lines(transcript: &Transcript) -> Vec<Line> {
    let mut before: Option<&str> = None;
    let line = |segment: &crate::model::Segment, same: bool| {
        let id = segment.speaker_id.as_deref().filter(|_| !same);
        Line {
            time: clock(segment.t0).into(),
            heading: id.is_some(),
            speaker: id.map(|id| name(transcript, id)).unwrap_or_default(),
            voice: id.map(number).unwrap_or_default(),
            text: segment.text().into(),
        }
    };
    transcript
        .segments
        .iter()
        .map(|segment| {
            let speaker = segment.speaker_id.as_deref();
            let same = speaker.is_some() && speaker == before;
            before = speaker;
            line(segment, same)
        })
        .collect()
}
