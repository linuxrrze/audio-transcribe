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
use crate::model::Transcript;
use crate::pipeline::Stage;
use crate::store;

slint::include_modules!();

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
        app.refresh()?;
        Ok(app)
    }

    fn refresh(&self) -> Result<()> {
        let sessions = store::list(&self.config.sessions_dir()?);
        let rows: Vec<SessionRow> = sessions.iter().map(|dir| row(dir)).collect();
        *self.sessions.borrow_mut() = sessions;
        self.window.set_sessions(ModelRc::new(VecModel::from(rows)));
        Ok(())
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
                w.set_speakers(transcript.speakers.len() as i32);
                w.set_lines(ModelRc::new(VecModel::from(lines(&transcript))));
                w.set_current(index as i32);
            }
            Err(e) => self.window.set_error(format!("{e:#}").into()),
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
        let w = &self.window;
        w.set_file(file.file_name().unwrap_or_default().to_string_lossy().as_ref().into());
        w.set_error("".into());
        w.set_stage(0);
        w.set_share(0.0);
        w.set_cancelling(false);
        w.set_running(true);
        self.cancel.store(false, Ordering::Relaxed);
        let (cancel, config) = (self.cancel.clone(), self.config.clone());
        std::thread::spawn(move || {
            let result = transcribe(&file, &config, &cancel);
            let cancelled = cancel.load(Ordering::Relaxed);
            on_app(move |app| app.finished(result, cancelled));
        });
    }

    fn finished(&self, result: Result<PathBuf>, cancelled: bool) {
        self.window.set_running(false);
        let shown = result.and_then(|dir| {
            self.refresh()?;
            let index = self.sessions.borrow().iter().position(|s| *s == dir);
            index.into_iter().for_each(|i| self.show(i));
            Ok(())
        });
        if let (Err(e), false) = (shown, cancelled) {
            self.window.set_error(format!("{e:#}").into());
        }
    }
}

fn transcribe(file: &Path, config: &Config, cancel: &AtomicBool) -> Result<PathBuf> {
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
    let (samples, transcript) = store::transcribe(file, config, true, None, &mut report)?;
    store::save(file, &samples, &transcript, config, config.keep_file_audio)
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

fn lines(transcript: &Transcript) -> Vec<Line> {
    let mut before: Option<&str> = None;
    let line = |segment: &crate::model::Segment, same: bool| {
        let id = segment.speaker_id.as_deref().filter(|_| !same);
        Line {
            time: clock(segment.t0).into(),
            speaker: id.map(|id| transcript.speaker_label(id)).unwrap_or_default().into(),
            voice: id.and_then(|id| id.get(1..)?.parse().ok()).unwrap_or_default(),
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
