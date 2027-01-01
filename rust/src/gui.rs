//! The window: the sessions, their transcripts, and transcribing a file.

use std::cell::{Cell, RefCell};
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use anyhow::{bail, ensure, Result};
use slint::{ComponentHandle, Model, ModelRc, VecModel};

use crate::audio;
use crate::config::Config;
use crate::editing;
use crate::export::{clock, Format};
use crate::identity::{self, Kind};
use crate::lang;
use crate::live::{MICROPHONE, SYSTEM};
use crate::model::Transcript;
use crate::models;
use crate::pipeline::{self, Stage};
use crate::player::{Player, Recording};
use crate::setup::{self, Profile, PROFILES};
use crate::store;
use crate::vocabulary::Vocabulary;
use crate::voiceprints::Voiceprints;

mod devices;
mod live;

slint::include_modules!();

/// The window's stages besides those of a transcription.
const DOWNLOADING: i32 = 5;
const LEARNING: i32 = 6;

pub struct App {
    pub window: AppWindow,
    config: RefCell<Config>,
    sessions: RefCell<Vec<PathBuf>>,
    cancel: Arc<AtomicBool>,
    /// When the lines are said
    spans: RefCell<Vec<(f64, f64)>>,
    /// The line that was last clicked on, and the one that is edited
    clicked: Cell<usize>,
    edited_line: RefCell<String>,
    /// The file that waits for the number of speakers
    pending: RefCell<Option<PathBuf>>,
    /// Of the open session, once it was played
    player: RefCell<Option<Player>>,
    clock: slint::Timer,
    /// What was open when the window was to be closed
    before_quit: Cell<Dialog>,
    live: live::Live,
    check: devices::Check,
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

/// `smoke_test`: only for a moment, with settings of its own.
pub fn run(smoke_test: bool) -> Result<()> {
    let app = App::new(if smoke_test { Config::default() } else { Config::load()? })?;
    if smoke_test {
        slint::Timer::single_shot(std::time::Duration::from_secs(1), || drop(slint::quit_event_loop()));
    }
    app.window.run()?;
    if smoke_test {
        println!("smoke test ok");
    }
    app.end_live();
    Ok(())
}

fn set_language(language: &str) {
    lang::set(language);
    // Fails only for languages that are not there
    let _ = slint::select_bundled_translation(if lang::german() { "de" } else { "en" });
}

fn model<T: Clone + 'static>(rows: impl IntoIterator<Item = T>) -> ModelRc<T> {
    ModelRc::new(VecModel::from_iter(rows))
}

impl App {
    pub fn new(config: Config) -> Result<Rc<Self>> {
        // The name of its .desktop file, by which Wayland finds the icon: not worth failing for
        let _ = slint::BackendSelector::new().select();
        let _ = slint::set_xdg_app_id("transcribe");
        let window = AppWindow::new()?;
        set_language(&config.ui.language);
        let first = config.file.as_ref().is_some_and(|f| !f.exists());
        let app = Rc::new(Self {
            window,
            config: RefCell::new(config),
            sessions: RefCell::default(),
            cancel: Arc::default(),
            spans: RefCell::default(),
            clicked: Cell::default(),
            edited_line: RefCell::default(),
            pending: RefCell::default(),
            player: RefCell::default(),
            clock: slint::Timer::default(),
            before_quit: Cell::new(Dialog::None),
            live: live::Live::default(),
            check: devices::Check::default(),
        });
        APP.with(|a| *a.borrow_mut() = Rc::downgrade(&app));
        app.connect();
        app.window.set_version(env!("CARGO_PKG_VERSION").into());
        app.settings_changed()?;
        if first {
            app.open_setup();
        }
        Ok(app)
    }

    fn connect(self: &Rc<Self>) {
        let w = &self.window;
        // Calls a method with what the window passes
        macro_rules! on {
            ($event:ident, |$app:ident $(, $arg:ident)*| $action:expr) => {{
                let weak = Rc::downgrade(self);
                w.$event(move |$($arg),*| {
                    if let Some($app) = weak.upgrade() {
                        $action;
                    }
                });
            }};
        }
        on!(on_transcribe_file, |app| app.choose_file());
        on!(on_download, |app| app.download());
        on!(on_refresh_sessions, |app| app.reload().err().iter().for_each(|e| app.fail(e)));
        on!(on_quit, |app| app.quit());
        on!(on_stay, |app| app.window.set_dialog(app.before_quit.get()));
        let weak = Rc::downgrade(self);
        w.window().on_close_requested(move || match weak.upgrade() {
            Some(app) if !app.may_close() => slint::CloseRequestResponse::KeepWindowShown,
            _ => slint::CloseRequestResponse::HideWindow,
        });
        w.on_count_vocabulary(|text| {
            let vocabulary = Vocabulary::parse(&text);
            let (words, fitting) = vocabulary.hint_words();
            VocabularyCount { terms: vocabulary.terms.len() as i32, corrections: vocabulary.corrections.len() as i32, words: words.len() as i32, fitting: fitting as i32 }
        });
        on!(on_import_vocabulary, |app| app.ask(app.file_dialog().pick_file(), |app, file| app.import_vocabulary(&file)));
        on!(on_export_vocabulary, |app| {
            let dialog = app.file_dialog().set_file_name("vocabulary.txt").add_filter("txt", &["txt"]);
            app.ask(dialog.save_file(), |app, file| app.export_vocabulary(&file));
        });
        on!(on_set_up, |app| app.open_setup());
        on!(on_dismiss_error, |app| app.window.set_error("".into()));
        on!(on_cancel, |app| {
            app.cancel.store(true, Ordering::Relaxed);
            app.window.set_cancelling(true);
        });
        on!(on_select, |app, i| {
            app.close_live();
            app.show(i as usize);
        });
        on!(on_open_live, |app| app.open_live());
        on!(on_start_live, |app| app.start_live());
        on!(on_stop_live, |app| app.stop_live());
        on!(on_refresh_devices, |app| app.watch_levels(true));
        on!(on_changed_source, |app| app.watch_levels(false));
        on!(on_name_live, |app, id, name, learn| app.name_live(id.into(), name.into(), learn, learn));
        on!(on_answer_live, |app, id, name, yes| {
            if yes {
                app.name_live(id.into(), name.into(), app.window.get_may_learn(), false);
            } else {
                app.decline_live(&id);
            }
        });
        on!(on_name_speaker, |app, id, name, learn| app.name_speaker(id.into(), name.into(), learn, learn));
        on!(on_answer, |app, id, name, yes| {
            if yes {
                // Known people agreed when their voice was first stored
                app.name_speaker(id.into(), name.into(), app.window.get_may_learn(), false);
            } else if let Some(dir) = app.session() {
                app.edited(identity::decline_suggestion(&dir, &id).err());
            }
        });
        on!(on_open_join, |app, i| app.open_join(i));
        on!(on_join, |app, other| app.join(other));
        on!(on_select_line, |app, i, add, range| app.select_line(i as usize, add, range));
        on!(on_clear_selection, |app| app.mark_lines(|_, _| false));
        on!(on_assign, |app, speaker, name| app.assign(speaker as usize, &name));
        on!(on_open_line, |app, i| app.open_line(i));
        on!(on_set_text, |app, text| {
            let line = app.edited_line.borrow().clone();
            app.edit(|t| editing::set_text(t, &line, &text));
        });
        on!(on_open_again, |app| app.open_again());
        on!(on_start_transcription, |app, n| {
            let speakers = usize::try_from(n).ok().filter(|n| *n > 0);
            let file = app.pending.borrow_mut().take();
            match file {
                Some(file) => app.transcribe(file, speakers),
                None => app.transcribe_again(speakers),
            }
        });
        on!(on_export, |app, format| app.choose_export(&format));
        on!(on_play, |app| app.play());
        on!(on_play_from, |app, i| app.play_from(i as usize));
        on!(on_seek, |app, seconds| app.seek(f64::from(seconds)));
        on!(on_open_people, |app| {
            app.window.set_person(-1);
            app.window.set_people_notice("".into());
            app.window.set_dialog(Dialog::People);
            app.people(|_| Ok(()));
        });
        on!(on_rename_person, |app, id, name| app.people(|db| db.rename(id.into(), &name)));
        on!(on_merge_people, |app, keep, drop| app.people(|db| db.merge(keep.into(), drop.into())));
        on!(on_set_consent, |app, id, given| app.people(|db| db.set_consent(id.into(), given)));
        on!(on_delete_person, |app, id| app.people(|db| db.delete(id.into())));
        on!(on_add_person, |app, name, consent| {
            app.people(|db| db.add_person(&name, consent).map(drop));
            let place = app.window.get_people().iter().position(|p| p.name.trim() == name.trim());
            place.into_iter().for_each(|i| app.window.set_person(i as i32));
        });
        on!(on_learn_from_file, |app, name| {
            app.ask(app.file_dialog().pick_file(), move |app, file| {
                let source = file.to_string_lossy().into_owned();
                app.learn(name.into(), source, move || audio::load(&file));
            });
        });
        on!(on_open_microphone, |app| app.open_microphone());
        on!(on_listen, |app| app.listen());
        on!(on_stop_listening, |app| app.stop_listening());
        on!(on_open_person, |app| {
            app.window.set_dialog(Dialog::Person);
            app.people(|_| Ok(()));
        });
        on!(on_save_notes, |app, id, notes| {
            app.people(|db| db.set_notes(id.into(), &notes));
            if app.window.get_dialog_error() == "" {
                app.window.set_dialog(Dialog::People);
            }
        });
        on!(on_forget_voiceprint, |app, id| app.people(|db| db.forget(id.into())));
        on!(on_import_people, |app| {
            app.ask(app.file_dialog().add_filter("json", &["json"]).pick_file(), |app, file| app.import_people(&file));
        });
        on!(on_export_people, |app, name| {
            let dialog = app.file_dialog().set_file_name("voiceprints.json").add_filter("json", &["json"]);
            app.ask(dialog.save_file(), move |app, file| app.export_people(&file, &name));
        });
        on!(on_check_devices, |app| app.check_devices());
        on!(on_stop_checking, |app| app.stop_checking());
        on!(on_use_device, |app, i| app.use_device(i as usize));
        on!(on_open_settings, |app| {
            app.offer_settings();
            app.window.set_dialog(Dialog::Settings);
        });
        on!(on_browse_sessions, |app| {
            app.ask(app.file_dialog().pick_folder(), |app, folder| {
                let settings = Settings { sessions_dir: folder.to_string_lossy().into_owned().into(), ..app.window.get_settings() };
                app.window.set_settings(settings);
            });
        });
        on!(on_save_settings, |app| app.save_settings());
        on!(on_finish_setup, |app| {
            app.choose_profile();
            if app.save_settings() && app.window.get_missing() != "" {
                app.download();
            }
        });
    }

    fn refresh(&self) -> Result<()> {
        let sessions: Vec<_> = store::list(&self.config.borrow().sessions_dir()?).iter().filter_map(|dir| store::info(dir)).collect();
        self.window.set_sessions(model(sessions.iter().map(row)));
        *self.sessions.borrow_mut() = sessions.into_iter().map(|s| s.path).collect();
        Ok(())
    }

    /// Reads the sessions again; the open one stays open if it is still there.
    fn reload(&self) -> Result<()> {
        let open = self.session();
        self.refresh()?;
        let place = open.and_then(|open| self.sessions.borrow().iter().position(|s| *s == open));
        match place {
            Some(i) => {
                self.window.set_current(i as i32);
                self.show(i);
            }
            None => {
                self.pause();
                self.window.set_current(-1);
            }
        }
        Ok(())
    }

    /// Asks first if something goes on that would be lost.
    pub fn may_close(&self) -> bool {
        let w = &self.window;
        let recording = w.get_live_state() != LiveState::Setup;
        if !recording && !w.get_running() {
            return true;
        }
        w.set_quit_what(match w.get_stage() {
            _ if recording => i32::from(w.get_live_stopping()),
            DOWNLOADING | LEARNING => 3,
            _ => 2,
        });
        if w.get_dialog() != Dialog::Quit {
            self.before_quit.set(w.get_dialog());
            w.set_dialog(Dialog::Quit);
        }
        false
    }

    /// Closes the window; `run` then ends a recording.
    fn quit(&self) {
        self.cancel.store(true, Ordering::Relaxed);
        let _ = self.window.hide(); // fails only without a window
    }

    /// Adds the words and corrections of a file to those in the settings dialog.
    pub fn import_vocabulary(&self, file: &Path) {
        match std::fs::read_to_string(file) {
            Ok(text) => {
                let mut all = Vocabulary::parse(&self.window.get_settings().vocabulary);
                all.add(Vocabulary::parse(&text));
                self.window.set_settings(Settings { vocabulary: all.to_text().into(), ..self.window.get_settings() });
                self.window.set_dialog_error("".into());
            }
            Err(e) => self.window.set_dialog_error(format!("{}: {e}", file.display()).into()),
        }
    }

    pub fn export_vocabulary(&self, file: &Path) {
        let text = Vocabulary::parse(&self.window.get_settings().vocabulary).to_text() + "\n";
        let problem = std::fs::write(file, text).err().map(|e| format!("{}: {e}", file.display()));
        self.window.set_dialog_error(problem.unwrap_or_default().into());
    }

    /// Without its models the window offers their download.
    fn find_missing(&self) -> Result<Vec<String>> {
        let missing = models::missing(&self.config.borrow(), true)?;
        self.window.set_missing(missing.join(", ").into());
        self.window.set_missing_size(models::total_size(&missing).unwrap_or_default().into());
        Ok(missing)
    }

    /// Opens the session at this place in the list.
    pub fn show(&self, index: usize) {
        let Some(dir) = self.sessions.borrow().get(index).cloned() else { return };
        match store::load_numbered(&store::transcript_path(&dir)) {
            Ok(transcript) => {
                let w = &self.window;
                if w.get_current() != index as i32 {
                    self.pause();
                    *self.player.borrow_mut() = None;
                    w.set_loading_audio(false);
                    w.set_position(0.0);
                }
                w.set_heading(store::title(&transcript, &dir).into());
                let duration = transcript.meta.get("duration_s").and_then(|d| d.as_f64());
                let duration = duration.or(transcript.segments.last().map(|s| s.t1)).unwrap_or_default();
                w.set_length(clock(duration).into());
                w.set_seconds(duration as f32);
                let names = w.global::<Names>();
                let speakers = speakers(&transcript);
                w.set_assignable(model(speakers.iter().map(|s| names.invoke_of(s.name.clone(), s.voice)).chain([names.get_someone_new()])));
                w.set_speakers(model(speakers));
                w.set_lines(model(lines(&transcript)));
                w.set_selected_lines(0);
                *self.spans.borrow_mut() = transcript.segments.iter().map(|s| (s.t0, s.t1)).collect();
                w.set_current(index as i32);
                self.at(f64::from(w.get_position()));
            }
            Err(e) => self.fail(&e),
        }
    }

    fn fail(&self, problem: &anyhow::Error) {
        self.window.set_error(format!("{problem:#}").into());
    }

    /// The folder of the session that is open.
    fn session(&self) -> Option<PathBuf> {
        self.sessions.borrow().get(usize::try_from(self.window.get_current()).ok()?).cloned()
    }

    /// Names a speaker of the open session, and learns the voice if `learn`.
    fn name_speaker(&self, id: String, name: String, learn: bool, consent: bool) {
        let Some(dir) = self.session() else { return };
        self.start(&name, LEARNING);
        let config = self.config.borrow().clone();
        // May have to listen to the recording again
        std::thread::spawn(move || {
            let learned = || {
                let db = learn.then(|| Voiceprints::of(&config)).transpose()?;
                identity::name_speaker(&dir, &id, &name, consent, &config, db.as_ref())
            };
            let problem = match learned() {
                Ok(_) => None,
                Err(e) if learn => Some(match identity::name_speaker(&dir, &id, &name, false, &config, None) {
                    Ok(_) => e.context(tr!("The speaker has the name, but the voice was not learnt", "Der Sprecher hat den Namen, aber die Stimme wurde nicht gelernt")),
                    Err(e) => e,
                }),
                Err(e) => Some(e),
            };
            on_app(move |app| {
                app.window.set_running(false);
                app.edited(problem);
            });
        });
    }

    /// Shows the open session again after a change.
    fn edited(&self, problem: Option<anyhow::Error>) {
        if let (Ok(index), Some(dir)) = (usize::try_from(self.window.get_current()), self.session()) {
            self.show(index);
            store::info(&dir).iter().for_each(|info| self.window.get_sessions().set_row_data(index, row(info)));
        }
        problem.iter().for_each(|e| self.fail(e));
    }

    /// Corrects the open session.
    fn edit(&self, change: impl FnOnce(&mut Transcript) -> Result<editing::Edit>) {
        if let Some(dir) = self.session() {
            self.edited(editing::session(&dir, change).err());
        }
    }

    fn open_join(&self, speaker: i32) {
        let w = &self.window;
        let speakers = w.get_speakers();
        let others = speakers.iter().enumerate().filter(|(i, _)| *i != speaker as usize);
        w.set_other_speakers(model(others.map(|(_, s)| w.global::<Names>().invoke_of(s.name, s.voice))));
        w.set_speaker(speaker);
        w.set_dialog(Dialog::Join);
    }

    /// The speaker of the dialog is the same person as one of the others.
    fn join(&self, other: i32) {
        let (speakers, drop) = (self.window.get_speakers(), self.window.get_speaker());
        let keep = if other >= drop { other + 1 } else { other };
        if let (Some(keep), Some(drop)) = (speakers.row_data(keep as usize), speakers.row_data(drop as usize)) {
            self.edit(|t| editing::join(t, &keep.id, &drop.id));
        }
    }

    fn select_line(&self, line: usize, add: bool, range: bool) {
        let from = self.clicked.get();
        if !range {
            self.clicked.set(line);
        }
        self.mark_lines(|i, selected| match (range, add) {
            (true, _) => (from.min(line)..=from.max(line)).contains(&i) || (add && selected),
            (false, true) => selected != (i == line),
            (false, false) => i == line,
        });
    }

    fn mark_lines(&self, selected: impl Fn(usize, bool) -> bool) {
        let (lines, mut count) = (self.window.get_lines(), 0);
        for (i, line) in lines.iter().enumerate() {
            let now = selected(i, line.selected);
            count += i32::from(now);
            if now != line.selected {
                lines.set_row_data(i, Line { selected: now, ..line });
            }
        }
        self.window.set_selected_lines(count);
    }

    fn selected(&self) -> Vec<String> {
        self.window.get_lines().iter().filter(|l| l.selected).map(|l| l.id.into()).collect()
    }

    /// Gives the selected lines to one of the speakers, or to someone new.
    fn assign(&self, speaker: usize, name: &str) {
        let lines = self.selected();
        match self.window.get_speakers().row_data(speaker) {
            Some(speaker) => self.edit(|t| editing::assign(t, &lines, &speaker.id)),
            None => self.edit(|t| editing::assign_new(t, &lines, name)),
        }
    }

    /// Opens the dialog for a line's text, by default that of the selected one.
    fn open_line(&self, line: i32) {
        let lines = self.window.get_lines();
        let line = usize::try_from(line).ok().and_then(|i| lines.row_data(i)).or_else(|| lines.iter().find(|l| l.selected));
        if let Some(line) = line {
            self.window.set_line_text(line.text);
            *self.edited_line.borrow_mut() = line.id.into();
            self.window.set_dialog(Dialog::Line);
        }
    }

    fn file_dialog(&self) -> rfd::AsyncFileDialog {
        rfd::AsyncFileDialog::new().set_parent(&self.window.window().window_handle())
    }

    /// Goes on with the file the user chooses, if they do.
    fn ask(&self, dialog: impl std::future::Future<Output = Option<rfd::FileHandle>> + 'static, then: impl FnOnce(&App, PathBuf) + 'static) {
        let result = slint::spawn_local(async move {
            if let (Some(file), Some(app)) = (dialog.await, APP.with(|a| a.borrow().upgrade())) {
                then(&app, file.path().to_path_buf());
            }
        });
        result.err().iter().for_each(|e| self.window.set_error(e.to_string().into()));
    }

    fn choose_file(&self) {
        self.ask(self.file_dialog().pick_file(), |app, file| app.open_count(file));
    }

    /// Asks how many people speak in a file.
    pub fn open_count(&self, file: PathBuf) {
        self.window.set_count_file(name_of(&file).into());
        self.window.set_again(false);
        self.window.set_several_channels(false);
        *self.pending.borrow_mut() = Some(file);
        self.window.set_dialog(Dialog::Count);
    }

    fn open_again(&self) {
        let transcript = self.session().and_then(|dir| Transcript::load(&store::transcript_path(&dir)).ok());
        self.window.set_several_channels(transcript.is_some_and(|t| several_channels(&t)));
        *self.pending.borrow_mut() = None;
        self.window.set_count_file(self.window.get_heading());
        self.window.set_again(true);
        self.window.set_dialog(Dialog::Count);
    }

    /// Transcribes a file in the background and opens the new session.
    pub fn transcribe(&self, file: PathBuf, speakers: Option<usize>) {
        self.work(&name_of(&file), move |config, report| {
            let done = store::transcribe(&file, config, true, speakers, report)?;
            Ok((store::save(&file, &done, config, config.keep_file_audio)?, done.warning))
        });
    }

    /// Transcribes the open session's recording again.
    fn transcribe_again(&self, speakers: Option<usize>) {
        if let Some(dir) = self.session() {
            self.work(&self.window.get_heading(), move |config, report| Ok((dir.clone(), store::refine(&dir, config, speakers, report)?)));
        }
    }

    /// Runs a transcription, which gives the session and a warning.
    fn work(&self, what: &str, job: impl FnOnce(&Config, pipeline::Progress) -> Result<(PathBuf, Option<String>)> + Send + 'static) {
        match self.find_missing() {
            Ok(missing) if missing.is_empty() => {}
            Ok(_) => return, // the window says so
            Err(e) => return self.fail(&e),
        }
        self.start(what, 0);
        let (cancel, config) = (self.cancel.clone(), self.config.borrow().clone());
        std::thread::spawn(move || {
            let result = job(&config, &mut |stage, share| report(stage, share, &cancel));
            let cancelled = cancel.load(Ordering::Relaxed);
            on_app(move |app| app.finished(result, cancelled));
        });
    }

    fn choose_export(&self, name: &str) {
        let Some(format) = Format::ALL.into_iter().find(|f| f.name() == name) else { return };
        let title = self.window.get_heading().replace(['/', '\\', ':'], "-");
        let dialog = self.file_dialog().set_file_name(format!("{title}.{name}")).add_filter(name, &[name]);
        self.ask(dialog.save_file(), move |app, file| app.export(&file, format));
    }

    pub fn export(&self, file: &Path, format: Format) {
        let Some(dir) = self.session() else { return };
        let write = || Ok(std::fs::write(file, format.render(&Transcript::load(&store::transcript_path(&dir))?)?)?);
        write().err().iter().for_each(|e| self.fail(e));
    }

    // --- Playing ---------------------------------------------------------------------------

    /// Plays or pauses. The recording is read the first time.
    fn play(&self) {
        if self.window.get_playing() {
            return self.pause();
        }
        if self.player.borrow().is_some() {
            return self.start_playing();
        }
        let Some(dir) = self.session().filter(|_| !self.window.get_loading_audio()) else { return };
        self.window.set_loading_audio(true);
        std::thread::spawn(move || {
            let recording = store::recording(&dir).map(Recording::mix);
            on_app(move |app| {
                if app.session().as_ref() != Some(&dir) || !app.window.get_loading_audio() {
                    return; // another session is open by now
                }
                app.window.set_loading_audio(false);
                match recording {
                    Ok(recording) => {
                        let player = Player::new(recording);
                        player.seek(app.window.get_position().into());
                        *app.player.borrow_mut() = Some(player);
                        app.start_playing();
                    }
                    Err(e) => app.fail(&e),
                }
            });
        });
    }

    fn start_playing(&self) {
        let started = self.player.borrow_mut().as_mut().map(Player::play);
        match started {
            Some(Ok(())) => {
                self.window.set_playing(true);
                self.clock.start(slint::TimerMode::Repeated, std::time::Duration::from_millis(100), || {
                    if let Some(app) = APP.with(|a| a.borrow().upgrade()) {
                        app.tick();
                    }
                });
            }
            Some(Err(e)) => self.fail(&e.context(tr!("The recording cannot be played", "Die Aufnahme kann nicht abgespielt werden"))),
            None => {}
        }
    }

    fn tick(&self) {
        let Some((playing, position)) = self.player.borrow_mut().as_mut().map(|p| (p.is_playing(), p.position())) else { return };
        self.window.set_position(position as f32);
        self.at(position);
        if !playing {
            self.pause();
        }
    }

    fn pause(&self) {
        self.clock.stop();
        self.player.borrow_mut().iter_mut().for_each(Player::pause);
        self.window.set_playing(false);
    }

    /// Shows the time and the line that is said then.
    fn at(&self, seconds: f64) {
        let w = &self.window;
        w.set_clock(clock(seconds).into());
        let heard = self.spans.borrow().iter().rposition(|s| s.0 <= seconds + 0.01).filter(|i| seconds > 0.0 && seconds <= self.spans.borrow()[*i].1 + 0.5);
        let heard = heard.map_or(-1, |i| i as i32);
        w.set_heard(heard);
    }

    fn seek(&self, seconds: f64) {
        self.player.borrow().iter().for_each(|p| p.seek(seconds));
        self.at(seconds);
    }

    fn play_from(&self, line: usize) {
        let Some(start) = self.spans.borrow().get(line).map(|s| s.0) else { return };
        self.window.set_position(start as f32);
        self.seek(start);
        if !self.window.get_playing() {
            self.play();
        }
    }

    // --- Known people ----------------------------------------------------------------------

    /// Changes something about the known people, and shows them.
    fn people(&self, change: impl FnOnce(&Voiceprints) -> Result<()>) {
        let w = &self.window;
        let before = w.get_people().row_data(w.get_person().max(0) as usize).filter(|_| w.get_person() >= 0);
        let result = Voiceprints::of(&self.config.borrow()).and_then(|db| {
            let changed = change(&db);
            let used = self.config.borrow().speakers.embedding_model.clone();
            let chosen = before.as_ref().map(|b| db.list(b.id.into())).transpose()?.unwrap_or_default();
            w.set_voiceprints(model(chosen.into_iter().map(|v| voiceprint(v, &used))));
            let mut unused = 0;
            let rows = db.persons()?.into_iter().map(|p| {
                let voiceprints = db.list(p.id)?;
                unused += voiceprints.iter().filter(|v| v.model != used).count();
                let consent = p.consent_at.unwrap_or_default().chars().take(10).collect::<String>();
                Ok(PersonRow { id: p.id as i32, voiceprints: voiceprints.len() as i32, length: speech(&voiceprints).into(), sources: sources(&voiceprints).into(), consent: consent.into(), name: p.name.into(), notes: p.notes.into() })
            });
            let rows = rows.collect::<Result<Vec<_>>>()?;
            w.set_unused_voiceprints(unused as i32);
            // Their place may be another one now
            let place = before.and_then(|b| rows.iter().position(|r| r.id == b.id));
            w.set_person(-1);
            w.set_people_names(model(rows.iter().map(|r| r.name.clone())));
            w.set_people(model(rows));
            w.set_person(place.map_or(-1, |i| i as i32));
            changed
        });
        w.set_dialog_error(result.err().map(|e| format!("{e:#}")).unwrap_or_default().into());
    }

    /// Learns the voice of a known person, who agreed, from what `recording` gives.
    fn learn(&self, name: String, source: String, recording: impl FnOnce() -> Result<Vec<f32>> + Send + 'static) {
        self.start(&name, LEARNING);
        self.window.set_people_notice("".into());
        let config = self.config.borrow().clone();
        std::thread::spawn(move || {
            let learn = || identity::enroll_recording(&Voiceprints::of(&config)?, &name, &recording()?, &source, false, &config);
            let result = learn();
            on_app(move |app| {
                app.window.set_running(false);
                if let Ok(new) = result {
                    app.window.set_people_notice(app.window.global::<Names>().invoke_learnt(name.into(), new as i32));
                }
                app.people(|_| result.map(drop));
            });
        });
    }

    /// Writes one person's voiceprints to a file, or all.
    pub fn export_people(&self, file: &Path, name: &str) {
        let names: Vec<String> = Some(name.to_string()).filter(|n| !n.is_empty()).into_iter().collect();
        self.people(|db| {
            let count = db.export(file, &names)?;
            self.window.set_people_notice(self.window.global::<Names>().invoke_exported(count as i32));
            Ok(())
        });
    }

    pub fn import_people(&self, file: &Path) {
        let most = self.config.borrow().speakers.max_exemplars_per_person;
        self.people(|db| {
            let (people, new) = db.import(file, most)?;
            self.window.set_people_notice(self.window.global::<Names>().invoke_imported(people as i32, new as i32));
            Ok(())
        });
    }

    // --- Settings --------------------------------------------------------------------------

    /// Passes the settings to the dialogs.
    fn offer_settings(&self) {
        let (w, c) = (&self.window, self.config.borrow());
        let mut names: Vec<slint::SharedString> = models::WHISPER_MB.iter().map(|m| m.0.into()).collect();
        if !names.iter().any(|n| *n == c.asr.model) {
            names.insert(0, c.asr.model.as_str().into());
        }
        // For after a recording: the same, or one of them
        let (better, same) = (&c.live.refine_model, w.global::<Names>().get_same_model());
        let mut choices = names.clone();
        if !better.is_empty() && !choices.iter().any(|n| n == better) {
            choices.insert(0, better.as_str().into());
        }
        w.set_refine_index(choices.iter().position(|n| n == better).map_or(0, |i| i as i32 + 1));
        w.set_refine_models(model(std::iter::once(same).chain(choices)));
        w.set_models(model(names));
        w.set_settings(settings(&c));
        w.set_saved_in(c.file.as_ref().map(|f| f.display().to_string()).unwrap_or_default().into());
        w.set_dialog_error("".into());
    }

    /// At the first start this suggests a model for this computer; later it shows what was chosen.
    pub fn open_setup(&self) {
        self.offer_settings();
        let w = &self.window;
        let config = self.config.borrow();
        w.set_setup_sizes(model(PROFILES.iter().map(|p| p.size(&config).into())));
        w.set_cores(setup::cores() as i32);
        w.set_recommended(setup::recommended().name.into());
        let first = config.file.as_ref().is_some_and(|f| !f.exists());
        let chosen = if first { Some(setup::recommended()) } else { Profile::of(&config) };
        w.set_profile(chosen.map_or("", |p| p.name).into());
        w.set_dialog(Dialog::Setup);
    }

    /// The first start's choice of models, as settings.
    fn choose_profile(&self) {
        let w = &self.window;
        if let Some(profile) = Profile::find(&w.get_profile()) {
            let mut config = self.config.borrow().clone();
            profile.apply(&mut config);
            w.set_settings(Settings { model: config.asr.model.into(), refine_model: config.live.refine_model.into(), ..w.get_settings() });
        }
    }

    /// Takes over what was entered; returns whether it is valid and saved.
    fn save_settings(&self) -> bool {
        let entered = self.window.get_settings();
        let save = || {
            let new = changed(&self.config.borrow(), &entered)?;
            new.save()?;
            *self.config.borrow_mut() = new;
            self.settings_changed()
        };
        let problem = save().err().map(|e| format!("{e:#}"));
        if problem.is_none() {
            self.window.set_dialog(Dialog::None);
        }
        let saved = problem.is_none();
        self.window.set_dialog_error(problem.unwrap_or_default().into());
        saved
    }

    fn settings_changed(&self) -> Result<()> {
        let (may_learn, language) = {
            let config = self.config.borrow();
            (identity::may_store(&config.speakers).is_ok(), config.ui.language.clone())
        };
        set_language(&language);
        self.window.set_may_learn(may_learn);
        self.reload()?; // also the names in another language
        self.find_missing()?;
        Ok(())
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
            self.close_live();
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

fn report(stage: Stage, share: f64, cancel: &AtomicBool) -> Result<()> {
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
}

fn settings(c: &Config) -> Settings {
    let vocabulary = Vocabulary { terms: c.asr.vocabulary.clone(), corrections: c.asr.corrections.clone() };
    Settings {
        model: c.asr.model.as_str().into(),
        device: c.asr.device.as_str().into(),
        languages: c.asr.languages.join(",").into(),
        beam_size: c.asr.beam_size,
        cpu_threads: c.asr.cpu_threads,
        style_prompt: c.asr.style_prompt,
        vocabulary: vocabulary.to_text().into(),
        threshold: c.speakers.diarize_threshold,
        live_threshold: c.speakers.live_threshold,
        live_threshold_telephone: c.speakers.live_threshold_narrowband,
        resegment: c.speakers.resegment,
        silhouette: c.speakers.speaker_count == "silhouette",
        num_threads: c.speakers.num_threads,
        identify: c.speakers.identify_known,
        store: c.speakers.store_voiceprints,
        encrypt: c.speakers.encrypt_voiceprints,
        refine: c.live.refine,
        refine_model: c.live.refine_model.as_str().into(),
        step: c.live.step as f32,
        end_silence: c.live.end_silence as f32,
        max_buffer: c.live.max_buffer as f32,
        live_beam_size: c.live.beam_size,
        high: c.speakers.match_threshold_high as f32,
        low: c.speakers.match_threshold_low as f32,
        margin: c.speakers.match_margin as f32,
        most: c.speakers.max_exemplars_per_person as i32,
        language: c.ui.language.as_str().into(),
        sessions_dir: c.sessions_dir.as_str().into(),
        keep_audio: c.keep_file_audio,
    }
}

/// The settings as entered. Fails if they make no sense.
fn changed(old: &Config, s: &Settings) -> Result<Config> {
    // Sliders give two places; what nobody moved stays exactly as it was
    let share = |old: f64, new: f32| if old as f32 == new { old } else { (f64::from(new) * 100.0).round() / 100.0 };
    let languages: Vec<String> = s.languages.split(',').map(|l| l.trim().to_lowercase()).filter(|l| !l.is_empty()).collect();
    ensure!(!languages.is_empty(), tr!("At least one language is needed, such as de", "Mindestens eine Sprache wird gebraucht, etwa de"));
    if let Some(unknown) = languages.iter().find(|l| !crate::asr::knows(l)) {
        bail!(tr!("Unknown language: {unknown}", "Unbekannte Sprache: {unknown}"));
    }
    let vocabulary = Vocabulary::parse(&s.vocabulary);
    let mut c = old.clone();
    c.asr.model = s.model.trim().into();
    c.asr.device = s.device.as_str().into();
    c.asr.languages = languages;
    c.asr.beam_size = s.beam_size;
    c.asr.cpu_threads = s.cpu_threads;
    c.asr.style_prompt = s.style_prompt;
    c.asr.vocabulary = vocabulary.terms;
    c.asr.corrections = vocabulary.corrections;
    c.speakers.diarize_threshold = share(old.speakers.diarize_threshold.into(), s.threshold) as f32;
    c.speakers.live_threshold = share(old.speakers.live_threshold.into(), s.live_threshold) as f32;
    c.speakers.live_threshold_narrowband = share(old.speakers.live_threshold_narrowband.into(), s.live_threshold_telephone) as f32;
    c.speakers.resegment = s.resegment;
    c.speakers.speaker_count = if s.silhouette { "silhouette" } else { "estimate" }.into();
    c.speakers.num_threads = s.num_threads;
    c.speakers.identify_known = s.identify;
    c.speakers.store_voiceprints = s.store;
    c.speakers.encrypt_voiceprints = s.encrypt;
    c.live.refine = s.refine;
    c.live.refine_model = s.refine_model.trim().into();
    c.live.step = share(old.live.step, s.step);
    c.live.end_silence = share(old.live.end_silence, s.end_silence);
    c.live.max_buffer = share(old.live.max_buffer, s.max_buffer);
    c.live.beam_size = s.live_beam_size;
    c.speakers.match_threshold_high = share(old.speakers.match_threshold_high, s.high);
    c.speakers.match_threshold_low = share(old.speakers.match_threshold_low, s.low).min(c.speakers.match_threshold_high);
    c.speakers.match_margin = share(old.speakers.match_margin, s.margin);
    c.speakers.max_exemplars_per_person = s.most.max(1) as usize;
    c.ui.language = s.language.as_str().into();
    c.sessions_dir = s.sessions_dir.trim().into();
    c.keep_file_audio = s.keep_audio;
    Ok(c)
}

fn voiceprint(v: crate::voiceprints::Info, model: &str) -> VoiceprintRow {
    let source = v.source.unwrap_or_default();
    VoiceprintRow {
        id: v.id as i32,
        when: v.created_at.chars().take(16).collect::<String>().replace('T', " ").into(),
        // files have their whole path
        source: name_of(Path::new(&source)).into(),
        seconds: v.seconds.round() as i32,
        telephone: v.kind == Kind::Narrowband,
        used: v.model == model,
    }
}

/// How much speech there is in voiceprints.
fn speech(voiceprints: &[crate::voiceprints::Info]) -> String {
    let seconds: f64 = voiceprints.iter().map(|v| v.seconds).sum();
    if seconds < 60.0 { format!("{seconds:.0} s") } else { format!("{:.0} min", seconds / 60.0) }
}

/// Where voiceprints are from: the first three places, and how many more.
fn sources(voiceprints: &[crate::voiceprints::Info]) -> String {
    let mut all: Vec<String> = Vec::new();
    for source in voiceprints.iter().filter_map(|v| v.source.as_ref()).map(|s| name_of(Path::new(s))) {
        if !all.contains(&source) {
            all.push(source);
        }
    }
    let more = all.len().saturating_sub(3);
    all.truncate(3);
    all.join(", ") + &if more > 0 { format!(" (+{more})") } else { String::new() }
}

fn name_of(file: &Path) -> String {
    file.file_name().unwrap_or_default().to_string_lossy().into_owned()
}

fn row(session: &store::Info) -> SessionRow {
    // 2027-01-31_142500_name
    let name = name_of(&session.path);
    let when = chrono::NaiveDateTime::parse_from_str(name.get(..17).unwrap_or_default(), "%Y-%m-%d_%H%M%S");
    SessionRow {
        title: session.title.as_str().into(),
        when: when.map(|t| t.format("%Y-%m-%d %H:%M").to_string()).unwrap_or_default().into(),
        length: clock(session.seconds).into(),
        speakers: session.speakers as i32,
        recorded: session.recorded,
        refined: session.refined,
        unfinished: session.unfinished,
    }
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
        score: s.score.map(|score| format!("{score:.2}")).unwrap_or_default().into(),
    };
    transcript.speakers.iter().map(row).collect()
}

fn lines(transcript: &Transcript) -> Vec<Line> {
    let several = several_channels(transcript);
    (0..transcript.segments.len()).map(|i| line(transcript, i, several)).collect()
}

/// Microphone and computer were recorded apart.
fn several_channels(transcript: &Transcript) -> bool {
    transcript.segments.iter().any(|s| s.channel_id != transcript.segments[0].channel_id)
}

/// A line, with its speaker, and its channel if there are `several`, unless they are those of
/// the one before.
fn line(transcript: &Transcript, i: usize, several: bool) -> Line {
    let segment = &transcript.segments[i];
    let before = i.checked_sub(1).map(|i| &transcript.segments[i]);
    let id = segment.speaker_id.as_ref().filter(|id| Some(*id) != before.and_then(|b| b.speaker_id.as_ref()));
    let channel = Some(&segment.channel_id).filter(|c| several && Some(*c) != before.map(|b| &b.channel_id));
    Line {
        id: segment.id.as_str().into(),
        selected: false,
        time: clock(segment.t0).into(),
        heading: id.is_some(),
        speaker: id.map(|id| name(transcript, id)).unwrap_or_default(),
        voice: id.map(|id| number(id)).unwrap_or_default(),
        channel: channel.and_then(|c| [MICROPHONE, SYSTEM].iter().position(|name| name == c)).map_or(0, |i| i as i32 + 1),
        text: segment.text().into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn settings_come_back_as_they_were() {
        let mut c = Config::default();
        c.asr.device = "cuda".into();
        c.asr.corrections.insert("Fan Fress".into(), "Fentriss".into());
        c.speakers.match_margin = 0.123456;
        let same = changed(&c, &settings(&c)).unwrap();
        assert_eq!(toml::to_string(&same).unwrap(), toml::to_string(&c).unwrap());
    }

    #[test]
    fn entered_settings_are_checked() {
        let c = Config::default();
        let new = changed(&c, &Settings { languages: " DE, fr".into(), high: 0.4, low: 0.611, ..settings(&c) }).unwrap();
        assert_eq!((new.asr.languages, new.speakers.match_threshold_low), (vec!["de".to_string(), "fr".into()], 0.4));
        for languages in ["", "xx", "german"] {
            assert!(changed(&c, &Settings { languages: languages.into(), ..settings(&c) }).is_err());
        }
    }

    #[test]
    fn channels_are_shown_where_they_change() {
        let segment = |channel: &str, speaker: &str| crate::model::Segment { t0: 0.0, t1: 1.0, words: Vec::new(), speaker_id: Some(speaker.into()), lang: None, channel_id: channel.into(), id: String::new() };
        let shown = |segments: Vec<_>| lines(&Transcript::new(segments, Vec::new(), Default::default())).iter().map(|l| (l.heading, l.channel)).collect::<Vec<_>>();
        assert_eq!(shown(vec![segment(MICROPHONE, "S1"), segment(MICROPHONE, "S2"), segment(SYSTEM, "S2"), segment(SYSTEM, "S3")]), [(true, 1), (true, 0), (false, 2), (true, 0)]);
        assert_eq!(shown(vec![segment(MICROPHONE, "S1"), segment(MICROPHONE, "S2")]), [(true, 0), (true, 0)]);
        assert!(shown(Vec::new()).is_empty());
    }

    #[test]
    fn voiceprints_are_summed_up() {
        let from = |source: &str, seconds| crate::voiceprints::Info { id: 1, model: "m".into(), seconds, kind: Kind::Unknown, source: Some(source.into()), created_at: String::new() };
        let all = [from("/a/one.wav", 20.0), from("one.wav", 30.0), from("two", 50.0), from("three", 20.0), from("four", 60.0)];
        assert_eq!((speech(&all[..2]), speech(&all)), ("50 s".into(), "3 min".into()));
        assert_eq!((sources(&all), sources(&all[..1]), sources(&[])), ("one.wav, two, three (+1)".into(), "one.wav".into(), String::new()));
    }

    #[test]
    fn every_text_is_translated() {
        let german = include_str!("../lang/de/LC_MESSAGES/transcribe.po");
        let texts = regex::Regex::new(r#"@tr\("([^"]*)""#).unwrap();
        for file in [include_str!("../ui/app.slint"), include_str!("../ui/dialogs.slint"), include_str!("../ui/live.slint")] {
            for text in texts.captures_iter(file) {
                assert!(german.contains(&format!("msgid \"{}\"\n", &text[1])), "{}", &text[1]);
            }
        }
    }
}
