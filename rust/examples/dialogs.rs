//! Uses the window's dialogs on a made-up session, checks what they do and saves screenshots.
//! Needs no models and touches none of the user's data.
//!
//!     xvfb-run -a cargo run --release --features gui --example dialogs -- out-dir

use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::time::Duration;

use slint::platform::{PointerEventButton, WindowEvent};
use slint::{ComponentHandle, LogicalPosition, Model, Timer};
use transcribe::align::words_to_segments;
use transcribe::config::Config;
use transcribe::export::Format;
use transcribe::gui::{App, Dialog, Settings};
use transcribe::identity::Kind;
use transcribe::model::{Speaker, Transcript, Word};
use transcribe::voiceprints::{Sample, Voiceprints};

fn session(root: &Path) {
    let dir = root.join("2027-01-01_100000_talk");
    std::fs::create_dir_all(&dir).expect("session");
    let said = ["Good morning, shall we start?", "Yes, I have the numbers here. They look better than last month, mostly because the new customers came in earlier than we had expected.", "That is good to hear.", "And what about the plan for spring?"];
    let mut segments = Vec::new();
    for n in 0..24 {
        let t = n as f64 * 2.5;
        let text: Vec<&str> = said[n % 4].split(' ').collect();
        let step = 2.0 / text.len() as f64;
        let words = text.iter().enumerate().map(|(i, w)| Word { text: format!(" {w}"), t0: t + i as f64 * step, t1: t + (i + 1) as f64 * step, confidence: 1.0, speaker_id: Some(format!("S{}", n % 3 + 1)), overlap: false });
        segments.extend(words_to_segments(words, Some("en")).into_iter().map(|mut s| {
            s.speaker_id = Some(format!("S{}", n % 3 + 1));
            s
        }));
    }
    let speaker = |n: u32| Speaker { id: format!("S{n}"), label: if n == 1 { "Anna".into() } else { format!("Speaker {n}") }, person_id: None, confirmed: n == 1, suggestion: (n == 3).then(|| "Ben".into()), score: (n == 3).then_some(0.6) };
    let meta = [("title".to_string(), "Talk about spring".into()), ("duration_s".to_string(), 60.0.into())].into_iter().collect();
    let mut transcript = Transcript::new(segments, (1..=3).map(speaker).collect(), meta);
    transcript.number_segments();
    transcript.save(&dir.join("transcript.json")).expect("transcript");
    let tone: Vec<f32> = (0..60 * 16_000).map(|i| 0.1 * (i as f32 * 0.17).sin()).collect();
    transcribe::audio::save_flac(&dir.join("audio.flac"), &tone).expect("audio");
}

/// A recording of the microphone and the computer: one that is complete, or was interrupted.
fn call(dir: &Path, complete: bool) {
    std::fs::create_dir_all(dir).expect("session");
    let said = [("mic", 1, "Can you hear me?"), ("system", 2, "Yes, loud and clear."), ("system", 3, "Me too."), ("mic", 1, "Then let us start.")];
    let segments = said.iter().enumerate().flat_map(|(i, (channel, speaker, text))| {
        let t = i as f64 * 2.0;
        let words = text.split(' ').map(|w| Word { text: format!(" {w}"), t0: t, t1: t + 1.5, confidence: 1.0, speaker_id: Some(format!("S{speaker}")), overlap: false });
        words_to_segments(words, Some("en")).into_iter().map(move |mut s| {
            (s.speaker_id, s.channel_id) = (Some(format!("S{speaker}")), channel.to_string());
            s
        })
    });
    let speaker = |n: u32| Speaker { id: format!("S{n}"), label: if n == 2 { "Ben".into() } else { format!("Speaker {n}") }, person_id: None, confirmed: false, suggestion: None, score: (n == 2).then_some(0.83) };
    let meta = [("title".to_string(), "Call".into()), ("channels".to_string(), vec!["mic", "system"].into()), ("refined".to_string(), complete.into())].into_iter().collect();
    let mut transcript = Transcript::new(segments.collect(), (1..=3).map(speaker).collect(), meta);
    transcript.number_segments();
    transcript.save(&dir.join(if complete { "transcript.json" } else { "transcript.live.json" })).expect("transcript");
}

struct Tour {
    app: Rc<App>,
    out: PathBuf,
    data: PathBuf,
}

impl Tour {
    /// Lets the window work for a moment.
    async fn wait(&self) {
        let (send, receive) = std::sync::mpsc::channel();
        Timer::single_shot(Duration::from_millis(120), move || send.send(()).expect("waiting"));
        std::future::poll_fn(move |context| {
            if receive.try_recv().is_ok() {
                return std::task::Poll::Ready(());
            }
            let waker = context.waker().clone();
            Timer::single_shot(Duration::from_millis(10), move || waker.wake());
            std::task::Poll::Pending
        })
        .await;
    }

    async fn shot(&self, name: &str) {
        self.wait().await;
        let picture = self.app.window.window().take_snapshot().expect("snapshot");
        let file = std::io::BufWriter::new(std::fs::File::create(self.out.join(format!("{name}.png"))).expect("picture"));
        let mut encoder = png::Encoder::new(file, picture.width(), picture.height());
        encoder.set_color(png::ColorType::Rgba);
        encoder.write_header().and_then(|mut w| w.write_image_data(picture.as_bytes())).expect("picture");
    }

    async fn click(&self, x: f32, y: f32) {
        let (position, button) = (LogicalPosition::new(x, y), PointerEventButton::Left);
        for event in [WindowEvent::PointerMoved { position }, WindowEvent::PointerPressed { position, button }, WindowEvent::PointerReleased { position, button }] {
            self.app.window.window().dispatch_event(event);
        }
    }

    fn names(&self) -> Vec<String> {
        self.app.window.get_speakers().iter().map(|s| s.name.into()).collect()
    }

    fn fine(&self) {
        assert_eq!((self.app.window.get_error().as_str(), self.app.window.get_dialog_error().as_str()), ("", ""));
    }

    async fn run(&self) {
        let w = &self.app.window;
        // The first start
        assert!(w.get_dialog() == Dialog::Setup);
        self.shot("setup").await;
        w.set_dialog(Dialog::None);
        w.set_missing("".into()); // without models a notice would move what is clicked below
        w.invoke_select(0);
        self.fine();
        self.shot("session").await;
        assert_eq!(w.get_lines().row_count(), 24);
        let flags: Vec<_> = w.get_sessions().iter().map(|s| (s.recorded, s.refined, s.unfinished)).collect();
        assert_eq!(flags, [(false, false, false), (true, true, false), (true, false, true)]);

        // Microphone and computer
        w.invoke_select(1);
        self.fine();
        assert_eq!(w.get_lines().iter().map(|l| l.channel).collect::<Vec<_>>(), [1, 2, 0, 1]);
        self.shot("call").await;
        w.invoke_open_again();
        assert!(w.get_several_channels());
        self.shot("call-again").await;
        w.set_dialog(Dialog::None);
        w.invoke_select(0);

        // Another program has written a session
        call(&self.data.join("sessions/2027-01-02_090000_call"), true);
        w.invoke_refresh_sessions();
        assert_eq!((w.get_sessions().row_count(), w.get_current(), w.get_heading().as_str()), (4, 1, "Talk about spring"));
        std::fs::remove_dir_all(self.data.join("sessions/2027-01-02_090000_call")).expect("session");
        w.invoke_refresh_sessions();
        assert_eq!((w.get_sessions().row_count(), w.get_current()), (3, 0));

        // Closing the window while something goes on
        let close = || w.window().dispatch_event(WindowEvent::CloseRequested);
        w.set_dialog(Dialog::Join);
        w.set_running(true);
        for (stage, what) in [(3, 2), (5, 3)] {
            w.set_stage(stage);
            close();
            close(); // asks only once
            assert!(w.get_dialog() == Dialog::Quit && w.get_quit_what() == what && w.window().is_visible());
            self.shot(&format!("quit-{what}")).await;
            w.invoke_stay();
            assert!(w.get_dialog() == Dialog::Join);
        }
        w.set_running(false);
        w.set_dialog(Dialog::None);
        assert!(self.app.may_close());

        // Lines: click, shift and control, double click
        self.click(600.0, 120.0).await;
        assert_eq!(w.get_selected_lines(), 1);
        w.invoke_select_line(2, false, true);
        w.invoke_select_line(5, true, false);
        assert_eq!(w.get_selected_lines(), 4);
        self.shot("selected").await;
        w.invoke_assign(3, "Carla".into());
        self.fine();
        assert_eq!(self.names(), ["Anna", "", "", "Carla"]);
        assert_eq!((w.get_lines().row_data(2).unwrap().voice, w.get_selected_lines()), (0, 0)); // the same as before: no heading
        self.click(600.0, 120.0).await;
        self.click(600.0, 120.0).await;
        assert!(w.get_dialog() == Dialog::Line);
        self.shot("line").await;
        w.set_dialog(Dialog::None);
        w.invoke_set_text("Good evening,\nshall we start?".into());
        self.fine();
        assert_eq!((w.get_lines().row_count(), w.get_lines().row_data(0).unwrap().text.as_str()), (25, "Good evening,"));

        // Two speakers are one
        w.invoke_open_join(1);
        self.shot("join").await;
        w.set_dialog(Dialog::None);
        w.invoke_join(1);
        self.fine();
        assert_eq!(self.names(), ["Anna", "", "Carla"]);
        assert_eq!(w.get_sessions().row_data(0).unwrap().speakers, 3);
        w.invoke_open_again();
        self.shot("again").await;
        w.set_dialog(Dialog::None);

        for format in Format::ALL {
            let file = self.data.join(format!("out.{}", format.name()));
            self.app.export(&file, format);
            assert!(std::fs::read_to_string(&file).expect("export").contains("evening,"));
        }

        // Without a sound output there is only a message
        w.invoke_play_from(20);
        for _ in 0..100 {
            self.wait().await;
            if !w.get_loading_audio() {
                break;
            }
        }
        println!("playing: {} {}", w.get_playing(), w.get_error());
        assert!(w.get_playing() != (w.get_error() != "") && w.get_heard() == 20);
        for _ in 0..4 {
            self.wait().await; // it scrolls there
        }
        self.shot("heard").await;
        if w.get_playing() {
            w.invoke_play();
        }
        w.invoke_dismiss_error();

        // Known people
        w.invoke_open_people();
        let id = |name: &str| w.get_people().iter().find(|p| p.name == name).expect("person").id;
        assert_eq!(w.get_people().row_count(), 3);
        assert_eq!(w.get_unused_voiceprints(), 1);
        w.set_person(0);
        assert_eq!(w.get_people().row_data(0).unwrap().sources, "2027-01-01_100000_talk, ann.wav");
        self.shot("people").await;
        w.invoke_rename_person(id("Ann"), "Ben".into());
        assert!(w.get_dialog_error() != "");
        self.shot("people-error").await;
        w.invoke_rename_person(id("Ann"), "Zoe".into());
        self.fine();
        assert_eq!(w.get_person(), 2); // still the same person
        w.invoke_open_person();
        assert_eq!(w.get_voiceprints().row_count(), 2);
        self.shot("voiceprints").await;
        w.invoke_forget_voiceprint(w.get_voiceprints().row_data(0).unwrap().id);
        assert_eq!((w.get_voiceprints().row_count(), w.get_people().row_data(2).unwrap().voiceprints), (1, 1));
        // There may be no microphone: then the dialog says so
        w.invoke_open_microphone();
        self.shot("microphone").await;
        w.invoke_listen();
        self.wait().await;
        w.invoke_stop_listening();
        for _ in 0..100 {
            self.wait().await;
            if !w.get_listening() {
                break;
            }
        }
        println!("microphone: {}", w.get_dialog_error());
        assert!(!w.get_listening() && w.get_people().row_data(2).unwrap().voiceprints == 1);
        w.set_dialog(Dialog::People);
        w.invoke_set_consent(id("Zoe"), false);
        assert_eq!(w.get_people().row_data(2).unwrap().voiceprints, 0);
        w.invoke_add_person(" Dora ".into(), true);
        self.fine();
        assert_eq!(w.get_people().row_data(w.get_person() as usize).unwrap().name, "Dora");
        w.invoke_open_person();
        self.shot("person").await;
        w.invoke_save_notes(id("Dora"), "from the choir".into());
        assert!(w.get_dialog() == Dialog::People);
        let file = self.data.join("people.json");
        self.app.export_people(&file, "");
        w.invoke_delete_person(id("Dora"));
        self.app.import_people(&file);
        self.fine();
        self.shot("people-imported").await;
        assert_eq!(w.get_people().iter().find(|p| p.name == "Dora").unwrap().notes, "from the choir");
        w.invoke_delete_person(id("Dora"));
        w.invoke_merge_people(id("Ben"), id("Carla"));
        w.invoke_delete_person(id("Zoe"));
        self.fine();
        assert_eq!((w.get_people().row_count(), w.get_person()), (1, -1));
        w.set_dialog(Dialog::None);

        // Devices
        w.invoke_open_live();
        w.invoke_check_devices();
        for _ in 0..100 {
            self.wait().await;
            if !w.get_searching_devices() {
                break;
            }
        }
        assert!(!w.get_searching_devices());
        self.shot("devices").await;
        if w.get_devices().row_count() > 0 {
            w.invoke_use_device(0);
            assert_eq!(w.get_microphone() + w.get_output(), 1);
        } else {
            w.invoke_stop_checking();
        }
        assert!(w.get_dialog() == Dialog::None);
        self.shot("record").await;
        w.invoke_select(0);

        // Settings
        w.invoke_open_settings();
        self.shot("settings").await;
        for (tab, x) in [("vocabulary", 380.0), ("speakers", 490.0), ("live", 580.0), ("voiceprints", 680.0), ("general", 790.0)] {
            self.click(x, 149.0).await;
            self.shot(&format!("settings-{tab}")).await;
            if tab == "vocabulary" {
                let file = self.data.join("words.txt");
                std::fs::write(&file, (0..100).map(|i| format!("word number {i}\n")).collect::<String>() + "Fan Fress -> Fentriss\n").expect("words");
                w.set_settings(Settings { vocabulary: "FAU".into(), ..w.get_settings() });
                self.app.import_vocabulary(&file);
                self.fine();
                let counted = w.invoke_count_vocabulary(w.get_settings().vocabulary);
                assert!((counted.terms, counted.corrections, counted.words) == (101, 1, 102) && (1..102).contains(&counted.fitting));
                self.shot("settings-vocabulary-full").await;
                self.app.export_vocabulary(&file);
                assert!(std::fs::read_to_string(&file).expect("words").starts_with("FAU\nword number 0\n"));
            }
        }
        // Set up again: shows what is chosen, also languages that are not offered
        w.set_profile("".into());
        w.invoke_set_up();
        assert!(w.get_dialog() == Dialog::Setup && w.get_profile() == transcribe::setup::recommended().name); // depends on the cores
        w.set_settings(Settings { languages: "fr,it".into(), ..w.get_settings() });
        w.set_dialog(Dialog::None);
        self.wait().await;
        w.set_dialog(Dialog::Setup);
        self.shot("setup-again").await;
        w.invoke_open_settings();
        w.set_settings(Settings { languages: "xx".into(), ..w.get_settings() });
        w.invoke_save_settings();
        assert!(w.get_dialog() == Dialog::Settings && w.get_dialog_error() != "");
        w.set_settings(Settings { languages: "de".into(), vocabulary: "FAU\nFan Fress -> Fentriss".into(), language: "de".into(), refine_model: "base".into(), step: 1.5, ..w.get_settings() });
        w.invoke_save_settings();
        self.fine();
        let saved = std::fs::read_to_string(self.data.join("config/config.toml")).expect("settings");
        println!("{saved}");
        assert!(w.get_dialog() == Dialog::None && saved.contains("Fentriss") && saved.contains("step = 1.5") && saved.contains("refine_model = \"base\"") && !saved.contains("beam_size") && !saved.contains("\nmodel"));
        self.shot("german").await;
        w.invoke_open_settings();
        self.click(790.0, 149.0).await;
        self.shot("german-general").await;
        w.set_dialog(Dialog::None);
        w.window().set_size(slint::LogicalSize::new(960.0, 560.0));
        w.invoke_select_line(1, false, false);
        self.shot("small").await;
        w.invoke_open_people();
        w.set_person(0);
        self.shot("small-people").await;
        w.invoke_open_settings();
        self.shot("small-settings").await;
        self.app.open_setup();
        self.shot("small-setup").await;
        slint::quit_event_loop().expect("quit");
    }
}

fn main() {
    let out = PathBuf::from(std::env::args_os().nth(1).expect("usage: dialogs OUT-DIR"));
    std::fs::create_dir_all(&out).expect("out-dir");
    let data = tempfile::tempdir().expect("data");
    let path = |name: &str| data.path().join(name);
    session(&path("sessions"));
    call(&path("sessions/2026-12-31_150000_call"), true);
    call(&path("sessions/2026-12-30_150000_call"), false);
    let people = Voiceprints::open(&path("voices.sqlite")).expect("people");
    for name in ["Ann", "Ben", "Carla"] {
        let id = people.add_person(name, name != "Ben").expect("person");
        let sample = |vector: [f32; 2]| Sample { vector: vector.into(), seconds: 6.0, kind: Kind::Wideband };
        if name == "Ann" {
            people.learn(id, &Config::default().speakers.embedding_model, &[sample([1.0, 0.0])], Some("2027-01-01_100000_talk"), 30).expect("voice");
            people.learn(id, "older", &[sample([0.0, 1.0])], Some("/home/me/ann.wav"), 30).expect("voice");
        }
    }
    let config = Config { sessions_dir: path("sessions").to_string_lossy().into_owned(), voiceprints: Some(path("voices.sqlite")), file: Some(path("config/config.toml")), ..Default::default() };
    let app = App::new(config).expect("window");
    app.window.show().expect("window");
    let tour = Tour { app, out, data: data.path().to_path_buf() };
    slint::spawn_local(async move { tour.run().await }).expect("start");
    slint::run_event_loop().expect("event loop");
}
