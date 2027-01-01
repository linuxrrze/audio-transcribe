//! Transcribes a file in the real window and saves screenshots of it, with throwaway
//! sessions, no known people and the default settings. Then names the first speaker and
//! transcribes the file again, in which they should be recognised. Missing models are downloaded first; to see that, set
//! TRANSCRIBE_MODELS_DIR to an empty folder (TX_MODEL: another Whisper model than `small`).
//!
//!     xvfb-run -a cargo run --release --features gui --example shots -- talk.mp3 out-dir

use std::cell::RefCell;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::time::Duration;

use slint::{ComponentHandle, Model, Timer, TimerMode};
use transcribe::config::Config;
use transcribe::gui::App;

fn save(app: &App, path: &Path) {
    let picture = app.window.window().take_snapshot().expect("snapshot");
    let file = std::io::BufWriter::new(std::fs::File::create(path).expect("picture"));
    let mut encoder = png::Encoder::new(file, picture.width(), picture.height());
    encoder.set_color(png::ColorType::Rgba);
    encoder.write_header().and_then(|mut w| w.write_image_data(picture.as_bytes())).expect("picture");
}

fn names(app: &App) -> Vec<String> {
    app.window.get_speakers().iter().map(|s| s.name.to_string()).collect()
}

fn main() {
    let args: Vec<PathBuf> = std::env::args_os().skip(1).map(PathBuf::from).collect();
    let [file, out] = args.as_slice() else { panic!("usage: shots FILE OUT-DIR") };
    std::fs::create_dir_all(out).expect("out-dir");
    let sessions = tempfile::tempdir().expect("sessions");
    let mut config = Config { sessions_dir: sessions.path().to_string_lossy().into_owned(), voiceprints: Some(sessions.path().join("voices.sqlite")), ..Default::default() };
    config.asr.device = "cpu".into();
    config.asr.model = std::env::var("TX_MODEL").unwrap_or(config.asr.model);
    let app = App::new(config).expect("window");
    app.window.show().expect("window");
    let (state, out, file) = (Rc::new(RefCell::new(0)), out.clone(), file.clone());
    let timer = Timer::default();
    let running = app.clone();
    timer.start(TimerMode::Repeated, Duration::from_millis(300), move || {
        let (app, mut step) = (&running, state.borrow_mut());
        match *step {
            0 if app.window.get_missing() != "" => {
                save(app, &out.join("missing.png"));
                app.download();
                *step = 10;
            }
            10 if app.window.get_share() > 0.2 && app.window.get_running() => {
                save(app, &out.join("downloading.png"));
                *step = 11;
            }
            10 | 11 if !app.window.get_running() => {
                assert_eq!(app.window.get_error(), "");
                assert_eq!(app.window.get_missing(), "");
                *step = 0;
            }
            0 => {
                save(app, &out.join("empty.png"));
                app.transcribe(file.clone(), None);
                *step = 1;
            }
            1 if app.window.get_stage() == 3 => {
                save(app, &out.join("running.png"));
                *step = 2;
            }
            1 | 2 if !app.window.get_running() => *step = 3, // time to draw it
            3 => {
                save(app, &out.join("transcript.png"));
                assert_eq!(app.window.get_error(), "");
                println!("{} lines, {} speakers", app.window.get_lines().row_count(), names(app).len());
                app.window.set_dialog(transcribe::gui::Dialog::Name);
                *step = 4;
            }
            4 => {
                save(app, &out.join("naming.png"));
                app.window.set_dialog(transcribe::gui::Dialog::None);
                app.window.invoke_name_speaker("S1".into(), "Anna".into(), true);
                *step = 5;
            }
            5 if !app.window.get_running() => {
                save(app, &out.join("named.png"));
                assert_eq!((app.window.get_error(), names(app)[0].as_str()), ("".into(), "Anna"));
                app.transcribe(file.clone(), None);
                *step = 6;
            }
            6 if !app.window.get_running() => *step = 7,
            7 => {
                save(app, &out.join("recognised.png"));
                assert_eq!(app.window.get_error(), "");
                println!("the second time: {:?}", names(app));
                slint::quit_event_loop().expect("quit");
            }
            _ => {}
        }
    });
    slint::run_event_loop().expect("event loop");
}
