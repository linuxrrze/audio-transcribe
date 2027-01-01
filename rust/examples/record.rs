//! Records in the real window and saves screenshots of it, with throwaway sessions and no
//! known people: from a file at the speed of a recording, or from the devices that are chosen
//! by default (`both`), for which something has to play. Names the first speaker meanwhile and
//! has their voice learnt. TX_MODEL: another Whisper model than `small`. TX_QUIT: closes the
//! window instead of stopping the recording.
//!
//!     xvfb-run -a cargo run --release --features gui --example record -- talk.wav|both seconds out-dir

use std::cell::Cell;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use slint::platform::WindowEvent;
use slint::{ComponentHandle, Model, Timer, TimerMode};
use transcribe::config::Config;
use transcribe::gui::{App, Dialog, LiveState};
use transcribe::store;

fn save(app: &App, path: &Path) {
    let picture = app.window.window().take_snapshot().expect("snapshot");
    let file = std::io::BufWriter::new(std::fs::File::create(path).expect("picture"));
    let mut encoder = png::Encoder::new(file, picture.width(), picture.height());
    encoder.set_color(png::ColorType::Rgba);
    encoder.write_header().and_then(|mut w| w.write_image_data(picture.as_bytes())).expect("picture");
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [what, seconds, out] = args.as_slice() else { panic!("usage: record FILE|both SECONDS OUT-DIR") };
    let (what, seconds, out) = (what.clone(), seconds.parse::<u64>().expect("seconds"), PathBuf::from(out));
    std::fs::create_dir_all(&out).expect("out-dir");
    let sessions = tempfile::tempdir().expect("sessions");
    let mut config = Config { sessions_dir: sessions.path().to_string_lossy().into_owned(), voiceprints: Some(sessions.path().join("voices.sqlite")), ..Default::default() };
    config.asr.device = "cpu".into();
    config.asr.model = std::env::var("TX_MODEL").unwrap_or(config.asr.model);
    let app = App::new(config).expect("window");
    app.window.show().expect("window");
    let (step, since) = (Cell::new(0), Cell::new(Instant::now()));
    let (timer, a) = (Timer::default(), app.clone());
    timer.start(TimerMode::Repeated, Duration::from_millis(200), move || {
        let w = &a.window;
        let after = |s: u64| since.get().elapsed() > Duration::from_secs(s);
        let next = || {
            step.set(step.get() + 1);
            since.set(Instant::now());
        };
        match step.get() {
            0 => {
                w.set_live_source(if what == "both" { 2 } else { 0 });
                w.invoke_open_live();
                next();
            }
            1 if after(3) => {
                save(&a, &out.join("setup.png"));
                println!("levels {:?} {:?}", w.get_levels().iter().collect::<Vec<_>>(), w.get_level_problems().iter().collect::<Vec<_>>());
                println!("microphones {:?}, outputs {:?}", w.get_microphones().iter().collect::<Vec<_>>(), w.get_outputs().iter().collect::<Vec<_>>());
                if what == "both" { w.invoke_start_live() } else { a.record_file(Path::new(&what)) }
                next();
            }
            2 if w.get_live_speakers().row_count() > 0 && after(8) => {
                assert!(w.get_live_state() == LiveState::Recording);
                w.set_speaker(0);
                w.set_dialog(Dialog::NameLive);
                next();
            }
            3 if after(1) => {
                save(&a, &out.join("naming.png"));
                w.set_dialog(Dialog::None);
                w.invoke_name_live("S1".into(), "Anna".into(), true);
                next();
            }
            4 if after(seconds.saturating_sub(12)) => {
                save(&a, &out.join("recording.png"));
                w.get_live_lines().iter().for_each(|l| println!("{} {:8} {}", l.time, l.speaker, l.text));
                if std::env::var_os("TX_QUIT").is_some() {
                    w.window().dispatch_event(WindowEvent::CloseRequested);
                    assert!(w.get_dialog() == Dialog::Quit && w.get_quit_what() == 0);
                    save(&a, &out.join("quit.png"));
                    w.invoke_quit();
                    step.set(8);
                    return;
                }
                w.invoke_stop_live();
                next();
            }
            5 if w.get_running() && w.get_stage() == 3 => {
                save(&a, &out.join("again.png"));
                next();
            }
            5 | 6 if !w.get_running() => {
                step.set(7);
                since.set(Instant::now());
            }
            7 if after(1) => {
                save(&a, &out.join("done.png"));
                assert!(!w.get_live_open() && w.get_current() == 0);
                println!("{} lines, {:?}, message {:?}", w.get_lines().row_count(), w.get_speakers().iter().map(|s| s.name).collect::<Vec<_>>(), w.get_error());
                w.invoke_open_people();
                println!("known: {:?}", w.get_people().iter().map(|p| (p.name, p.voiceprints)).collect::<Vec<_>>());
                slint::quit_event_loop().expect("quit");
            }
            _ => {}
        }
    });
    slint::run_event_loop().expect("event loop");
    if std::env::var_os("TX_QUIT").is_some() {
        app.end_live(); // as after the real app's loop
        let all = store::list(sessions.path());
        let (info, recording) = (store::info(&all[0]).expect("session"), store::recording(&all[0]).expect("recording"));
        println!("left: {} speakers, {:.1} s, of which {:.1} s recorded", info.speakers, info.seconds, recording[0].1.len() as f64 / 16_000.0);
        assert!(all.len() == 1 && info.recorded && !info.unfinished && !info.refined && info.speakers > 0);
        assert!((recording[0].1.len() as f64 / 16_000.0 - info.seconds).abs() < 3.0);
    }
}
