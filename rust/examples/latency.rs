//! How long after it is said a sentence is in the live transcript: plays a file at the speed
//! of a recording, with the settings' model and throwaway sessions.
//!
//!     cargo run --release --example latency -- talk.wav [model]

use std::time::Instant;

use transcribe::config::Config;
use transcribe::live::{capture::Source, run, Control, Event, Plan};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let sessions = tempfile::tempdir().expect("sessions");
    let mut config = Config { sessions_dir: sessions.path().to_string_lossy().into_owned(), voiceprints: Some(sessions.path().join("voices.sqlite")), ..Default::default() };
    config.asr.device = "cpu".into();
    config.asr.model = args.get(1).cloned().unwrap_or(config.asr.model);
    config.live.refine = false;
    let plan = Plan { sources: vec![("file".into(), Source::File { path: args[0].clone().into(), fast: false })], mix: false, title: "latency".into(), speakers: None, diarize: true };
    let (control, inbox) = Control::new();
    let (start, mut delays, mut partial) = (Instant::now(), Vec::new(), 0);
    run(&plan, &config, &control, inbox, |event| match event {
        // The file starts while the models load
        Event::Running(_) => println!("ready after {:.1} s", start.elapsed().as_secs_f64()),
        Event::Partial(_, settled, pending) if settled.len() + pending.len() > 0 => partial += 1,
        Event::Line(s) => {
            let delay = start.elapsed().as_secs_f64() - s.t1;
            println!("{delay:5.1} s  [{:5.1}] {} {}", s.t0, s.speaker_id.as_deref().unwrap_or("-"), s.text());
            delays.push(delay);
        }
        Event::Warning(text) => println!("{text}"),
        _ => {}
    })
    .expect("live transcription");
    delays.sort_by(f64::total_cmp);
    println!("median {:.1} s, longest {:.1} s, {partial} partial texts", delays[delays.len() / 2], delays[delays.len() - 1]);
}
