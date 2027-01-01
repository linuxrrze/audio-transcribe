//! `tx live` and `tx devices`.

use std::io::{IsTerminal, Write};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{ensure, Context, Result};
use transcribe::export::{clock, Format};
use transcribe::live::capture::{self, Kind, Meter, Reading, Source};
use transcribe::live::{self, Control, Event, Plan, MICROPHONE, SYSTEM};
use transcribe::model::{Segment, Speaker, Transcript};
use transcribe::{lang, models, store};

#[derive(clap::Args)]
pub struct LiveArgs {
    /// What to record: the microphone, what the computer plays, or both (calls)
    #[arg(short, long, value_enum, default_value = "mic")]
    source: What,
    /// Microphone (see `tx devices`)
    #[arg(short, long)]
    input: Option<String>,
    /// Output device, or one application as app:<name or process id> (see `tx devices`)
    #[arg(long)]
    output: Option<String>,
    /// With `--source both`: as one channel, which is less work but keeps echoes
    #[arg(long)]
    mix: bool,
    /// Name of the session
    #[arg(long, default_value = "live")]
    name: String,
    #[command(flatten)]
    choices: crate::Choices,
    /// Do not tell speakers apart
    #[arg(long)]
    no_diarize: bool,
    /// Do not transcribe the recording once more at the end
    #[arg(long)]
    no_refine: bool,
    #[arg(short, long, value_enum, default_value = "txt")]
    format: Format,
    /// Write the transcript to this file
    #[arg(short, long)]
    out: Option<PathBuf>,
    /// Play a file instead of recording, to try it out
    #[arg(long)]
    file: Option<PathBuf>,
    /// Play the file as fast as possible
    #[arg(long, requires = "file")]
    fast: bool,
}

#[derive(Clone, Copy, clap::ValueEnum)]
enum What {
    Mic,
    System,
    Both,
}

pub fn run(args: LiveArgs) -> Result<()> {
    let (mut config, speakers) = args.choices.config()?;
    config.live.refine &= !args.no_refine;
    crate::download(&models::missing(&config, !args.no_diarize)?)?;
    let microphone = (MICROPHONE.to_string(), Source::Microphone(args.input));
    let system = (SYSTEM.to_string(), Source::output(args.output));
    let sources = match (args.file, args.source) {
        (Some(path), _) => vec![("file".into(), Source::File { path, fast: args.fast })],
        (None, What::Mic) => vec![microphone],
        (None, What::System) => vec![system],
        (None, What::Both) => vec![microphone, system],
    };
    let plan = Plan { sources, mix: args.mix, title: args.name, speakers, diarize: !args.no_diarize };
    let (control, inbox) = Control::new();
    let on_signal = control.clone();
    ctrlc::set_handler(move || if on_signal.is_stopped() { on_signal.cancel() } else { on_signal.stop() }).context(tr!("Ctrl+C", "Strg+C"))?;
    eprintln!("{}", tr!("Loading models; recording already. Ctrl+C stops.", "Modelle werden geladen; die Aufnahme läuft schon. Strg+C beendet sie."));
    let mut view = View { terminal: std::io::stderr().is_terminal(), speakers: Vec::new(), partial: vec![String::new(); plan.sources.len()], levels: vec![-60.0; plan.sources.len()] };
    let dir = live::run(&plan, &config, &control, inbox, |event| view.show(event))?;
    view.clear();
    eprintln!("{}", tr!("Session: {}", "Sitzung: {}", dir.display()));
    crate::emit(&Transcript::load(&store::transcript_path(&dir))?, args.format, args.out.as_deref())
}

/// The lines as they come; the last line of a terminal has what is being said.
struct View {
    terminal: bool,
    speakers: Vec<Speaker>,
    partial: Vec<String>,
    levels: Vec<f32>,
}

impl View {
    fn show(&mut self, event: Event) {
        match event {
            Event::Running(_) => self.line(&tr!("Transcribing", "Transkription läuft")),
            Event::Partial(channel, settled, pending) => self.partial[channel] = format!("{settled} {pending}").trim().to_string(),
            Event::Level(channel, level) => self.levels[channel] = level,
            Event::Line(segment) => self.line(&self.of(&segment)),
            Event::Removed(_) => self.line(&tr!("(The last line of the microphone was an echo)", "(Die letzte Zeile des Mikrofons war ein Echo)")),
            Event::Speaker(speaker) => {
                match &speaker.suggestion {
                    Some(name) => self.line(&tr!("({} might be {name})", "({} könnte {name} sein)", lang::label(&speaker.label))),
                    None if self.speakers.iter().any(|s| s.id == speaker.id) => self.line(&tr!("(Speaker {} is {})", "(Sprecher {} ist {})", speaker.id.trim_start_matches('S'), speaker.label)),
                    None => {}
                }
                self.speakers.retain(|s| s.id != speaker.id);
                self.speakers.push(speaker);
            }
            Event::Warning(text) => self.line(&text),
            Event::Progress(stage, share) => {
                self.partial.iter_mut().for_each(String::clear);
                let _ = crate::show(stage, share); // only a display
                return;
            }
        }
        if self.terminal {
            let meters: String = self.levels.iter().map(|l| small_meter(*l)).collect();
            let partial = self.partial.iter().filter(|p| !p.is_empty()).cloned().collect::<Vec<_>>().join(" | ");
            // The end of it, on one line
            let skip = partial.chars().count().saturating_sub(70);
            eprint!("\r\x1b[K{} {}", meters, partial.chars().skip(skip).collect::<String>());
            let _ = std::io::stderr().flush();
        }
    }

    fn of(&self, segment: &Segment) -> String {
        let speaker = segment.speaker_id.as_deref().map(|id| {
            let label = self.speakers.iter().find(|s| s.id == id).map_or_else(|| id.to_string(), |s| lang::label(&s.label));
            format!("{label}: ")
        });
        format!("[{}] {}{}", clock(segment.t0), speaker.unwrap_or_default(), segment.text())
    }

    fn line(&self, text: &str) {
        self.clear();
        eprintln!("{text}");
    }

    fn clear(&self) {
        if self.terminal {
            eprint!("\r\x1b[K");
        }
    }
}

/// A level from -60 to 0 dB as one character.
pub fn small_meter(level: f32) -> char {
    "▁▂▃▄▅▆▇█".chars().nth(((level + 60.0) / 60.0 * 7.99) as usize).unwrap_or('█')
}

#[derive(clap::Args)]
pub struct LevelsArgs {
    /// Only this microphone; may be repeated
    #[arg(short, long)]
    input: Vec<String>,
    /// Only this output device or app:<name or process id>; may be repeated
    #[arg(long)]
    output: Vec<String>,
    /// Stop after this many seconds instead of with Ctrl+C
    #[arg(long)]
    seconds: Option<f64>,
}

pub fn levels(args: LevelsArgs) -> Result<()> {
    const WIDTH: usize = 30;
    let all = args.input.is_empty() && args.output.is_empty();
    let rows: Vec<(String, Source)> = if all {
        let of = |d: capture::Device| {
            let source = if d.kind == Kind::Microphone { Source::Microphone(Some(d.id)) } else { Source::output(Some(d.id)) };
            let kind = match d.kind {
                Kind::Microphone => "in ",
                Kind::Output => "out",
                Kind::App => "app",
            };
            (format!("{kind} {}{}", d.name, if d.active { " *" } else { "" }), source)
        };
        capture::devices().into_iter().map(of).collect()
    } else {
        let inputs = args.input.into_iter().map(|d| (format!("in  {d}"), Source::Microphone(Some(d))));
        inputs.chain(args.output.into_iter().map(|d| (format!("out {d}"), Source::output(Some(d))))).collect()
    };
    ensure!(!rows.is_empty(), tr!("There are no sound devices", "Es gibt keine Audiogeräte"));
    let (names, sources): (Vec<_>, Vec<_>) = rows.into_iter().unzip();
    let stopped = Arc::new(AtomicBool::new(false));
    let on_signal = stopped.clone();
    ctrlc::set_handler(move || on_signal.store(true, Ordering::SeqCst)).context(tr!("Ctrl+C", "Strg+C"))?;
    let mut meter = Meter::start(&sources);
    let (terminal, start) = (std::io::stdout().is_terminal(), Instant::now());
    println!("{}", tr!("in: microphones (--input), out: what outputs play, app: applications (--output); * usual device, or playing", "in: Mikrofone (--input), out: was Ausgaben abspielen, app: Anwendungen (--output); * übliches Gerät oder spielt gerade"));
    let print = |readings: &[Reading]| {
        for (name, r) in names.iter().zip(readings) {
            let filled = ((r.level + 60.0) / 60.0 * WIDTH as f32).round() as usize;
            let state = match &r.problem {
                Some(problem) => problem.lines().next().unwrap_or_default().to_string(),
                None if !r.receiving() => tr!("nothing comes", "nichts zu hören"),
                None => tr!("{:4.0} dB, at most {:4.0}", "{:4.0} dB, höchstens {:4.0}", r.level, r.most),
            };
            let name: String = name.chars().take(44).collect();
            println!("{}{name:44} {}{} {state}", if terminal { "\x1b[K" } else { "" }, "▮".repeat(filled), "▯".repeat(WIDTH - filled));
        }
    };
    while !stopped.load(Ordering::SeqCst) && args.seconds.is_none_or(|s| start.elapsed().as_secs_f64() < s) {
        std::thread::sleep(Duration::from_millis(100));
        let readings = meter.read();
        if terminal {
            print(readings);
            print!("\x1b[{}A", names.len());
            std::io::stdout().flush()?;
        }
    }
    print(meter.read()); // also for a file or another program, once
    Ok(())
}

pub fn devices() -> Result<()> {
    let devices = capture::devices();
    for (kind, title) in [
        (Kind::Microphone, tr!("Microphones (--input)", "Mikrofone (--input)")),
        (Kind::Output, tr!("Outputs (--source system --output)", "Ausgaben (--source system --output)")),
        (Kind::App, tr!("Applications with sound (--source system --output)", "Anwendungen mit Ton (--source system --output)")),
    ] {
        println!("{title}");
        for d in devices.iter().filter(|d| d.kind == kind) {
            let name = if d.name == d.id || kind == Kind::App { String::new() } else { format!("  {}", d.name) };
            println!("  {} {}{name}", if d.active { '*' } else { ' ' }, d.id);
        }
    }
    Ok(())
}
