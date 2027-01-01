//! `tx live` and `tx devices`.

use std::io::{IsTerminal, Write};
use std::path::PathBuf;

use anyhow::{Context, Result};
use transcribe::config::Config;
use transcribe::export::{clock, Format};
use transcribe::live::capture::{self, Kind, Source};
use transcribe::live::{self, Control, Event, Plan, MICROPHONE, SYSTEM};
use transcribe::model::{Segment, Speaker, Transcript};
use transcribe::{models, store};

#[derive(clap::Args)]
pub struct LiveArgs {
    /// What to record: the microphone, what the computer plays, or both (calls)
    #[arg(short = 'S', long, value_enum, default_value = "mic")]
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
    /// Whisper model, such as small or large-v3-turbo
    #[arg(short, long)]
    model: Option<String>,
    /// Languages that may occur, separated by commas
    #[arg(short, long, value_delimiter = ',')]
    lang: Option<Vec<String>>,
    /// Number of speakers, if known
    #[arg(short, long, value_parser = clap::value_parser!(u8).range(1..))]
    speakers: Option<u8>,
    /// auto, cpu or gpu
    #[arg(long)]
    device: Option<String>,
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
}

#[derive(Clone, Copy, clap::ValueEnum)]
enum What {
    Mic,
    System,
    Both,
}

pub fn run(args: LiveArgs) -> Result<()> {
    let mut config = Config::load()?;
    config.asr.model = args.model.unwrap_or(config.asr.model);
    config.asr.languages = args.lang.unwrap_or(config.asr.languages);
    config.asr.device = args.device.unwrap_or(config.asr.device);
    config.live.refine &= !args.no_refine;
    crate::download(&models::missing(&config, !args.no_diarize)?)?;
    let microphone = (MICROPHONE.to_string(), Source::Microphone(args.input));
    let system = (SYSTEM.to_string(), Source::output(args.output));
    let sources = match (args.file, args.source) {
        (Some(file), _) => vec![("file".into(), Source::File(file))],
        (None, What::Mic) => vec![microphone],
        (None, What::System) => vec![system],
        (None, What::Both) => vec![microphone, system],
    };
    let plan = Plan { sources, mix: args.mix, title: args.name, speakers: args.speakers.map(usize::from), diarize: !args.no_diarize };
    let (control, inbox) = Control::new();
    let on_signal = control.clone();
    ctrlc::set_handler(move || if on_signal.is_stopped() { on_signal.cancel() } else { on_signal.stop() }).context("Ctrl+C")?;
    eprintln!("Loading models; recording already. Ctrl+C stops.");
    let mut view = View { terminal: std::io::stderr().is_terminal(), speakers: Vec::new(), partial: vec![String::new(); plan.sources.len()], levels: vec![-60.0; plan.sources.len()] };
    let dir = live::run(&plan, &config, &control, inbox, |event| view.show(event))?;
    view.clear();
    eprintln!("Session: {}", dir.display());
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
            Event::Running(_) => self.line("Transcribing"),
            Event::Partial(channel, settled, pending) => self.partial[channel] = format!("{settled} {pending}").trim().to_string(),
            Event::Level(channel, level) => self.levels[channel] = level,
            Event::Line(segment) => self.line(&self.of(&segment)),
            Event::Removed(_) => self.line("(The last line of the microphone was an echo)"),
            Event::Speaker(speaker) => {
                match &speaker.suggestion {
                    Some(name) => self.line(&format!("({} might be {name})", speaker.label)),
                    None if self.speakers.iter().any(|s| s.id == speaker.id) => self.line(&format!("(Speaker {} is {})", speaker.id.trim_start_matches('S'), speaker.label)),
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
            let meters: Vec<String> = self.levels.iter().map(|l| "▁▂▃▄▅▆▇█".chars().nth(((l + 60.0) / 60.0 * 7.99) as usize).unwrap_or('█').to_string()).collect();
            let partial = self.partial.iter().filter(|p| !p.is_empty()).cloned().collect::<Vec<_>>().join(" | ");
            // The end of it, on one line
            let skip = partial.chars().count().saturating_sub(70);
            eprint!("\r\x1b[K{} {}", meters.join(""), partial.chars().skip(skip).collect::<String>());
            let _ = std::io::stderr().flush();
        }
    }

    fn of(&self, segment: &Segment) -> String {
        let speaker = segment.speaker_id.as_deref().map(|id| {
            let label = self.speakers.iter().find(|s| s.id == id).map_or(id, |s| &s.label);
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

pub fn devices() -> Result<()> {
    let devices = capture::devices();
    for (kind, title) in [(Kind::Microphone, "Microphones (--input)"), (Kind::Output, "Outputs (--source system --output)"), (Kind::App, "Applications with sound (--source system --output)")] {
        println!("{title}");
        for d in devices.iter().filter(|d| d.kind == kind) {
            let name = if d.name == d.id || kind == Kind::App { String::new() } else { format!("  {}", d.name) };
            println!("  {} {}{name}", if d.active { '*' } else { ' ' }, d.id);
        }
    }
    Ok(())
}
