#[macro_use(tr)]
extern crate transcribe;

mod german;
mod live_cli;
mod sessions_cli;
mod setup_cli;
mod speakers_cli;

use std::io::{IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use anyhow::{Context, Result};
use clap::{CommandFactory, FromArgMatches, Parser, Subcommand};
use transcribe::config::Config;
use transcribe::model::Transcript;
use transcribe::pipeline::Stage;
use transcribe::export::Format;
use transcribe::vocabulary::Vocabulary;
use transcribe::{identity, lang, models, store};

/// Local transcription with speaker identification.
#[derive(Parser)]
#[command(name = "tx", version)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Transcribe an audio or video file
    Transcribe {
        file: PathBuf,
        #[command(flatten)]
        choices: Choices,
        /// Do not tell speakers apart
        #[arg(long)]
        no_diarize: bool,
        #[arg(short, long, value_enum, default_value = "txt")]
        format: Format,
        /// Write the transcript to this file
        #[arg(short, long)]
        out: Option<PathBuf>,
        /// Do not store a session
        #[arg(long)]
        no_session: bool,
        /// Store the audio with the session, which tx refine needs, whatever the settings say
        #[arg(long, overrides_with = "no_keep_audio")]
        keep_audio: bool,
        /// Do not store the audio with the session
        #[arg(long)]
        no_keep_audio: bool,
    },
    /// Transcribe what is said now, until Ctrl+C; then transcribe the recording once more
    Live(live_cli::LiveArgs),
    /// The microphones, outputs and applications that `tx live` can record
    Devices,
    /// How loud all devices are, to find the right ones: speak, and play something
    Levels(live_cli::LevelsArgs),
    /// Transcribe a session's recording again, with the settings of today
    Refine {
        /// Session folder, a part of its name, or latest
        session: String,
        #[command(flatten)]
        choices: Choices,
    },
    /// Choose models for this computer, languages, and whether to store voiceprints
    Setup(setup_cli::SetupArgs),
    /// The models for speech recognition and speakers
    Models {
        #[command(subcommand)]
        command: ModelsCommand,
    },
    /// Known people and their voiceprints
    Speakers {
        /// Another database than the usual one
        #[arg(long, global = true)]
        db: Option<PathBuf>,
        #[command(subcommand)]
        command: speakers_cli::SpeakersCommand,
    },
    /// The sessions, and corrections of their transcripts
    Sessions {
        #[command(subcommand)]
        command: sessions_cli::SessionsCommand,
    },
    /// Print a session's transcript
    Export {
        /// Session folder, a part of its name, latest, or transcript.json
        session: String,
        #[arg(short, long, value_enum, default_value = "txt")]
        format: Format,
        #[arg(short, long)]
        out: Option<PathBuf>,
    },
    /// Write what makes a shell complete commands: tx completion bash > ~/.local/share/bash-completion/completions/tx
    Completion { shell: clap_complete::Shell },
    /// The version of the program
    Version,
    /// Open the desktop app
    #[cfg(feature = "gui")]
    Gui {
        /// Only show the window for a moment, to see whether it can be
        #[arg(long, hide = true)]
        smoke_test: bool,
    },
}

/// What replaces settings for once.
#[derive(clap::Args)]
pub struct Choices {
    /// Whisper model, such as small or large-v3-turbo
    #[arg(short, long)]
    model: Option<String>,
    /// Languages that may occur, separated by commas
    #[arg(short, long, value_delimiter = ',')]
    lang: Option<Vec<String>>,
    /// Number of speakers, if known; when a session with several channels is refined, on each of them
    #[arg(short = 'n', long, value_parser = clap::value_parser!(u8).range(1..))]
    speakers: Option<u8>,
    /// How different voices must be: less finds more speakers
    #[arg(long)]
    diarize_threshold: Option<f32>,
    /// auto, cpu or gpu
    #[arg(long)]
    device: Option<String>,
    /// Names and other words that occur, separated by commas, besides those of the settings
    #[arg(long)]
    vocab: Option<String>,
    /// A file with such words, one per line; "wrong -> right" corrects a word
    #[arg(long)]
    vocab_file: Option<PathBuf>,
}

impl Choices {
    /// The settings with these instead, and the number of speakers.
    fn config(self) -> Result<(Config, Option<usize>)> {
        let mut config = Config::load()?;
        config.asr.model = self.model.unwrap_or(config.asr.model);
        config.asr.languages = self.lang.unwrap_or(config.asr.languages);
        config.asr.device = self.device.unwrap_or(config.asr.device);
        config.speakers.diarize_threshold = self.diarize_threshold.unwrap_or(config.speakers.diarize_threshold);
        let file = self.vocab_file.map(|f| std::fs::read_to_string(&f).with_context(|| format!("{}", f.display()))).transpose()?;
        for text in self.vocab.into_iter().chain(file) {
            let mut all = Vocabulary { terms: config.asr.vocabulary, corrections: config.asr.corrections };
            all.add(Vocabulary::parse(&text));
            (config.asr.vocabulary, config.asr.corrections) = (all.terms, all.corrections);
        }
        Ok((config, self.speakers.map(usize::from)))
    }
}

#[derive(Subcommand)]
enum ModelsCommand {
    /// List the models and whether they are there
    List,
    /// Download models
    Download {
        /// Names as in the list, or ggml:<Whisper model>; otherwise all that the settings need
        names: Vec<String>,
    },
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("{}: {e:#}", tr!("Error", "Fehler"));
            ExitCode::FAILURE
        }
    }
}

fn run() -> Result<()> {
    transcribe::check_processor()?;
    // The app on macOS is this program under another name
    #[cfg(all(feature = "gui", target_os = "macos"))]
    if std::env::args_os().next().is_some_and(|name| Path::new(&name).ends_with("Transcribe")) {
        return transcribe::gui::run(std::env::args().any(|arg| arg == "--smoke-test"));
    }
    // Broken settings are reported by what needs them
    lang::set(&Config::load().map(|c| c.ui.language).unwrap_or_default());
    let found = german::translated(Cli::command()).get_matches();
    match Cli::from_arg_matches(&found).unwrap_or_else(|e| e.exit()).command {
        Command::Transcribe { file, choices, no_diarize, format, out, no_session, keep_audio, no_keep_audio } => {
            let (config, speakers) = choices.config()?;
            download(&models::missing(&config, !no_diarize)?)?;
            let done = store::transcribe(&file, &config, !no_diarize, speakers, &mut show)?;
            identity::summary(&done.matches).iter().chain(&done.warning).for_each(|line| eprintln!("{line}"));
            if !no_session {
                let keep_audio = keep_audio || (config.keep_file_audio && !no_keep_audio);
                let dir = store::save(&file, &done, &config, keep_audio)?;
                eprintln!("{}", tr!("Session: {}", "Sitzung: {}", dir.display()));
            }
            emit(&done.transcript, format, out.as_deref())
        }
        Command::Live(args) => live_cli::run(args),
        Command::Devices => live_cli::devices(),
        Command::Levels(args) => live_cli::levels(args),
        Command::Refine { session, choices } => {
            let (config, speakers) = choices.config()?;
            let session = sessions_cli::find(&session)?;
            download(&models::missing(&config, true)?)?;
            store::refine(&session, &config, speakers, &mut show)?.iter().for_each(|warning| eprintln!("{warning}"));
            Ok(())
        }
        Command::Setup(args) => setup_cli::run(args),
        Command::Models { command: ModelsCommand::List } => list_models(),
        Command::Models { command: ModelsCommand::Download { names } } => {
            let names = if names.is_empty() { models::missing(&Config::load()?, true)? } else { names };
            if names.is_empty() {
                eprintln!("{}", tr!("All models are there.", "Alle Modelle sind da."));
            }
            download(&names)
        }
        Command::Speakers { command, db } => speakers_cli::run(command, db),
        Command::Sessions { command } => sessions_cli::run(command),
        Command::Export { session, format, out } => emit(&Transcript::load(&store::transcript_path(&sessions_cli::find(&session)?))?, format, out.as_deref()),
        Command::Completion { shell } => {
            clap_complete::generate(shell, &mut german::translated(Cli::command()), "tx", &mut std::io::stdout());
            Ok(())
        }
        Command::Version => {
            println!("Transcribe {}", env!("CARGO_PKG_VERSION"));
            Ok(())
        }
        #[cfg(feature = "gui")]
        Command::Gui { smoke_test } => transcribe::gui::run(smoke_test),
    }
}

const WHISPER: &str = "Whisper: writes down what is said";

fn list_models() -> Result<()> {
    let needed = models::needed(&Config::load()?, true);
    let others = models::ASSETS.iter().map(|a| a.name.to_string()).filter(|name| !needed.contains(name));
    for name in needed.iter().cloned().chain(others) {
        let state = if models::is_present(&name)? { tr!("there", "da") } else if needed.contains(&name) { tr!("missing", "fehlt") } else { "-".into() };
        let size = models::size_mb(&name).map_or(String::new(), |mb| format!("{mb} MB"));
        let description = models::ASSETS.iter().find(|a| a.name == name).map_or(WHISPER, |a| a.description);
        let description = german::text(description);
        println!("{name:26} {state:8} {size:>8}  {description}");
    }
    println!("{}", tr!("Folder: {}", "Ordner: {}", models::dir()?.display()));
    Ok(())
}

fn download(names: &[String]) -> Result<()> {
    names.iter().try_for_each(|name| models::check_name(name))?;
    for name in names {
        let terminal = std::io::stderr().is_terminal();
        if !terminal {
            eprintln!("{}", tr!("Downloading {name}", "{name} wird heruntergeladen"));
        }
        let mut shown = None;
        models::download(name, &mut |done, size| {
            let text = match (100 * done).checked_div(size) {
                Some(percent) => format!("{percent:3} %"),
                None => format!("{} MB", done / 1_000_000),
            };
            if terminal && shown.as_ref() != Some(&text) {
                eprint!("\r\x1b[K{} {text}", tr!("Downloading {name}", "{name} wird heruntergeladen:"));
                std::io::stderr().flush().context("progress")?;
                shown = Some(text);
            }
            Ok(())
        })
        .inspect_err(|_| end_line(terminal))?;
        end_line(terminal);
    }
    Ok(())
}

fn end_line(terminal: bool) {
    if terminal {
        eprintln!();
    }
}

fn show(stage: Stage, share: f64) -> Result<()> {
    if std::io::stderr().is_terminal() {
        let name = match stage {
            Stage::Diarize => tr!("Finding speakers", "Sprecher werden gesucht"),
            Stage::Language => tr!("Detecting languages", "Sprachen werden erkannt"),
            Stage::Transcribe => tr!("Transcribing", "Transkription"),
            Stage::Speakers => tr!("Assigning speakers", "Sprecher werden zugeordnet"),
        };
        eprint!("\r\x1b[K{name} {:3.0} %{}", 100.0 * share, if share >= 1.0 { "\n" } else { "" });
        std::io::stderr().flush()?;
    }
    Ok(())
}

fn emit(transcript: &Transcript, format: Format, out: Option<&Path>) -> Result<()> {
    let text = format.render(transcript)?;
    match out {
        Some(path) => Ok(std::fs::write(path, text)?),
        None => Ok(std::io::stdout().write_all(text.as_bytes())?),
    }
}
