use std::io::{IsTerminal, Write};
use std::path::{Path, PathBuf};

use anyhow::Result;
use clap::{Parser, Subcommand, ValueEnum};
use transcribe::config::Config;
use transcribe::model::Transcript;
use transcribe::pipeline::Stage;
use transcribe::{export, store};

/// Local transcription with speaker identification.
#[derive(Parser)]
#[command(name = "tx", version)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Clone, Copy, ValueEnum)]
enum Format {
    Txt,
    Json,
}

#[derive(Subcommand)]
enum Command {
    /// Transcribe an audio or video file
    Transcribe {
        file: PathBuf,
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
        #[arg(short, long, value_enum, default_value = "txt")]
        format: Format,
        /// Write the transcript to this file
        #[arg(short, long)]
        out: Option<PathBuf>,
        /// Do not store a session
        #[arg(long)]
        no_save_session: bool,
    },
    /// List the sessions
    Sessions,
    /// Print a session's transcript
    Export {
        /// Session folder or transcript.json
        session: PathBuf,
        #[arg(short, long, value_enum, default_value = "txt")]
        format: Format,
        #[arg(short, long)]
        out: Option<PathBuf>,
    },
    /// Open the desktop app
    #[cfg(feature = "gui")]
    Gui,
}

fn main() -> Result<()> {
    match Cli::parse().command {
        Command::Transcribe { file, model, lang, speakers, device, no_diarize, format, out, no_save_session } => {
            let mut config = Config::load()?;
            config.asr.model = model.unwrap_or(config.asr.model);
            config.asr.languages = lang.unwrap_or(config.asr.languages);
            config.asr.device = device.unwrap_or(config.asr.device);
            let (samples, transcript) = store::transcribe(&file, &config, !no_diarize, speakers.map(usize::from), &mut show)?;
            if !no_save_session {
                let dir = store::save(&file, &samples, &transcript, &config, config.keep_file_audio)?;
                eprintln!("Session: {}", dir.display());
            }
            emit(&transcript, format, out.as_deref())
        }
        Command::Sessions => {
            for dir in store::list(&Config::load()?.sessions_dir()?) {
                println!("{}", dir.display());
            }
            Ok(())
        }
        Command::Export { session, format, out } => emit(&Transcript::load(&store::transcript_path(&session))?, format, out.as_deref()),
        #[cfg(feature = "gui")]
        Command::Gui => transcribe::gui::run(),
    }
}

fn show(stage: Stage, share: f64) -> Result<()> {
    if std::io::stderr().is_terminal() {
        let name = match stage {
            Stage::Diarize => "Finding speakers",
            Stage::Language => "Detecting languages",
            Stage::Transcribe => "Transcribing",
            Stage::Speakers => "Assigning speakers",
        };
        eprint!("\r\x1b[K{name} {:3.0} %{}", 100.0 * share, if share >= 1.0 { "\n" } else { "" });
        std::io::stderr().flush()?;
    }
    Ok(())
}

fn emit(transcript: &Transcript, format: Format, out: Option<&Path>) -> Result<()> {
    let text = match format {
        Format::Txt => export::txt(transcript),
        Format::Json => export::json(transcript)?,
    };
    match out {
        Some(path) => Ok(std::fs::write(path, text)?),
        None => Ok(std::io::stdout().write_all(text.as_bytes())?),
    }
}
