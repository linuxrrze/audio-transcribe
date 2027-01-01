//! `tx speakers`: known people and their voiceprints.

use std::io::{IsTerminal, Write};
use std::path::PathBuf;

use anyhow::{bail, ensure, Context, Result};
use clap::Subcommand;
use transcribe::config::Config;
use transcribe::live::capture::{record_for, Source};
use transcribe::voiceprints::{Person, Voiceprints};
use transcribe::{audio, identity, lang, models};

use crate::sessions_cli::find;

#[derive(Subcommand)]
pub enum SpeakersCommand {
    /// List the known people
    List,
    /// Add a person; their voice can be learnt later
    Add {
        name: String,
        /// The person agreed to storing their voiceprint (GDPR Art. 9)
        #[arg(long)]
        consent: bool,
    },
    /// Name a speaker of a session and learn the voice
    Name {
        /// Session folder, a part of its name, or latest
        session: String,
        /// The speaker in the session, such as S2
        speaker: String,
        name: String,
        /// The person agreed to storing their voiceprint (GDPR Art. 9)
        #[arg(long)]
        consent: bool,
        /// Only name the speaker, do not learn the voice
        #[arg(long)]
        no_enroll: bool,
    },
    /// Learn a voice from a recording of one person alone, or from the microphone
    Enroll {
        name: String,
        #[arg(long, required_unless_present = "record", conflicts_with = "record")]
        file: Option<PathBuf>,
        /// Record this many seconds from the microphone
        #[arg(long, value_parser = clap::value_parser!(u16).range(5..=600))]
        record: Option<u16>,
        /// Microphone (see `tx devices`)
        #[arg(short, long, requires = "record")]
        input: Option<String>,
        /// The person agreed to storing their voiceprint (GDPR Art. 9)
        #[arg(long)]
        consent: bool,
    },
    /// Compare a session's speakers with the known people again
    Identify {
        /// Session folder, a part of its name, or latest
        session: String,
    },
    /// Record a person's consent to storing their voiceprint, or its withdrawal
    Consent {
        name: String,
        /// Withdraw the consent: deletes all the person's voiceprints
        #[arg(long)]
        revoke: bool,
    },
    /// Rename a person
    Rename { old: String, new: String },
    /// Move all voiceprints of DROP to KEEP and delete DROP
    Merge { keep: String, drop: String },
    /// Delete a person and all their voiceprints
    Delete {
        name: String,
        /// Do not ask
        #[arg(short, long)]
        yes: bool,
    },
    /// Write people and voiceprints to a file (not encrypted: keep it safe)
    Export {
        out: PathBuf,
        /// Only this person; may be repeated
        #[arg(long = "name")]
        names: Vec<String>,
    },
    /// Add the people and voiceprints of an export
    Import { file: PathBuf },
}

fn from_microphone(seconds: f64, device: Option<String>) -> Result<Vec<f32>> {
    eprintln!("{}", tr!("Recording for {seconds:.0} seconds: please speak as usual.", "Aufnahme für {seconds:.0} Sekunden: Bitte sprechen Sie wie gewohnt."));
    let terminal = std::io::stderr().is_terminal();
    let samples = record_for(&Source::Microphone(device), seconds, |share, level| {
        if terminal {
            eprint!("\r\x1b[K{} {}", crate::live_cli::small_meter(level), tr!("{:.0} s left", "noch {:.0} s", seconds * (1.0 - share)));
            std::io::stderr().flush()?;
        }
        Ok(())
    });
    if terminal {
        eprintln!();
    }
    samples
}

pub fn run(command: SpeakersCommand, db: Option<PathBuf>) -> Result<()> {
    let config = Config { voiceprints: db, ..Config::load()? };
    let db = Voiceprints::of(&config)?;
    let person = |name: &str| -> Result<Person> { db.find(name)?.with_context(|| tr!("Unknown person: {name}", "Unbekannte Person: {name}")) };
    match command {
        SpeakersCommand::List => {
            for p in db.persons()? {
                let consent = p.consent_at.as_deref().and_then(|c| c.get(..10)).map_or_else(|| tr!("no consent", "keine Zustimmung"), |day| tr!("agreed {day}", "zugestimmt {day}"));
                println!("{}", tr!("{:24} {:3} voiceprints  {consent}", "{:24} {:3} Stimmabdrücke  {consent}", p.name, db.count(p.id)?));
            }
        }
        SpeakersCommand::Name { session, speaker, name, consent, no_enroll } => {
            let added = identity::name_speaker(&find(&session)?, &speaker, &name, consent, &config, (!no_enroll).then_some(&db))?;
            println!("{}", tr!("{speaker} is now {name}; {added} new voiceprints", "{speaker} ist jetzt {name}; {added} neue Stimmabdrücke"));
        }
        SpeakersCommand::Add { name, consent } => {
            db.add_person(&name, consent)?;
            println!("{}", tr!("{} added", "{} hinzugefügt", name.trim()));
        }
        SpeakersCommand::Enroll { name, file, record, input, consent } => {
            // Nobody is to speak for nothing
            identity::may_learn(&db, &name, consent, &config.speakers)?;
            crate::download(&models::missing(&config, true)?)?;
            let (samples, source) = match (file, record) {
                (Some(file), _) => (audio::load(&file)?, file.to_string_lossy().into_owned()),
                (None, seconds) => (from_microphone(seconds.unwrap_or(20).into(), input)?, "mic".into()),
            };
            let added = identity::enroll_recording(&db, &name, &samples, &source, consent, &config)?;
            println!("{}", tr!("{name}: {added} new voiceprints", "{name}: {added} neue Stimmabdrücke"));
        }
        SpeakersCommand::Identify { session } => {
            for s in identity::identify_session(&find(&session)?, &config, &db)?.speakers {
                let suggestion = s.suggestion.map(|name| tr!("  perhaps {name}", "  vielleicht {name}")).unwrap_or_default();
                let score = s.score.map(|score| tr!("  score {score:.2}", "  Ähnlichkeit {score:.2}")).unwrap_or_default();
                println!("{:4} {}{suggestion}{score}", s.id, lang::label(&s.label));
            }
        }
        SpeakersCommand::Consent { name, revoke } => {
            db.set_consent(person(&name)?.id, !revoke)?;
            println!("{}", if revoke { tr!("Consent withdrawn, voiceprints of {name} deleted", "Zustimmung widerrufen, Stimmabdrücke von {name} gelöscht") } else { tr!("Consent of {name} recorded", "Zustimmung von {name} eingetragen") });
        }
        SpeakersCommand::Rename { old, new } => db.rename(person(&old)?.id, &new)?,
        SpeakersCommand::Merge { keep, drop } => db.merge(person(&keep)?.id, person(&drop)?.id)?,
        SpeakersCommand::Delete { name, yes } => {
            let p = person(&name)?;
            if !yes {
                ensure!(std::io::stdin().is_terminal(), tr!("Use --yes to delete without being asked", "Mit --yes wird ohne Rückfrage gelöscht"));
                eprint!("{} ", tr!("Delete {name} and all voiceprints? [y/N]", "{name} und alle Stimmabdrücke löschen? [j/N]"));
                std::io::stderr().flush()?;
                let mut answer = String::new();
                std::io::stdin().read_line(&mut answer)?;
                if crate::setup_cli::means_yes(&answer) != Some(true) {
                    bail!(tr!("Nothing deleted", "Nichts gelöscht"));
                }
            }
            db.delete(p.id)?;
            println!("{}", tr!("{name} deleted", "{name} gelöscht"));
        }
        SpeakersCommand::Export { out, names } => println!("{}", tr!("{} voiceprints written", "{} Stimmabdrücke geschrieben", db.export(&out, &names)?)),
        SpeakersCommand::Import { file } => {
            let (people, added) = db.import(&file, config.speakers.max_exemplars_per_person)?;
            println!("{}", tr!("{people} people, {added} new voiceprints", "{people} Personen, {added} neue Stimmabdrücke"));
        }
    }
    Ok(())
}
