//! `tx speakers`: known people and their voiceprints.

use std::io::{IsTerminal, Write};
use std::path::PathBuf;

use anyhow::{bail, ensure, Context, Result};
use clap::Subcommand;
use transcribe::config::Config;
use transcribe::identity;
use transcribe::voiceprints::{Person, Voiceprints};

#[derive(Subcommand)]
pub enum SpeakersCommand {
    /// List the known people
    List,
    /// Name a speaker of a session and learn the voice
    Name {
        /// Session folder
        session: PathBuf,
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
    /// Learn a voice from a recording of one person alone
    Enroll {
        name: String,
        file: PathBuf,
        /// The person agreed to storing their voiceprint (GDPR Art. 9)
        #[arg(long)]
        consent: bool,
    },
    /// Compare a session's speakers with the known people again
    Identify {
        /// Session folder
        session: PathBuf,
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

pub fn run(command: SpeakersCommand, db: Option<PathBuf>) -> Result<()> {
    let config = Config { voiceprints: db, ..Config::load()? };
    let db = Voiceprints::open(&config.voiceprints()?)?;
    let person = |name: &str| -> Result<Person> { db.find(name)?.with_context(|| format!("Unknown person: {name}")) };
    match command {
        SpeakersCommand::List => {
            for p in db.persons()? {
                let consent = p.consent_at.as_deref().and_then(|c| c.get(..10)).map_or("no consent".into(), |day| format!("agreed {day}"));
                println!("{:24} {:3} voiceprints  {consent}", p.name, db.count(p.id)?);
            }
        }
        SpeakersCommand::Name { session, speaker, name, consent, no_enroll } => {
            let added = identity::name_speaker(&session, &speaker, &name, consent, &config, (!no_enroll).then_some(&db))?;
            println!("{speaker} is now {name}; {added} new voiceprints");
        }
        SpeakersCommand::Enroll { name, file, consent } => {
            let added = identity::enroll_file(&db, &name, &file, consent, &config)?;
            println!("{name}: {added} new voiceprints");
        }
        SpeakersCommand::Identify { session } => {
            for s in identity::identify_session(&session, &config, &db)?.speakers {
                let suggestion = s.suggestion.map(|name| format!("  perhaps {name}")).unwrap_or_default();
                let score = s.score.map(|score| format!("  score {score:.2}")).unwrap_or_default();
                println!("{:4} {}{suggestion}{score}", s.id, s.label);
            }
        }
        SpeakersCommand::Consent { name, revoke } => {
            db.set_consent(person(&name)?.id, !revoke)?;
            println!("{}", if revoke { format!("Consent withdrawn, voiceprints of {name} deleted") } else { format!("Consent of {name} recorded") });
        }
        SpeakersCommand::Rename { old, new } => db.rename(person(&old)?.id, &new)?,
        SpeakersCommand::Merge { keep, drop } => db.merge(person(&keep)?.id, person(&drop)?.id)?,
        SpeakersCommand::Delete { name, yes } => {
            let p = person(&name)?;
            if !yes {
                ensure!(std::io::stdin().is_terminal(), "Use --yes to delete without being asked");
                eprint!("Delete {name} and all voiceprints? [y/N] ");
                std::io::stderr().flush()?;
                let mut answer = String::new();
                std::io::stdin().read_line(&mut answer)?;
                if !answer.trim().eq_ignore_ascii_case("y") {
                    bail!("Nothing deleted");
                }
            }
            db.delete(p.id)?;
            println!("{name} deleted");
        }
        SpeakersCommand::Export { out, names } => println!("{} voiceprints written", db.export(&out, &names)?),
        SpeakersCommand::Import { file } => {
            let (people, added) = db.import(&file, config.speakers.max_exemplars_per_person)?;
            println!("{people} people, {added} new voiceprints");
        }
    }
    Ok(())
}
