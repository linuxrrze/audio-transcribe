//! `tx setup`: asks what the window asks at the first start.

use std::io::{IsTerminal, Write};

use anyhow::{bail, Result};
use transcribe::config::Config;
use transcribe::setup::{self, Profile, PROFILES};
use transcribe::models;

#[derive(clap::Args)]
pub struct SetupArgs {
    /// Models: fast, balanced or accurate
    #[arg(long, value_parser = ["fast", "balanced", "accurate"])]
    profile: Option<String>,
    /// Spoken languages, separated by commas
    #[arg(short, long, value_delimiter = ',')]
    lang: Option<Vec<String>>,
    /// Language of the window
    #[arg(long, value_parser = ["auto", "en", "de"])]
    ui_language: Option<String>,
    /// Store voiceprints and recognise known people
    #[arg(long, overrides_with = "no_voiceprints")]
    voiceprints: bool,
    /// Store no voiceprints
    #[arg(long)]
    no_voiceprints: bool,
    /// Download the models now
    #[arg(long, overrides_with = "no_download")]
    download: bool,
    /// Do not download the models now
    #[arg(long)]
    no_download: bool,
    /// Ask nothing: what is not given is as recommended
    #[arg(short, long)]
    yes: bool,
}

/// What the user types, or `usual` for nothing. Asks again until `accept` takes it.
fn ask<T>(question: &str, usual: &str, accept: impl Fn(&str) -> Option<T>) -> Result<T> {
    loop {
        eprint!("{question} [{usual}] ");
        std::io::stderr().flush()?;
        let mut answer = String::new();
        if std::io::stdin().read_line(&mut answer)? == 0 {
            bail!("Nothing changed");
        }
        let answer = answer.trim();
        if let Some(value) = accept(if answer.is_empty() { usual } else { answer }) {
            return Ok(value);
        }
    }
}

fn yes_or_no(question: &str, usual: bool) -> Result<bool> {
    ask(&format!("{question} (y/n)"), if usual { "y" } else { "n" }, |a| match a.to_lowercase().as_str() {
        "y" | "yes" => Some(true),
        "n" | "no" => Some(false),
        _ => None,
    })
}

fn languages(text: &str) -> Option<Vec<String>> {
    let all: Vec<String> = text.split(',').map(|l| l.trim().to_lowercase()).filter(|l| !l.is_empty()).collect();
    (!all.is_empty() && all.iter().all(|l| transcribe::asr::knows(l))).then_some(all)
}

pub fn run(args: SetupArgs) -> Result<()> {
    let asking = !args.yes && std::io::stdin().is_terminal();
    let mut config = Config::load()?;
    let first = config.file.as_ref().is_some_and(|f| !f.exists());
    let recommended = setup::recommended();
    let profile = match args.profile {
        Some(name) => Profile::find(&name),
        None if asking => {
            eprintln!("This computer has {} processor cores.", setup::cores());
            if !first {
                eprintln!("  0  as it is ({})", config.asr.model);
            }
            for (i, p) in PROFILES.iter().enumerate() {
                let mark = if p == recommended { " (recommended)" } else { "" };
                eprintln!("  {}  {:9} {}, {}{mark}", i + 1, p.name, p.about, p.size(&config));
            }
            let usual = if first { Some(recommended) } else { Profile::of(&config) };
            let usual = usual.and_then(|u| PROFILES.iter().position(|p| p == u)).map_or(0, |i| i + 1);
            ask("Models", &usual.to_string(), |a| match a.parse::<usize>() {
                Ok(0) if !first => Some(None),
                Ok(n) if (1..=PROFILES.len()).contains(&n) => Some(Some(&PROFILES[n - 1])),
                _ => None,
            })?
        }
        None => first.then_some(recommended),
    };
    profile.into_iter().for_each(|p| p.apply(&mut config));
    match args.lang {
        Some(lang) => match languages(&lang.join(",")) {
            Some(all) => config.asr.languages = all,
            None => bail!("Unknown language among {}", lang.join(", ")),
        },
        None if asking => config.asr.languages = ask("Spoken languages, such as de,en", &config.asr.languages.join(","), languages)?,
        None => {}
    }
    match args.ui_language {
        Some(language) => config.ui.language = language,
        None if asking => config.ui.language = ask("Language of the window (auto, en, de)", &config.ui.language.clone(), |a| ["auto", "en", "de"].contains(&a).then(|| a.to_string()))?,
        None => {}
    }
    let store = match (args.voiceprints, args.no_voiceprints) {
        (true, _) => Some(true),
        (_, true) => Some(false),
        _ if asking => {
            eprintln!("Voiceprints are biometric data: they stay on this computer, need the person's consent and can be deleted at any time.");
            Some(yes_or_no("Store voiceprints and recognise known people?", config.speakers.store_voiceprints)?)
        }
        _ => None,
    };
    if let Some(store) = store {
        (config.speakers.store_voiceprints, config.speakers.identify_known) = (store, store);
    }
    config.save()?;
    config.file.iter().for_each(|f| eprintln!("Saved in {}", f.display()));

    let missing = models::missing(&config, true)?;
    if missing.is_empty() {
        eprintln!("All models are there.");
        return Ok(());
    }
    let size = models::total_size(&missing).map(|s| format!(" ({s})")).unwrap_or_default();
    let now = match (args.download, args.no_download) {
        (true, _) => true,
        (_, true) => false,
        _ => !asking || yes_or_no(&format!("Download {} models now{size}?", missing.len()), true)?,
    };
    if now {
        crate::download(&missing)
    } else {
        eprintln!("They are downloaded when they are needed, or by tx models download.");
        Ok(())
    }
}
