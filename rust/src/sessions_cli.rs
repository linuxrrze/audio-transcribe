//! `tx sessions`: the sessions, and corrections of their transcripts.

use std::path::{Path, PathBuf};

use anyhow::{bail, ensure, Context, Result};
use clap::Subcommand;
use transcribe::config::Config;
use transcribe::export::clock;
use transcribe::model::Transcript;
use transcribe::{editing, identity, lang, store};

#[derive(Subcommand)]
pub enum SessionsCommand {
    /// List the sessions, newest first
    List,
    /// A session's speakers: lines, words, time, and the first line
    Speakers {
        /// Session folder, a part of its name, or latest
        session: String,
    },
    /// Rename a speaker, without learning the voice (for that: tx speakers name)
    Rename {
        /// Session folder, a part of its name, or latest
        session: String,
        /// The speaker in the session, such as S2, or the name
        speaker: String,
        name: String,
    },
    /// Join speakers who are the same person
    Merge {
        /// Session folder, a part of its name, or latest
        session: String,
        /// The speaker who stays (S2, or the name)
        keep: String,
        /// Those who become this speaker
        #[arg(required = true)]
        drop: Vec<String>,
    },
    /// Give lines to another speaker: tx sessions assign latest 20:22-24:27 Carlos --from Justus
    Assign {
        /// Session folder, a part of its name, or latest
        session: String,
        /// When the line starts (24:10, 1:02:03, or seconds), or from when to when (20:22-24:27)
        time: String,
        /// The speaker (S2, or the name); a new name makes a new speaker
        speaker: String,
        /// Only this speaker's lines
        #[arg(long)]
        from: Option<String>,
    },
    /// Correct the text of a line; words that stay keep their times
    Edit {
        /// Session folder, a part of its name, or latest
        session: String,
        /// When the line starts (24:10)
        time: String,
        /// The new text. | starts a new line; without any text the line is deleted
        text: String,
    },
}

/// A session by its folder, by a part of the folder's name, or the latest.
pub fn find(session: &str) -> Result<PathBuf> {
    if Path::new(session).exists() {
        return Ok(session.into());
    }
    let root = Config::load()?.sessions_dir()?;
    choose(session, store::list(&root)).with_context(|| tr!("in {}", "in {}", root.display()))
}

fn choose(session: &str, all: Vec<PathBuf>) -> Result<PathBuf> {
    let name = |p: &PathBuf| p.file_name().unwrap_or_default().to_string_lossy().into_owned();
    if session == "latest" {
        return all.into_iter().next().context(tr!("There are no sessions", "Es gibt keine Sitzungen"));
    }
    if let Some(whole) = all.iter().find(|p| name(p) == session) {
        return Ok(whole.clone());
    }
    let mut found: Vec<PathBuf> = all.into_iter().filter(|p| !session.is_empty() && name(p).contains(session)).collect();
    match found.len() {
        1 => Ok(found.remove(0)),
        0 => bail!(tr!("There is no session {session:?}", "Es gibt keine Sitzung {session:?}")),
        _ => bail!(tr!("Several sessions have {session:?} in their name: {}", "Mehrere Sitzungen haben {session:?} im Namen: {}", found.iter().map(name).collect::<Vec<_>>().join(", "))),
    }
}

/// 1:02:03, 24:10, 00:24:10, or seconds.
fn seconds(text: &str) -> Result<f64> {
    let part = |p: &str| p.trim().parse::<f64>().ok().filter(|v| v.is_finite() && *v >= 0.0);
    text.split(':').map(part).try_fold(0.0, |all, p| Some(all * 60.0 + p?)).with_context(|| tr!("Not a time: {text:?}", "Keine Zeit: {text:?}"))
}

fn speaker(t: &Transcript, name: &str) -> Option<String> {
    // also as they are shown: "Sprecher 2"
    let same = |s: &&transcribe::model::Speaker| [&s.label, &lang::label(&s.label)].iter().any(|l| l.to_lowercase() == name.to_lowercase());
    t.speakers.iter().find(|s| s.id == name).or(t.speakers.iter().find(same)).map(|s| s.id.clone())
}

fn known(t: &Transcript, name: &str) -> Result<String> {
    let all = || t.speakers.iter().map(|s| format!("{} ({})", s.id, lang::label(&s.label))).collect::<Vec<_>>().join(", ");
    speaker(t, name).with_context(|| tr!("There is no speaker {name:?}, but: {}", "Es gibt keinen Sprecher {name:?}, sondern: {}", all()))
}

/// The lines that start in this second, as it is shown, or else what is said then; for a
/// range all that start in it.
fn lines(t: &Transcript, time: &str, from: Option<&str>) -> Result<Vec<String>> {
    let whole = |s: f64| s.floor();
    let mut found: Vec<_> = if let Some((a, b)) = time.split_once('-') {
        let (a, b) = (seconds(a)?, seconds(b)?);
        t.segments.iter().filter(|s| a <= s.t0 && s.t0 < whole(b) + 1.0).collect()
    } else {
        let at = seconds(time)?;
        let starting: Vec<_> = t.segments.iter().filter(|s| whole(s.t0) == whole(at)).collect();
        if starting.is_empty() { t.segments.iter().filter(|s| s.t0 <= at && at < s.t1).collect() } else { starting }
    };
    if let Some(from) = from {
        let id = known(t, from)?;
        found.retain(|s| s.speaker_id.as_ref() == Some(&id));
    }
    ensure!(!found.is_empty(), tr!("There is no such line at {time}", "Bei {time} gibt es keine solche Zeile"));
    Ok(found.iter().map(|s| s.id.clone()).collect())
}

/// The one line meant by a time. Several can start in the same second: then the exact start
/// decides.
fn one_line(t: &Transcript, time: &str) -> Result<String> {
    let mut found = lines(t, time, None)?;
    if found.len() > 1 {
        let start = |id: &String| t.segments.iter().find(|s| s.id == *id).map_or(0.0, |s| s.t0);
        ensure!(time.contains('.'), tr!("Several lines start at {time}. Choose by the exact start: {}", "Mehrere Zeilen beginnen bei {time}. Wählen Sie nach dem genauen Beginn: {}", found.iter().map(|id| format!("{:.2}", start(id))).collect::<Vec<_>>().join(", ")));
        let at = seconds(time)?;
        found.sort_by(|a, b| (start(a) - at).abs().total_cmp(&(start(b) - at).abs()));
    }
    Ok(found.remove(0))
}

/// Shows the lines that are new or different.
fn show(before: &Transcript, dir: &Path) -> Result<()> {
    let now = load(dir)?;
    for s in now.segments.iter().filter(|s| !before.segments.contains(s)) {
        let who = s.speaker_id.as_ref().map(|id| format!("{}: ", lang::label(&now.speaker_label(id)))).unwrap_or_default();
        println!("[{}] {who}{}", clock(s.t0), s.text());
    }
    Ok(())
}

fn load(dir: &Path) -> Result<Transcript> {
    store::load_numbered(&store::transcript_path(dir))
}

pub fn run(command: SessionsCommand) -> Result<()> {
    match command {
        SessionsCommand::List => {
            for s in store::list(&Config::load()?.sessions_dir()?).iter().filter_map(|dir| store::info(dir)) {
                let name = s.path.file_name().unwrap_or_default().to_string_lossy().into_owned();
                println!("{}", tr!("{name:48} {}  {:2} speakers  {}", "{name:48} {}  {:2} Sprecher  {}", clock(s.seconds), s.speakers, s.title));
            }
        }
        SessionsCommand::Speakers { session } => {
            let t = load(&find(&session)?)?;
            for s in &t.speakers {
                let own: Vec<_> = t.segments.iter().filter(|x| x.speaker_id.as_ref() == Some(&s.id)).collect();
                let words: usize = own.iter().map(|x| x.words.len()).sum();
                let first = own.first().map(|x| format!("[{}] {}", clock(x.t0), x.text().chars().take(50).collect::<String>())).unwrap_or_default();
                let suggestion = s.suggestion.as_ref().map(|n| format!(" ({n}?)")).unwrap_or_default();
                println!("{}", tr!("{:4} {:24} {:4} lines {words:6} words  {}  {first}", "{:4} {:24} {:4} Zeilen {words:6} Wörter  {}  {first}", s.id, format!("{}{suggestion}", lang::label(&s.label)), own.len(), clock(t.seconds_of(&s.id))));
            }
        }
        SessionsCommand::Rename { session, speaker, name } => {
            let dir = find(&session)?;
            let id = known(&load(&dir)?, &speaker)?;
            identity::name_speaker(&dir, &id, &name, false, &Config::load()?, None)?;
            println!("{}", tr!("{id} is now {}", "{id} ist jetzt {}", name.trim()));
        }
        SessionsCommand::Merge { session, keep, drop } => {
            let dir = find(&session)?;
            let t = load(&dir)?;
            let keep = known(&t, &keep)?;
            let drop = drop.iter().map(|d| known(&t, d)).collect::<Result<Vec<_>>>()?;
            ensure!(!drop.contains(&keep), tr!("{keep} cannot join itself", "{keep} kann nicht mit sich selbst zusammengeführt werden"));
            for id in drop {
                editing::session(&dir, |t| editing::join(t, &keep, &id))?;
                println!("{}", tr!("{id} is now {keep} ({})", "{id} ist jetzt {keep} ({})", lang::label(&t.speaker_label(&keep))));
            }
        }
        SessionsCommand::Assign { session, time, speaker: name, from } => {
            let dir = find(&session)?;
            let before = load(&dir)?;
            let lines = lines(&before, &time, from.as_deref())?;
            editing::session(&dir, |t| match speaker(t, &name) {
                Some(id) => editing::assign(t, &lines, &id),
                None => editing::assign_new(t, &lines, &name),
            })?;
            if speaker(&before, &name).is_none() {
                println!("{}", tr!("New speaker: {}", "Neuer Sprecher: {}", name.trim()));
            }
            show(&before, &dir)?;
        }
        SessionsCommand::Edit { session, time, text } => {
            let dir = find(&session)?;
            let before = load(&dir)?;
            let line = one_line(&before, &time)?;
            editing::session(&dir, |t| editing::set_text(t, &line, &text.replace('|', "\n")))?;
            if text.replace('|', " ").trim().is_empty() {
                println!("{}", tr!("The line is deleted", "Die Zeile ist gelöscht"));
            }
            show(&before, &dir)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use transcribe::model::{Segment, Speaker};

    fn transcript() -> Transcript {
        let segment = |id: &str, speaker: &str, t0: f64| Segment { t0, t1: t0 + 5.0, words: Vec::new(), speaker_id: Some(speaker.into()), lang: None, channel_id: "default".into(), id: id.into() };
        let speaker = |id: &str, label: &str| Speaker { id: id.into(), label: label.into(), person_id: None, confirmed: false, suggestion: None, score: None };
        Transcript::new(vec![segment("a", "S1", 10.2), segment("b", "S2", 10.8), segment("c", "S1", 70.0)], vec![speaker("S1", "Anna"), speaker("S2", "Speaker 2")], Default::default())
    }

    #[test]
    fn times_are_read() {
        for (text, expected) in [("1:02:03", 3723.0), ("24:10", 1450.0), ("00:24:10", 1450.0), ("1450.5", 1450.5)] {
            assert_eq!(seconds(text).unwrap(), expected);
        }
        assert!(seconds("x").is_err() && seconds("").is_err() && seconds("1:-2").is_err() && seconds("inf").is_err());
    }

    #[test]
    fn lines_are_found_by_time_and_speaker() {
        let t = transcript();
        assert_eq!(lines(&t, "0:10", None).unwrap(), ["a", "b"]);
        assert_eq!(lines(&t, "0:10", Some("anna")).unwrap(), ["a"]);
        assert_eq!(lines(&t, "1:12", None).unwrap(), ["c"]); // is being said then
        assert_eq!(lines(&t, "0:10-1:10", None).unwrap(), ["a", "b", "c"]);
        assert!(lines(&t, "5:00", None).is_err() && lines(&t, "0:10", Some("Ben")).is_err());
        assert_eq!(one_line(&t, "10.75").unwrap(), "b");
        assert!(one_line(&t, "0:10").unwrap_err().to_string().contains("10.20, 10.80"));
    }

    #[test]
    fn sessions_are_found_by_a_part_of_their_name() {
        let all: Vec<PathBuf> = ["/s/2027-01-02_talk", "/s/2027-01-01_talk-2", "/s/2026_call"].map(PathBuf::from).into();
        let found = |name: &str| choose(name, all.clone()).ok().map(|p| p.to_string_lossy().into_owned());
        assert_eq!((found("latest").unwrap().as_str(), found("call").unwrap().as_str(), found("2027-01-02_talk").unwrap().as_str()), ("/s/2027-01-02_talk", "/s/2026_call", "/s/2027-01-02_talk"));
        assert!(found("talk").is_none() && found("nothing").is_none() && found("").is_none() && choose("latest", Vec::new()).is_err());
    }
}
