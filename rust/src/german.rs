//! The command line's help in German.

use clap::{Arg, ArgAction, Command};
use transcribe::lang;

/// A text of the table below in the language of the program.
pub fn text(english: &str) -> &str {
    if lang::german() { find(english).unwrap_or(english) } else { english }
}

fn find(english: &str) -> Option<&'static str> {
    TEXTS.iter().find(|t| t.0 == english).map(|t| t.1)
}

pub fn translated(command: Command) -> Command {
    if lang::german() { in_german(command) } else { command }
}

fn in_german(command: Command) -> Command {
    let has_version = command.get_version().is_some();
    let about = command.get_about().map(|a| a.to_string());
    let mut command = command
        .help_template("{about-with-newline}\nAufruf: {usage}\n\n{all-args}")
        .subcommand_help_heading("Befehle")
        .disable_help_flag(true)
        .disable_help_subcommand(true)
        .disable_version_flag(true)
        .mut_args(argument)
        .arg(Arg::new("help").short('h').long("help").action(ArgAction::Help).help("Diese Hilfe anzeigen").help_heading("Optionen"));
    if has_version {
        command = command.arg(Arg::new("version").short('V').long("version").action(ArgAction::Version).help("Die Version anzeigen").help_heading("Optionen"));
    }
    if let Some(about) = about {
        command = command.about(text(&about).to_string());
    }
    command.mut_subcommands(in_german)
}

fn argument(arg: Arg) -> Arg {
    let mut help = arg.get_help().map(|h| text(&h.to_string()).to_string()).unwrap_or_default();
    let (takes_value, heading) = (arg.get_action().takes_values(), if arg.is_positional() { "Argumente" } else { "Optionen" });
    let usual: Vec<_> = arg.get_default_values().iter().map(|v| v.to_string_lossy().into_owned()).collect();
    let possible: Vec<_> = arg.get_possible_values().iter().filter(|v| !v.is_hide_set()).map(|v| v.get_name().to_string()).collect();
    for (what, values) in [("Standard", usual), ("möglich", possible)] {
        if takes_value && !values.is_empty() {
            help += &format!("{}[{what}: {}]", if help.is_empty() { "" } else { " " }, values.join(", "));
        }
    }
    arg.help(help).help_heading(heading).hide_default_value(true).hide_possible_values(true)
}

const TEXTS: &[(&str, &str)] = &[
    ("Silero VAD 6.2 (MIT): finds speech", "Silero VAD 6.2 (MIT): findet Sprache"),
    ("pyannote segmentation 3.0 (MIT): finds speaker changes", "pyannote segmentation 3.0 (MIT): findet Sprecherwechsel"),
    ("NVIDIA NeMo TitaNet-small (CC-BY-4.0): tells voices apart; default", "NVIDIA NeMo TitaNet-small (CC-BY-4.0): unterscheidet Stimmen; Standard"),
    ("WeSpeaker ResNet34-LM: tells voices apart", "WeSpeaker ResNet34-LM: unterscheidet Stimmen"),
    ("base, then small for the final transcript: for computers with few cores", "base, dann small für das endgültige Transkript: für Computer mit wenigen Kernen"),
    ("small: live text about 2 s after it was said", "small: Text etwa 2 s, nachdem er gesagt wurde"),
    ("small, then large-v3-turbo for the final transcript: slow without a graphics card", "small, dann large-v3-turbo für das endgültige Transkript: langsam ohne Grafikkarte"),
    ("Whisper: writes down what is said", "Whisper: schreibt auf, was gesagt wird"),
    ("Local transcription with speaker identification", "Lokale Transkription mit Sprechererkennung"),
    ("Transcribe an audio or video file", "Eine Audio- oder Videodatei transkribieren"),
    ("Whisper model, such as small or large-v3-turbo", "Whisper-Modell, etwa small oder large-v3-turbo"),
    ("Languages that may occur, separated by commas", "Sprachen, die vorkommen können, durch Kommas getrennt"),
    ("Number of speakers, if known; when a session with several channels is refined, on each of them", "Anzahl der Sprecher, falls bekannt; bei tx refine einer Sitzung mit mehreren Kanälen auf jedem davon"),
    ("How different voices must be: less finds more speakers", "Wie verschieden Stimmen sein müssen: weniger findet mehr Sprecher"),
    ("auto, cpu or gpu", "auto, cpu oder gpu"),
    ("Names and other words that occur, separated by commas, besides those of the settings", "Namen und andere Wörter, die vorkommen, durch Kommas getrennt, neben denen der Einstellungen"),
    ("A file with such words, one per line; \"wrong -> right\" corrects a word", "Eine Datei mit solchen Wörtern, eines pro Zeile; „falsch -> richtig“ verbessert ein Wort"),
    ("Do not tell speakers apart", "Sprecher nicht unterscheiden"),
    ("Write the transcript to this file", "Das Transkript in diese Datei schreiben"),
    ("Do not store a session", "Keine Sitzung speichern"),
    ("Store the audio with the session, which tx refine needs, whatever the settings say", "Den Ton mit der Sitzung speichern, was tx refine braucht, egal was die Einstellungen sagen"),
    ("Do not store the audio with the session", "Den Ton nicht mit der Sitzung speichern"),
    ("Transcribe what is said now, until Ctrl+C; then transcribe the recording once more", "Transkribieren, was jetzt gesagt wird, bis Strg+C; danach die Aufnahme noch einmal transkribieren"),
    ("What to record: the microphone, what the computer plays, or both (calls)", "Was aufgenommen wird: das Mikrofon, was der Computer abspielt, oder beides (Anrufe)"),
    ("Microphone (see `tx devices`)", "Mikrofon (siehe `tx devices`)"),
    ("Output device, or one application as app:<name or process id> (see `tx devices`)", "Ausgabegerät, oder eine Anwendung als app:<Name oder Prozessnummer> (siehe `tx devices`)"),
    ("With `--source both`: as one channel, which is less work but keeps echoes", "Mit `--source both`: als ein Kanal, was weniger Rechenaufwand ist, aber Echos behält"),
    ("Name of the session", "Name der Sitzung"),
    ("Do not transcribe the recording once more at the end", "Die Aufnahme am Ende nicht noch einmal transkribieren"),
    ("Play a file instead of recording, to try it out", "Eine Datei abspielen statt aufzunehmen, zum Ausprobieren"),
    ("Play the file as fast as possible", "Die Datei so schnell wie möglich abspielen"),
    ("The microphones, outputs and applications that `tx live` can record", "Die Mikrofone, Ausgaben und Anwendungen, die `tx live` aufnehmen kann"),
    ("How loud all devices are, to find the right ones: speak, and play something", "Wie laut alle Geräte sind, um die richtigen zu finden: Sprechen Sie, und spielen Sie etwas ab"),
    ("Only this microphone; may be repeated", "Nur dieses Mikrofon; kann mehrfach angegeben werden"),
    ("Only this output device or app:<name or process id>; may be repeated", "Nur dieses Ausgabegerät oder app:<Name oder Prozessnummer>; kann mehrfach angegeben werden"),
    ("Stop after this many seconds instead of with Ctrl+C", "Nach so vielen Sekunden aufhören statt mit Strg+C"),
    ("Transcribe a session's recording again, with the settings of today", "Die Aufnahme einer Sitzung noch einmal transkribieren, mit den heutigen Einstellungen"),
    ("Session folder, a part of its name, or latest", "Sitzungsordner, ein Teil seines Namens, oder latest für die neueste"),
    ("Choose models for this computer, languages, and whether to store voiceprints", "Modelle für diesen Computer und Sprachen wählen, und ob Stimmabdrücke gespeichert werden"),
    ("Models: fast, balanced or accurate", "Modelle: fast (schnell), balanced (ausgewogen) oder accurate (genau)"),
    ("Spoken languages, separated by commas", "Gesprochene Sprachen, durch Kommas getrennt"),
    ("Language of the program", "Sprache des Programms"),
    ("Store voiceprints and recognise known people", "Stimmabdrücke speichern und bekannte Personen erkennen"),
    ("Store no voiceprints", "Keine Stimmabdrücke speichern"),
    ("Download the models now", "Die Modelle jetzt herunterladen"),
    ("Do not download the models now", "Die Modelle jetzt nicht herunterladen"),
    ("Ask nothing: what is not given is as recommended", "Nichts fragen: Was nicht angegeben ist, wird wie empfohlen"),
    ("The models for speech recognition and speakers", "Die Modelle für Spracherkennung und Sprecher"),
    ("List the models and whether they are there", "Die Modelle auflisten, und ob sie da sind"),
    ("Download models", "Modelle herunterladen"),
    ("Names as in the list, or ggml:<Whisper model>; otherwise all that the settings need", "Namen wie in der Liste, oder ggml:<Whisper-Modell>; sonst alle, die die Einstellungen brauchen"),
    ("Known people and their voiceprints", "Bekannte Personen und ihre Stimmabdrücke"),
    ("Another database than the usual one", "Eine andere Datenbank als die übliche"),
    ("List the known people", "Die bekannten Personen auflisten"),
    ("Add a person; their voice can be learnt later", "Eine Person hinzufügen; ihre Stimme kann später gelernt werden"),
    ("The person agreed to storing their voiceprint (GDPR Art. 9)", "Die Person hat zugestimmt, dass ihr Stimmabdruck gespeichert wird (DSGVO Art. 9)"),
    ("Name a speaker of a session and learn the voice", "Einen Sprecher einer Sitzung benennen und die Stimme lernen"),
    ("The speaker in the session, such as S2", "Der Sprecher in der Sitzung, etwa S2"),
    ("Only name the speaker, do not learn the voice", "Den Sprecher nur benennen, die Stimme nicht lernen"),
    ("Learn a voice from a recording of one person alone, or from the microphone", "Eine Stimme aus einer Aufnahme lernen, in der nur eine Person spricht, oder vom Mikrofon"),
    ("Record this many seconds from the microphone", "So viele Sekunden vom Mikrofon aufnehmen"),
    ("Compare a session's speakers with the known people again", "Die Sprecher einer Sitzung noch einmal mit den bekannten Personen vergleichen"),
    ("Record a person's consent to storing their voiceprint, or its withdrawal", "Eintragen, dass eine Person dem Speichern ihres Stimmabdrucks zustimmt, oder dies widerruft"),
    ("Withdraw the consent: deletes all the person's voiceprints", "Die Zustimmung widerrufen: löscht alle Stimmabdrücke der Person"),
    ("Rename a person", "Eine Person umbenennen"),
    ("Move all voiceprints of DROP to KEEP and delete DROP", "Alle Stimmabdrücke von DROP zu KEEP verschieben und DROP löschen"),
    ("Delete a person and all their voiceprints", "Eine Person und alle ihre Stimmabdrücke löschen"),
    ("Do not ask", "Nicht nachfragen"),
    ("Write people and voiceprints to a file (not encrypted: keep it safe)", "Personen und Stimmabdrücke in eine Datei schreiben (unverschlüsselt: gut aufbewahren)"),
    ("Only this person; may be repeated", "Nur diese Person; kann mehrfach angegeben werden"),
    ("Add the people and voiceprints of an export", "Die Personen und Stimmabdrücke eines Exports hinzufügen"),
    ("The sessions, and corrections of their transcripts", "Die Sitzungen, und Korrekturen ihrer Transkripte"),
    ("List the sessions, newest first", "Die Sitzungen auflisten, die neuesten zuerst"),
    ("A session's speakers: lines, words, time, and the first line", "Die Sprecher einer Sitzung: Zeilen, Wörter, Zeit und die erste Zeile"),
    ("Rename a speaker, without learning the voice (for that: tx speakers name)", "Einen Sprecher umbenennen, ohne die Stimme zu lernen (dafür: tx speakers name)"),
    ("The speaker in the session, such as S2, or the name", "Der Sprecher in der Sitzung, etwa S2, oder der Name"),
    ("Join speakers who are the same person", "Sprecher zusammenführen, die dieselbe Person sind"),
    ("The speaker who stays (S2, or the name)", "Der Sprecher, der bleibt (S2, oder der Name)"),
    ("Those who become this speaker", "Die, die zu diesem Sprecher werden"),
    ("Give lines to another speaker: tx sessions assign latest 20:22-24:27 Carlos --from Justus", "Zeilen einem anderen Sprecher zuordnen: tx sessions assign latest 20:22-24:27 Carlos --from Justus"),
    ("When the line starts (24:10, 1:02:03, or seconds), or from when to when (20:22-24:27)", "Wann die Zeile beginnt (24:10, 1:02:03, oder Sekunden), oder von wann bis wann (20:22-24:27)"),
    ("The speaker (S2, or the name); a new name makes a new speaker", "Der Sprecher (S2, oder der Name); ein neuer Name ergibt einen neuen Sprecher"),
    ("Only this speaker's lines", "Nur Zeilen dieses Sprechers"),
    ("Correct the text of a line; words that stay keep their times", "Den Text einer Zeile verbessern; Wörter, die bleiben, behalten ihre Zeiten"),
    ("When the line starts (24:10)", "Wann die Zeile beginnt (24:10)"),
    ("The new text. | starts a new line; without any text the line is deleted", "Der neue Text. | beginnt eine neue Zeile; ganz ohne Text wird die Zeile gelöscht"),
    ("Print a session's transcript", "Das Transkript einer Sitzung ausgeben"),
    ("Session folder, a part of its name, latest, or transcript.json", "Sitzungsordner, ein Teil seines Namens, latest für die neueste, oder transcript.json"),
    ("Write what makes a shell complete commands: tx completion bash > ~/.local/share/bash-completion/completions/tx", "Ausgeben, womit eine Shell Befehle ergänzt: tx completion bash > ~/.local/share/bash-completion/completions/tx"),
    ("The version of the program", "Die Version des Programms"),
    ("Open the desktop app", "Die Desktop-App öffnen"),
    ("Only show the window for a moment, to see whether it can be", "Das Fenster nur kurz zeigen, um zu sehen, ob es geht"),
];

#[cfg(test)]
mod tests {
    use super::*;
    use clap::CommandFactory;

    fn texts(command: &Command, all: &mut Vec<String>) {
        all.extend(command.get_about().map(|a| a.to_string()));
        all.extend(command.get_arguments().filter_map(|a| a.get_help()).map(|h| h.to_string()));
        command.get_subcommands().for_each(|c| texts(c, all));
    }

    #[test]
    fn all_help_is_in_german() {
        let mut all: Vec<String> = transcribe::models::ASSETS.iter().map(|a| a.description.to_string()).collect();
        all.extend(transcribe::setup::PROFILES.iter().map(|p| p.about.to_string()));
        all.push(crate::WHISPER.into());
        texts(&crate::Cli::command(), &mut all);
        let missing: Vec<_> = all.iter().filter(|t| find(t).is_none()).collect();
        assert!(missing.is_empty(), "{missing:#?}");
        let unused: Vec<_> = TEXTS.iter().filter(|_| cfg!(feature = "gui")).filter(|t| !all.iter().any(|a| a == t.0)).collect();
        assert!(unused.is_empty(), "{unused:#?}");
    }

    #[test]
    fn the_german_command_line_is_valid() {
        let mut command = in_german(crate::Cli::command());
        command.build();
        command.clone().debug_assert();
        let help = command.find_subcommand_mut("transcribe").unwrap().render_help().to_string();
        assert!(help.contains("Aufruf: tx transcribe") && help.contains("[Standard: txt]"), "{help}");
        for english in ["Usage", "Options", "Arguments", "default", "possible"] {
            assert!(!help.contains(english), "{help}");
        }
    }
}
