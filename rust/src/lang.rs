//! The language of the program's texts: English, or German. The window's own texts are in
//! `../lang`.

use std::sync::atomic::{AtomicBool, Ordering};

static GERMAN: AtomicBool = AtomicBool::new(false);

/// The environment's choice, which comes before the settings'.
const ENV: &str = "TRANSCRIBE_LANG";

/// A text in the language of the program, with values as in `format!`: the English one, then
/// the German one.
#[macro_export]
macro_rules! tr {
    ($english:literal, $german:literal $(, $($value:tt)*)?) => {
        if $crate::lang::german() { format!($german $(, $($value)*)?) } else { format!($english $(, $($value)*)?) }
    };
}

pub fn german() -> bool {
    GERMAN.load(Ordering::Relaxed)
}

/// Takes the language from the environment, or else what the settings say: de, en, or auto for
/// the system's.
pub fn set(setting: &str) {
    let chosen = std::env::var(ENV).ok();
    let system = sys_locale::get_locale().unwrap_or_default();
    GERMAN.store(is_german(chosen.as_deref().unwrap_or_default(), setting, &system), Ordering::Relaxed);
}

fn is_german(environment: &str, setting: &str, system: &str) -> bool {
    let chosen = [environment, setting].into_iter().map(str::trim).find(|l| !l.is_empty() && *l != "auto").unwrap_or(system);
    chosen.to_lowercase().split(['-', '_', '.']).next() == Some("de")
}

/// "Speaker 3" in the language of the program; names as they are.
pub fn label(label: &str) -> String {
    match label.strip_prefix("Speaker ").filter(|n| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit())) {
        Some(n) => tr!("Speaker {n}", "Sprecher {n}"),
        None => label.into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn language_of_the_environment_the_settings_or_the_system() {
        assert!(is_german("de", "en", "en-US"));
        assert!(!is_german("en", "de", "de-DE"));
        assert!(is_german("", "de", "en-US"));
        assert!(is_german("auto", "auto", "de_AT.UTF-8"));
        assert!(!is_german("", "auto", ""));
        assert!(!is_german("", "auto", "den")); // Slavey, not German
    }

    #[test]
    fn only_default_names_are_translated() {
        assert_eq!(label("Speaker 12"), "Speaker 12"); // tests are in English
        assert_eq!(label("Speaker Smith"), "Speaker Smith");
    }
}
