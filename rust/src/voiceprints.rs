//! Known people and their voiceprints, in the same SQLite file as the Python app's.
//!
//! Voiceprints are biometric data (GDPR Art. 9): they stay on the computer, each person's
//! consent is recorded, and deleting a person deletes all that belongs to them. Voices can
//! only be compared within one embedding model, so each voiceprint carries its name.

use std::path::Path;

use anyhow::{bail, ensure, Context, Result};
use base64::prelude::{Engine, BASE64_STANDARD};
use rusqlite::{params, Connection, OptionalExtension, Row};
use serde::{Deserialize, Serialize};

use crate::config::Config;
use crate::crypto::{self, Cipher};
use crate::identity::{dot, unit, Kind};

const SCHEMA: &str = "
CREATE TABLE IF NOT EXISTS person (
    id INTEGER PRIMARY KEY,
    display_name TEXT NOT NULL UNIQUE,
    created_at TEXT NOT NULL,
    consent_at TEXT,
    notes TEXT NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS voiceprint (
    id INTEGER PRIMARY KEY,
    person_id INTEGER NOT NULL REFERENCES person(id) ON DELETE CASCADE,
    model_id TEXT NOT NULL,
    dim INTEGER NOT NULL,
    vector BLOB NOT NULL,
    quality REAL NOT NULL DEFAULT 1.0,
    duration_s REAL NOT NULL DEFAULT 0.0,
    channel_type TEXT NOT NULL DEFAULT 'unknown',
    source_session TEXT,
    created_at TEXT NOT NULL,
    encrypted INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS voiceprint_person_model ON voiceprint(person_id, model_id);
";

const EXPORT_FORMAT: &str = "transcribe-voiceprints/1";
/// Voiceprints at least this similar to a stored one add nothing.
const DUPLICATE: f32 = 0.97;
const NO_KEY: &str = "The stored voiceprints are encrypted, and their key is not in this computer's keyring";

#[derive(Clone, Debug, PartialEq)]
pub struct Person {
    pub id: i64,
    pub name: String,
    pub created_at: String,
    pub consent_at: Option<String>,
    pub notes: String,
}

#[derive(Clone, Debug)]
pub struct Voiceprint {
    id: i64,
    pub person: i64,
    pub vector: Vec<f32>,
    pub kind: Kind,
}

/// What is known about a stored voiceprint.
#[derive(Clone, Debug)]
pub struct Info {
    pub id: i64,
    pub model: String,
    pub seconds: f64,
    pub kind: Kind,
    pub source: Option<String>,
    pub created_at: String,
}

/// A voiceprint to be stored.
#[derive(Clone, Debug)]
pub struct Sample {
    pub vector: Vec<f32>,
    pub seconds: f64,
    pub kind: Kind,
}

#[derive(Serialize, Deserialize)]
struct Export {
    format: String,
    persons: Vec<ExportedPerson>,
}

#[derive(Serialize, Deserialize)]
struct ExportedPerson {
    name: String,
    consent_at: Option<String>,
    #[serde(default)]
    notes: String,
    voiceprints: Vec<ExportedVoiceprint>,
}

#[derive(Serialize, Deserialize)]
struct ExportedVoiceprint {
    model_id: String,
    dim: usize,
    vector: String,
    #[serde(default)]
    duration_s: f64,
    #[serde(default)]
    channel_type: Kind,
    #[serde(default)]
    created_at: String,
}

pub struct Voiceprints {
    db: Connection,
    /// Whether new ones are encrypted. Those that are can be read in any case.
    encrypt: bool,
}

fn now() -> String {
    chrono::Utc::now().format("%Y-%m-%dT%H:%M:%S+00:00").to_string()
}

fn person(row: &Row) -> rusqlite::Result<Person> {
    Ok(Person { id: row.get("id")?, name: row.get("display_name")?, created_at: row.get("created_at")?, consent_at: row.get("consent_at")?, notes: row.get("notes")? })
}

fn vector(row: &Row) -> Result<Vec<f32>> {
    let stored: Vec<u8> = row.get("vector")?;
    Ok(floats(&if row.get("encrypted")? { crypto::find()?.context(NO_KEY)?.decrypt(&stored)? } else { stored }))
}

fn floats(bytes: &[u8]) -> Vec<f32> {
    bytes.as_chunks().0.iter().map(|b| f32::from_le_bytes(*b)).collect()
}

fn bytes(vector: &[f32]) -> Vec<u8> {
    vector.iter().flat_map(|f| f.to_le_bytes()).collect()
}

impl Voiceprints {
    pub fn of(config: &Config) -> Result<Self> {
        Ok(Self { encrypt: config.speakers.encrypt_voiceprints, ..Self::open(&config.voiceprints()?)? })
    }

    pub fn open(path: &Path) -> Result<Self> {
        if let Some(folder) = path.parent() {
            std::fs::create_dir_all(folder)?;
        }
        Self::with(Connection::open(path)?).with_context(|| format!("{}", path.display()))
    }

    fn with(db: Connection) -> Result<Self> {
        db.pragma_update(None, "foreign_keys", true)?;
        db.execute_batch(SCHEMA)?;
        // databases from before the Python app could encrypt
        if !db.column_exists(None, "voiceprint", "encrypted")? {
            db.execute("ALTER TABLE voiceprint ADD COLUMN encrypted INTEGER NOT NULL DEFAULT 0", [])?;
        }
        Ok(Self { db, encrypt: false })
    }

    /// What new voices are to be encrypted with, if they are. Makes a key if there is none,
    /// but never a second one: then nobody could read the older voiceprints.
    pub fn cipher(&self) -> Result<Option<Cipher>> {
        if !self.encrypt {
            return Ok(None);
        }
        let old: Option<Vec<u8>> = self.db.query_row("SELECT vector FROM voiceprint WHERE encrypted LIMIT 1", [], |r| r.get(0)).optional()?;
        Ok(Some(match (crypto::find()?, old) {
            (Some(cipher), Some(old)) => cipher.decrypt(&old).map(|_| cipher)?,
            (Some(cipher), None) => cipher,
            (None, Some(_)) => bail!(NO_KEY),
            (None, None) => crypto::create()?,
        }))
    }

    #[cfg(test)]
    pub fn in_memory() -> Self {
        Self::with(Connection::open_in_memory().unwrap()).unwrap()
    }

    pub fn persons(&self) -> Result<Vec<Person>> {
        let mut query = self.db.prepare("SELECT * FROM person ORDER BY display_name")?;
        let found = query.query_map([], person)?.collect::<Result<_, _>>()?;
        Ok(found)
    }

    pub fn find(&self, name: &str) -> Result<Option<Person>> {
        Ok(self.db.query_row("SELECT * FROM person WHERE display_name = ?", [name], person).optional()?)
    }

    pub fn add_person(&self, name: &str, consent: bool) -> Result<i64> {
        let name = name.trim();
        ensure!(!name.is_empty(), tr!("The name is empty", "Der Name ist leer"));
        ensure!(self.find(name)?.is_none(), tr!("{name} exists already", "{name} gibt es schon"));
        self.db.execute("INSERT INTO person (display_name, created_at, consent_at) VALUES (?, ?, ?)", params![name, now(), consent.then(now)])?;
        Ok(self.db.last_insert_rowid())
    }

    /// Withdrawing consent deletes the person's voiceprints.
    pub fn set_consent(&self, id: i64, consent: bool) -> Result<()> {
        let change = self.db.unchecked_transaction()?;
        if !consent {
            change.execute("DELETE FROM voiceprint WHERE person_id = ?", [id])?;
        }
        change.execute("UPDATE person SET consent_at = ? WHERE id = ?", params![consent.then(now), id])?;
        Ok(change.commit()?)
    }

    pub fn rename(&self, id: i64, name: &str) -> Result<()> {
        let name = name.trim();
        ensure!(!name.is_empty(), tr!("The name is empty", "Der Name ist leer"));
        ensure!(self.find(name)?.is_none_or(|p| p.id == id), tr!("{name} exists already", "{name} gibt es schon"));
        self.db.execute("UPDATE person SET display_name = ? WHERE id = ?", params![name, id])?;
        Ok(())
    }

    /// All voiceprints of `drop` become `keep`'s, and `drop` is deleted.
    pub fn merge(&self, keep: i64, drop: i64) -> Result<()> {
        ensure!(keep != drop, tr!("These are the same person", "Das ist dieselbe Person"));
        let change = self.db.unchecked_transaction()?;
        change.execute("UPDATE voiceprint SET person_id = ? WHERE person_id = ?", [keep, drop])?;
        change.execute("DELETE FROM person WHERE id = ?", [drop])?;
        Ok(change.commit()?)
    }

    /// Deletes a person with all their voiceprints.
    pub fn delete(&self, id: i64) -> Result<()> {
        self.db.execute("DELETE FROM person WHERE id = ?", [id])?;
        Ok(())
    }

    /// How many voiceprints a person has, of all models.
    pub fn count(&self, id: i64) -> Result<i64> {
        Ok(self.db.query_row("SELECT COUNT(*) FROM voiceprint WHERE person_id = ?", [id], |r| r.get(0))?)
    }

    /// A person's voiceprints, as far as they can be told apart without listening to them.
    pub fn list(&self, id: i64) -> Result<Vec<Info>> {
        let mut query = self.db.prepare("SELECT * FROM voiceprint WHERE person_id = ? ORDER BY created_at, id")?;
        let info = |r: &Row| {
            Ok(Info { id: r.get("id")?, model: r.get("model_id")?, seconds: r.get("duration_s")?, kind: Kind::from_name(&r.get::<_, String>("channel_type")?), source: r.get("source_session")?, created_at: r.get("created_at")? })
        };
        let found = query.query_map([id], info)?.collect::<Result<_, _>>()?;
        Ok(found)
    }

    /// Deletes one voiceprint.
    pub fn forget(&self, voiceprint: i64) -> Result<()> {
        self.db.execute("DELETE FROM voiceprint WHERE id = ?", [voiceprint])?;
        Ok(())
    }

    pub fn set_notes(&self, id: i64, notes: &str) -> Result<()> {
        self.db.execute("UPDATE person SET notes = ? WHERE id = ?", params![notes.trim(), id])?;
        Ok(())
    }

    /// The voiceprints of a model, of one person or of all.
    pub fn of_model(&self, model: &str, person: Option<i64>) -> Result<Vec<Voiceprint>> {
        let mut query = self.db.prepare("SELECT * FROM voiceprint WHERE model_id = ?1 AND (?2 IS NULL OR person_id = ?2) ORDER BY id")?;
        let mut rows = query.query(params![model, person])?;
        let mut out = Vec::new();
        while let Some(row) = rows.next()? {
            out.push(Voiceprint { id: row.get("id")?, person: row.get("person_id")?, vector: vector(row)?, kind: Kind::from_name(&row.get::<_, String>("channel_type")?) });
        }
        Ok(out)
    }

    /// Stores samples of a voice that are not there yet; returns how many. Beyond `most`, the
    /// ones most similar to the others go, so that what stays is varied.
    pub fn learn(&self, person: i64, model: &str, samples: &[Sample], source: Option<&str>, most: usize) -> Result<usize> {
        let cipher = self.cipher()?;
        let change = self.db.unchecked_transaction()?;
        let mut kept: Vec<Vec<f32>> = self.of_model(model, Some(person))?.iter().map(|v| unit(&v.vector)).collect();
        let mut added = 0;
        for sample in samples {
            let u = unit(&sample.vector);
            if kept.iter().any(|k| dot(k, &u) >= DUPLICATE) {
                continue;
            }
            let plain = bytes(&sample.vector);
            let stored = cipher.as_ref().map_or(Ok(plain.clone()), |c| c.encrypt(&plain))?;
            change.execute(
                "INSERT INTO voiceprint (person_id, model_id, dim, vector, duration_s, channel_type, source_session, created_at, encrypted) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                params![person, model, sample.vector.len() as i64, stored, sample.seconds, sample.kind.name(), source, now(), cipher.is_some()],
            )?;
            kept.push(u);
            added += 1;
        }
        let mut all: Vec<(i64, Vec<f32>)> = self.of_model(model, Some(person))?.into_iter().map(|v| (v.id, unit(&v.vector))).collect();
        while all.len() > most.max(1) {
            let sum = |i: usize| -> f32 { all.iter().enumerate().filter(|(j, _)| *j != i).map(|(_, v)| dot(&v.1, &all[i].1)).sum() };
            let sums: Vec<(usize, f64)> = (0..all.len()).map(|i| (i, f64::from(sum(i)))).collect();
            let (id, _) = all.remove(crate::first_max(&sums).expect("there are some"));
            change.execute("DELETE FROM voiceprint WHERE id = ?", [id])?;
        }
        change.commit()?;
        Ok(added)
    }

    /// Writes people and their voiceprints, not encrypted; returns how many voiceprints.
    pub fn export(&self, path: &Path, names: &[String]) -> Result<usize> {
        for name in names {
            ensure!(self.find(name)?.is_some(), tr!("Unknown person: {name}", "Unbekannte Person: {name}"));
        }
        let (mut persons, mut count) = (Vec::new(), 0);
        for p in self.persons()?.into_iter().filter(|p| names.is_empty() || names.contains(&p.name)) {
            let mut query = self.db.prepare("SELECT * FROM voiceprint WHERE person_id = ? ORDER BY id")?;
            let mut rows = query.query([p.id])?;
            let mut voiceprints = Vec::new();
            while let Some(row) = rows.next()? {
                let vector = vector(row)?;
                voiceprints.push(ExportedVoiceprint {
                    model_id: row.get("model_id")?,
                    dim: vector.len(),
                    vector: BASE64_STANDARD.encode(bytes(&vector)),
                    duration_s: row.get("duration_s")?,
                    channel_type: Kind::from_name(&row.get::<_, String>("channel_type")?),
                    created_at: row.get("created_at")?,
                });
            }
            count += voiceprints.len();
            persons.push(ExportedPerson { name: p.name, consent_at: p.consent_at, notes: p.notes, voiceprints });
        }
        std::fs::write(path, serde_json::to_string_pretty(&Export { format: EXPORT_FORMAT.into(), persons })?)?;
        Ok(count)
    }

    /// Adds the people and voiceprints of an export; who is known already is found by name.
    /// Returns how many people and new voiceprints. Without consent, here or in the file,
    /// only the name is added.
    pub fn import(&self, path: &Path, most: usize) -> Result<(usize, usize)> {
        let text = std::fs::read_to_string(path).with_context(|| format!("{}", path.display()))?;
        let Some(data) = serde_json::from_str::<Export>(&text).ok().filter(|d| d.format == EXPORT_FORMAT) else {
            bail!(tr!("{} is not an export of voiceprints", "{} ist kein Export von Stimmabdrücken", path.display()));
        };
        let mut added = 0;
        for entry in &data.persons {
            let known = self.find(&entry.name)?;
            let consent = entry.consent_at.is_some() || known.as_ref().is_some_and(|p| p.consent_at.is_some());
            let id = match known {
                Some(p) => p.id,
                None => {
                    let id = self.add_person(&entry.name, false)?;
                    self.set_notes(id, &entry.notes)?;
                    id
                }
            };
            if !consent {
                continue;
            }
            self.db.execute("UPDATE person SET consent_at = coalesce(consent_at, ?) WHERE id = ?", params![entry.consent_at, id])?;
            for v in &entry.voiceprints {
                let vector = floats(&BASE64_STANDARD.decode(&v.vector)?);
                ensure!(vector.len() == v.dim, tr!("{}: damaged voiceprint", "{}: beschädigter Stimmabdruck", entry.name));
                let sample = Sample { vector, seconds: v.duration_s, kind: v.channel_type };
                added += self.learn(id, &v.model_id, &[sample], None, most)?;
            }
        }
        Ok((data.persons.len(), added))
    }
}

#[cfg(test)]
pub mod tests {
    use super::*;

    pub fn sample(vector: &[f32]) -> Sample {
        Sample { vector: vector.to_vec(), seconds: 5.0, kind: Kind::Unknown }
    }

    #[test]
    fn duplicates_are_skipped_and_the_number_is_limited() {
        let db = Voiceprints::in_memory();
        let id = db.add_person("Anna", true).unwrap();
        let samples = [sample(&[1.0, 0.0, 0.0]), sample(&[2.0, 0.01, 0.0]), sample(&[0.0, 1.0, 0.0])];
        assert_eq!(db.learn(id, "m", &samples, None, 30).unwrap(), 2);
        db.learn(id, "m", &[sample(&[0.5, 0.5, 0.0]), sample(&[0.0, 0.0, 1.0])], None, 3).unwrap();
        // the one between two others went
        assert_eq!(db.of_model("m", None).unwrap().iter().map(|v| v.vector.clone()).collect::<Vec<_>>(), [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]);
        assert!(db.of_model("other", None).unwrap().is_empty());
    }

    #[test]
    fn nothing_stays_of_a_deleted_person_or_withdrawn_consent() {
        let db = Voiceprints::in_memory();
        let (a, b) = (db.add_person("Anna", true).unwrap(), db.add_person("Ben", true).unwrap());
        for id in [a, b] {
            db.learn(id, "m", &[sample(&[1.0, 0.0])], None, 30).unwrap();
        }
        db.delete(a).unwrap();
        assert_eq!(db.of_model("m", None).unwrap().len(), 1);
        db.learn(b, "m", &[sample(&[0.0, 1.0])], Some("talk"), 30).unwrap();
        db.set_notes(b, " from work ").unwrap();
        assert_eq!(db.persons().unwrap()[0].notes, "from work");
        let all = db.list(b).unwrap();
        assert_eq!((all.len(), all[1].source.as_deref(), all[1].seconds), (2, Some("talk"), 5.0));
        db.forget(all[1].id).unwrap();
        assert_eq!(db.list(b).unwrap().len(), 1);
        db.set_consent(b, false).unwrap();
        assert!(db.of_model("m", None).unwrap().is_empty());
        assert_eq!(db.persons().unwrap()[0].consent_at, None);
    }

    #[test]
    fn people_are_merged_and_renamed() {
        let db = Voiceprints::in_memory();
        let (a, b) = (db.add_person("Anna", true).unwrap(), db.add_person("Ana", true).unwrap());
        db.learn(b, "m", &[sample(&[1.0, 0.0])], None, 30).unwrap();
        assert!(db.merge(a, a).is_err()); // would delete them
        assert!(db.rename(b, "Anna").is_err() && db.add_person(" Anna ", true).is_err());
        db.merge(a, b).unwrap();
        assert_eq!((db.persons().unwrap().len(), db.count(a).unwrap()), (1, 1));
        db.rename(a, "Anna B.").unwrap();
        assert!(db.find("Anna B.").unwrap().is_some());
    }

    #[test]
    fn an_export_can_be_imported() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("x.json");
        let db = Voiceprints::open(&dir.path().join("new/a.sqlite")).unwrap();
        let a = db.add_person("Anna", true).unwrap();
        let ben = db.add_person("Ben", true).unwrap();
        db.learn(a, "m", &[sample(&[1.0, 0.0]), sample(&[0.0, 1.0])], None, 30).unwrap();
        db.learn(ben, "m", &[sample(&[1.0, 0.0])], None, 30).unwrap();
        db.db.execute("UPDATE person SET consent_at = NULL WHERE id = ?", [ben]).unwrap();
        assert_eq!(db.export(&file, &[]).unwrap(), 3);
        let other = Voiceprints::in_memory();
        assert_eq!(other.import(&file, 30).unwrap(), (2, 2)); // Ben never agreed
        assert_eq!(other.import(&file, 30).unwrap(), (2, 0));
        assert!(other.find("Anna").unwrap().unwrap().consent_at.is_some());
        assert!(db.export(&file, &["Nobody".into()]).is_err());
        std::fs::write(&file, "{}").unwrap();
        assert!(other.import(&file, 30).is_err());
    }

    #[test]
    fn voiceprints_are_encrypted() {
        let db = Voiceprints { encrypt: true, ..Voiceprints::in_memory() };
        let a = db.add_person("Anna", true).unwrap();
        db.learn(a, "m", &[sample(&[1.0, 0.0])], None, 30).unwrap();
        let stored = |db: &Voiceprints| db.db.query_row("SELECT vector, encrypted FROM voiceprint", [], |r| Ok((r.get::<_, Vec<u8>>(0)?, r.get::<_, bool>(1)?))).unwrap();
        assert!(stored(&db).1 && stored(&db).0.starts_with(b"gAAAA"));
        // read also when new ones are not to be encrypted any more
        let db = Voiceprints { encrypt: false, ..db };
        assert_eq!(db.of_model("m", None).unwrap()[0].vector, [1.0, 0.0]);
        // of another key
        db.db.execute("UPDATE voiceprint SET vector = ?", [b"gAAAAA".to_vec()]).unwrap();
        assert!(db.of_model("m", None).unwrap_err().to_string().contains("decrypted"));
        let db = Voiceprints { encrypt: true, ..db };
        assert!(db.learn(a, "m", &[sample(&[0.0, 1.0])], None, 30).is_err());
        db.delete(a).unwrap(); // which is always possible
    }
}
