//! Recognising known people. Each speaker's clean speech becomes a few *exemplars* (voice
//! embeddings), stored with the session. They are compared with the voiceprints of known
//! people; naming a speaker makes their exemplars voiceprints of that person.
//! (`../src/transcribe/speakers` has the measurements behind the numbers.)

use std::path::Path;

use anyhow::{anyhow, bail, ensure, Context, Result};
use serde::{Deserialize, Serialize};

use crate::bandwidth::{high_band_ratio, median, CUTOFF};
use crate::config::{Config, Speakers};
use crate::crypto;
use crate::diarize::Embedder;
use crate::model::{Speaker, Transcript, Word};
use crate::voiceprints::{Sample, Voiceprints};
use crate::{add, first_max, npz, slice, store, SAMPLE_RATE};

const EXEMPLARS: &str = "exemplars.npz";
const EXEMPLARS_ENCRYPTED: &str = "exemplars.npz.enc";
const MIN_PIECE: f64 = 3.0;
const PIECE: f64 = 6.0;
const PIECE_GAP: f64 = 0.5; // pieces end at pauses this long
const PER_SPEAKER: usize = 8;
const MAX_JOINED: f64 = 20.0;
const SAME_VOICE: f32 = 0.70;
/// This share of a speaker's exemplars must agree, or it may be two people taken for one.
const MIN_CONSISTENT: f64 = 0.75;
const TOP_K: usize = 3;

/// The telephone band changes how a voice compares, so voiceprints know where they are from.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Kind {
    Narrowband,
    Wideband,
    #[default]
    #[serde(other)]
    Unknown,
}

impl Kind {
    pub fn name(self) -> &'static str {
        match self {
            Self::Narrowband => "narrowband",
            Self::Unknown => "unknown",
            Self::Wideband => "wideband",
        }
    }

    pub fn from_name(name: &str) -> Self {
        [Self::Narrowband, Self::Wideband].into_iter().find(|k| k.name() == name).unwrap_or_default()
    }

    fn of(clips: &[&[f32]]) -> Self {
        let mut ratios: Vec<f64> = clips.iter().filter_map(|c| high_band_ratio(c)).collect();
        if ratios.is_empty() {
            Self::Unknown
        } else if median(&mut ratios) < CUTOFF {
            Self::Narrowband
        } else {
            Self::Wideband
        }
    }
}

pub(crate) fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

pub(crate) fn unit(v: &[f32]) -> Vec<f32> {
    let length = dot(v, v).sqrt();
    if length > 0.0 { v.iter().map(|x| x / length).collect() } else { v.to_vec() }
}

fn mean<'a>(vectors: impl IntoIterator<Item = &'a [f32]>) -> Vec<f32> {
    let (mut sum, mut n) = (Vec::new(), 0.0);
    for v in vectors {
        sum.resize(v.len(), 0.0);
        sum.iter_mut().zip(v).for_each(|(s, x)| *s += x);
        n += 1.0;
    }
    sum.iter().map(|s| s / n).collect()
}

// --- Exemplars ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq)]
pub struct Exemplar {
    pub speaker: String,
    pub vector: Vec<f32>,
    pub seconds: f64,
    /// Empty: several short segments joined
    pub segment: String,
    pub kind: Kind,
}

/// The exemplars of a recording and the model that made them.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Exemplars {
    pub model: String,
    pub items: Vec<Exemplar>,
}

/// A recording by channel; one without channels has one entry.
pub type Channels = [(String, Vec<f32>)];

fn clip<'a>(channels: &'a Channels, channel: &str, t0: f64, t1: f64) -> &'a [f32] {
    channels.iter().find(|c| c.0 == channel).or(channels.first()).map_or(&[], |c| slice(&c.1, t0, t1))
}

#[derive(Clone, Copy)]
struct Piece<'a> {
    t0: f64,
    t1: f64,
    segment: &'a str,
    channel: &'a str,
}

/// Up to eight pieces of each speaker's speech without others talking. Several of them show
/// whether it is one voice. Someone with only short segments gets one piece of all together.
pub fn extract(channels: &Channels, transcript: &Transcript, model: &str, embed: &mut dyn FnMut(&[f32]) -> Result<Vec<f32>>) -> Result<Exemplars> {
    let mut items = Vec::new();
    let mut speakers: Vec<&str> = Vec::new();
    let clean = || transcript.segments.iter().filter(|s| !s.words.iter().any(|w| w.overlap));
    for id in clean().filter_map(|s| s.speaker_id.as_deref()) {
        if !speakers.contains(&id) {
            speakers.push(id);
        }
    }
    for id in speakers {
        let own: Vec<_> = clean().filter(|s| s.speaker_id.as_deref() == Some(id)).collect();
        let mut pieces = Vec::new();
        for s in &own {
            // Never across a pause: the speaker may change there without having been noticed
            for (mut t0, end) in runs(&s.words) {
                while end - t0 >= MIN_PIECE {
                    let t1 = if end - t0 < PIECE + MIN_PIECE { end } else { t0 + PIECE };
                    pieces.push(Piece { t0, t1, segment: &s.id, channel: &s.channel_id });
                    t0 = t1;
                }
            }
        }
        let pieces = spread(pieces, PER_SPEAKER);
        let clips: Vec<&[f32]> = pieces.iter().map(|p| clip(channels, p.channel, p.t0, p.t1)).collect();
        let kind = Kind::of(&clips); // per speaker: one of them may have dialled in
        for (piece, clip) in pieces.iter().zip(clips) {
            items.push(Exemplar { speaker: id.into(), vector: embed(clip)?, seconds: piece.t1 - piece.t0, segment: piece.segment.into(), kind });
        }
        if pieces.is_empty() && own.iter().map(|s| s.t1 - s.t0).sum::<f64>() >= MIN_PIECE {
            let mut joined: Vec<f32> = own.iter().flat_map(|s| clip(channels, &s.channel_id, s.t0, s.t1)).copied().collect();
            joined.truncate((MAX_JOINED * SAMPLE_RATE as f64) as usize);
            let (kind, seconds) = (Kind::of(&[&joined]), joined.len() as f64 / SAMPLE_RATE as f64);
            items.push(Exemplar { speaker: id.into(), vector: embed(&joined)?, seconds, segment: String::new(), kind });
        }
    }
    Ok(Exemplars { model: model.into(), items })
}

/// Words without a longer pause in between.
fn runs(words: &[Word]) -> Vec<(f64, f64)> {
    let mut out: Vec<(f64, f64)> = Vec::new();
    for w in words {
        match out.last_mut() {
            Some(last) if w.t0 - last.1 < PIECE_GAP => last.1 = w.t1,
            _ => out.push((w.t0, w.t1)),
        }
    }
    out
}

/// Long pieces from all over the recording: the very longest are often of one person even
/// where two were taken for one, which would hide that.
fn spread(mut pieces: Vec<Piece>, n: usize) -> Vec<Piece> {
    pieces.sort_by(|a, b| (b.t1 - b.t0).total_cmp(&(a.t1 - a.t0)));
    pieces.truncate(4 * n);
    pieces.sort_by(|a, b| a.t0.total_cmp(&b.t0));
    if pieces.len() <= n {
        return pieces;
    }
    let step = (pieces.len() - 1) as f64 / (n - 1) as f64;
    (0..n).map(|i| pieces[(i as f64 * step).round_ties_even() as usize]).collect()
}

/// The exemplars that agree with the most typical one, and their share.
fn consistent(vectors: &[&[f32]]) -> (Vec<usize>, f64) {
    if vectors.len() <= 1 {
        return ((0..vectors.len()).collect(), 1.0);
    }
    let units: Vec<Vec<f32>> = vectors.iter().map(|v| unit(v)).collect();
    let sums: Vec<(usize, f64)> = units.iter().enumerate().map(|(i, u)| (i, units.iter().map(|v| f64::from(dot(u, v))).sum())).collect();
    let typical = first_max(&sums).expect("there are some");
    let keep: Vec<usize> = (0..units.len()).filter(|i| dot(&units[typical], &units[*i]) >= SAME_VOICE).collect();
    let share = keep.len() as f64 / units.len() as f64;
    (keep, share)
}

#[derive(Serialize, Deserialize)]
struct Meta {
    model_id: String,
    items: Vec<MetaItem>,
}

#[derive(Serialize, Deserialize)]
struct MetaItem {
    speaker_id: String,
    duration: f64,
    segment_id: String,
    #[serde(default)]
    channel_type: Kind,
}

impl Exemplars {
    /// Deletes those stored with a session.
    pub fn forget(session: &Path) -> Result<()> {
        for name in [EXEMPLARS, EXEMPLARS_ENCRYPTED] {
            let path = session.join(name);
            if path.exists() {
                std::fs::remove_file(path)?;
            }
        }
        Ok(())
    }

    /// Whether those stored with a session are encrypted.
    pub fn encrypted(session: &Path) -> bool {
        session.join(EXEMPLARS_ENCRYPTED).exists()
    }

    /// Stores them with a session, instead of those there. To encrypt them there must be a key.
    pub fn save(&self, session: &Path, encrypt: bool) -> Result<()> {
        let item = |e: &Exemplar| MetaItem { speaker_id: e.speaker.clone(), duration: e.seconds, segment_id: e.segment.clone(), channel_type: e.kind };
        let meta = Meta { model_id: self.model.clone(), items: self.items.iter().map(item).collect() };
        let vectors: Vec<&[f32]> = self.items.iter().map(|e| e.vector.as_slice()).collect();
        let mut data = npz::write(&vectors, &serde_json::to_string(&meta)?)?;
        if encrypt {
            data = crypto::find()?.context(tr!("There is no key to encrypt the voices with", "Es gibt keinen Schlüssel, um die Stimmen zu verschlüsseln"))?.encrypt(&data)?;
        }
        Self::forget(session)?;
        std::fs::write(session.join(if encrypt { EXEMPLARS_ENCRYPTED } else { EXEMPLARS }), data)?;
        Ok(())
    }

    /// Those stored with a session; `None` if there are none.
    pub fn load(session: &Path) -> Result<Option<Self>> {
        let encrypted = Self::encrypted(session);
        let path = session.join(if encrypted { EXEMPLARS_ENCRYPTED } else { EXEMPLARS });
        if !path.exists() {
            return Ok(None);
        }
        let read = || -> Result<Self> {
            let mut data = std::fs::read(&path)?;
            if encrypted {
                data = crypto::find()?.context(tr!("The voices of this session are encrypted, and their key is not in this computer's keyring", "Die Stimmen dieser Sitzung sind verschlüsselt, und ihr Schlüssel ist nicht im Schlüsselbund dieses Computers"))?.decrypt(&data)?;
            }
            let (vectors, meta) = npz::read(&data)?;
            let meta: Meta = serde_json::from_str(&meta)?;
            ensure!(vectors.len() == meta.items.len(), "damaged");
            let item = |(vector, m): (Vec<f32>, MetaItem)| Exemplar { speaker: m.speaker_id, vector, seconds: m.duration, segment: m.segment_id, kind: m.channel_type };
            Ok(Self { model: meta.model_id, items: vectors.into_iter().zip(meta.items).map(item).collect() })
        };
        read().map(Some).with_context(|| format!("{}", path.display()))
    }

    fn of(&self, speaker: &str) -> Vec<&Exemplar> {
        self.items.iter().filter(|e| e.speaker == speaker).collect()
    }

    fn speakers(&self) -> Vec<&str> {
        let mut out: Vec<&str> = Vec::new();
        for e in &self.items {
            if !out.contains(&e.speaker.as_str()) {
                out.push(&e.speaker);
            }
        }
        out
    }
}

// --- Identification ----------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Decision {
    Known,
    /// "Is this Anna?"
    Suggest,
    Unknown,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Match {
    pub person: Option<(i64, String)>,
    pub score: f64,
    pub decision: Decision,
}

impl Match {
    fn unknown(score: f64) -> Self {
        Self { person: None, score, decision: Decision::Unknown }
    }
}

/// Compares voices with the known people's. Different people in one room can sound alike to
/// the model, so a name also needs a distance to the next best person.
struct Matcher {
    settings: Speakers,
    people: Vec<Known>,
}

struct Known {
    person: (i64, String),
    voiceprints: Vec<(Kind, Vec<f32>)>,
}

impl Matcher {
    fn new(db: &Voiceprints, model: &str, settings: &Speakers) -> Result<Self> {
        ensure!(settings.match_threshold_low <= settings.match_threshold_high, tr!("speakers.match_threshold_low is above match_threshold_high", "speakers.match_threshold_low liegt über match_threshold_high"));
        let all = db.of_model(model, None)?;
        let mut people = Vec::new();
        for p in db.persons()? {
            let own: Vec<_> = all.iter().filter(|v| v.person == p.id).map(|v| (v.kind, unit(&v.vector))).collect();
            if !own.is_empty() {
                people.push(Known { person: (p.id, p.name), voiceprints: own });
            }
        }
        Ok(Self { settings: settings.clone(), people })
    }

    /// Half the similarity to the person's average, half that to the closest voiceprints.
    fn score(voiceprints: &[(Kind, Vec<f32>)], voice: &[f32], kind: Kind) -> f64 {
        // Telephone speech is compared with telephone voiceprints and other with the others,
        // if the person has any
        let fits = |k: Kind| kind != Kind::Unknown && (k == Kind::Narrowband) == (kind == Kind::Narrowband);
        let mut own: Vec<&[f32]> = voiceprints.iter().filter(|v| fits(v.0)).map(|v| v.1.as_slice()).collect();
        if own.is_empty() {
            own = voiceprints.iter().map(|v| v.1.as_slice()).collect();
        }
        let average = f64::from(dot(&unit(&mean(own.iter().copied())), voice));
        let mut closest: Vec<f64> = own.iter().map(|v| f64::from(dot(v, voice))).collect();
        closest.sort_by(|a, b| b.total_cmp(a));
        closest.truncate(TOP_K);
        0.5 * average + 0.5 * closest.iter().sum::<f64>() / closest.len() as f64
    }

    fn identify(&self, voice: &[f32], kind: Kind) -> Match {
        let voice = unit(voice);
        let mut scores: Vec<(f64, &Known)> = self.people.iter().map(|p| (Self::score(&p.voiceprints, &voice, kind), p)).collect();
        scores.sort_by(|a, b| b.0.total_cmp(&a.0));
        let Some(&(score, known)) = scores.first() else { return Match::unknown(0.0) };
        let lead = score - scores.get(1).map_or(-1.0, |s| s.0);
        let decision = if score >= self.settings.match_threshold_high && lead >= self.settings.match_margin {
            Decision::Known
        } else if score >= self.settings.match_threshold_low {
            Decision::Suggest
        } else {
            return Match::unknown(score);
        };
        Match { person: Some(known.person.clone()), score, decision }
    }

    /// Several speakers may be the same person, whom the diarizer split. But once there is a
    /// better match for somebody, a middling one means less and is not even suggested.
    fn identify_all(&self, exemplars: &Exemplars) -> Vec<(String, Match)> {
        let mut out = Vec::new();
        for speaker in exemplars.speakers() {
            let own = exemplars.of(speaker);
            let (keep, share) = consistent(&own.iter().map(|e| e.vector.as_slice()).collect::<Vec<_>>());
            let units: Vec<Vec<f32>> = keep.iter().map(|i| unit(&own[*i].vector)).collect();
            out.push((speaker.to_string(), self.identify(&mean(units.iter().map(Vec::as_slice)), most_common_kind(&own)), share));
        }
        let best = |person: &Option<(i64, String)>| out.iter().filter(|m| m.1.person == *person).map(|m| m.1.score).fold(f64::MIN, f64::max);
        let weak = |speaker: &str| exemplars.of(speaker).iter().all(|e| e.segment.is_empty());
        out.iter()
            .map(|(speaker, m, share)| {
                let mut m = m.clone();
                if m.score < self.settings.match_threshold_high && m.score < best(&m.person) {
                    m = Match::unknown(m.score);
                }
                // Perhaps two voices, or too little speech to tell: only ask
                if m.decision == Decision::Known && (*share < MIN_CONSISTENT || weak(speaker)) {
                    m.decision = Decision::Suggest;
                }
                (speaker.clone(), m)
            })
            .collect()
    }
}

fn most_common_kind(exemplars: &[&Exemplar]) -> Kind {
    let mut counts: Vec<(Kind, f64)> = Vec::new();
    let mut kinds: Vec<Kind> = exemplars.iter().map(|e| e.kind).collect();
    kinds.sort_by_key(|k| k.name());
    kinds.into_iter().for_each(|k| add(&mut counts, k, 1.0));
    first_max(&counts).unwrap_or_default()
}

/// Labels the speakers who were not named by the user.
fn apply(transcript: &mut Transcript, matches: &[(String, Match)]) {
    for (id, m) in matches {
        let Some(speaker) = transcript.speakers.iter_mut().find(|s| s.id == *id && !s.confirmed) else { continue };
        let unnamed = format!("Speaker {}", id.trim_start_matches('S'));
        (speaker.label, speaker.person_id, speaker.suggestion) = match (&m.person, m.decision) {
            (Some((person, name)), Decision::Known) => (name.clone(), Some(*person), None),
            (Some((_, name)), Decision::Suggest) => (unnamed, None, Some(name.clone())),
            _ => (unnamed, None, None),
        };
        speaker.score = Some((m.score * 1e4).round() / 1e4);
    }
}

/// Joins speakers who were recognised as the same person; the one with the most speech or a
/// name from the user stays. Returns who became whom.
fn merge_known(transcript: &mut Transcript, matches: &[(String, Match)]) -> Vec<(String, String)> {
    let mut known: Vec<(&(i64, String), Vec<&str>)> = Vec::new();
    for (id, m) in matches {
        let free = transcript.speakers.iter().any(|s| s.id == *id && !s.confirmed);
        if let (Some(person), Decision::Known, true) = (&m.person, m.decision, free) {
            match known.iter_mut().find(|k| k.0 == person) {
                Some(k) => k.1.push(id),
                None => known.push((person, vec![id])),
            }
        }
    }
    let mut merged = Vec::new();
    for ((person, name), mut ids) in known {
        ids.sort_by(|a, b| transcript.seconds_of(b).total_cmp(&transcript.seconds_of(a)));
        let named = transcript.speakers.iter().find(|s| s.confirmed && (s.person_id == Some(*person) || (s.person_id.is_none() && s.label == *name)));
        let keep = match named {
            Some(speaker) => speaker.id.clone(),
            None => ids.remove(0).to_string(),
        };
        for id in ids {
            if !talk_at_once(transcript, &keep, id) {
                transcript.merge_speakers(&keep, id);
                merged.push((id.to_string(), keep.clone()));
            }
        }
    }
    merged
}

/// On different channels, two speakers can talk at the same time: then they are two people.
fn talk_at_once(transcript: &Transcript, a: &str, b: &str) -> bool {
    let of = |id: &str| transcript.segments.iter().filter(|s| s.speaker_id.as_deref() == Some(id)).map(|s| (s.t0, s.t1)).collect::<Vec<_>>();
    let (xs, ys) = (of(a), of(b));
    let both: f64 = xs.iter().flat_map(|x| ys.iter().map(move |y| (x.1.min(y.1) - x.0.max(y.0)).max(0.0))).sum();
    both > 0.1 * transcript.seconds_of(a).min(transcript.seconds_of(b))
}

/// Names the speakers from the voiceprints and joins those who are the same known person,
/// also in `exemplars`. Returns the matches of the speakers that are left.
pub fn identify(transcript: &mut Transcript, exemplars: &mut Exemplars, settings: &Speakers, db: &Voiceprints) -> Result<Vec<(String, Match)>> {
    let mut matches = Matcher::new(db, &exemplars.model, settings)?.identify_all(exemplars);
    apply(transcript, &matches);
    if settings.merge_known {
        for (gone, kept) in merge_known(transcript, &matches) {
            matches.retain(|m| m.0 != gone);
            exemplars.items.iter_mut().filter(|e| e.speaker == gone).for_each(|e| e.speaker = kept.clone());
        }
    }
    Ok(matches)
}

/// Recognises people during a recording.
pub struct Recogniser(Matcher);

impl Recogniser {
    /// None if nobody is known, or known people are not to be recognised.
    pub fn new(config: &Config) -> Result<Option<Self>> {
        if !config.speakers.identify_known {
            return Ok(None);
        }
        let matcher = Matcher::new(&Voiceprints::of(config)?, &config.speakers.embedding_model, &config.speakers)?;
        Ok((!matcher.people.is_empty()).then_some(Self(matcher)))
    }

    pub fn label(&self, transcript: &mut Transcript, voices: &Exemplars) {
        apply(transcript, &self.0.identify_all(voices));
    }
}

// --- Learning voices ---------------------------------------------------------------------

/// Whether the voice of somebody could be stored, without changing anything.
pub fn may_learn(db: &Voiceprints, name: &str, consent: bool, settings: &Speakers) -> Result<()> {
    may_store(settings)?;
    ensure!(!name.trim().is_empty(), tr!("The name is empty", "Der Name ist leer"));
    ensure!(consent || db.find(name.trim())?.is_some_and(|p| p.consent_at.is_some()), tr!("Storing the voice of {name} needs their consent", "Um die Stimme von {name} zu speichern, ist die Zustimmung der Person nötig"));
    Ok(())
}

/// Stores samples of a voice under a name. New people must have agreed.
fn enroll(db: &Voiceprints, name: &str, model: &str, samples: &[Sample], consent: bool, settings: &Speakers, source: &str) -> Result<(i64, usize)> {
    may_store(settings)?;
    let id = match db.find(name)? {
        Some(p) if p.consent_at.is_some() => p.id,
        Some(p) if consent => {
            db.set_consent(p.id, true)?;
            p.id
        }
        None if consent => db.add_person(name, true)?,
        _ => bail!(tr!("Storing the voice of {name} needs their consent", "Um die Stimme von {name} zu speichern, ist die Zustimmung der Person nötig")),
    };
    Ok((id, db.learn(id, model, samples, Some(source), settings.max_exemplars_per_person)?))
}

pub fn may_store(settings: &Speakers) -> Result<()> {
    ensure!(settings.store_voiceprints, tr!("Storing voiceprints is turned off in the settings (speakers.store_voiceprints)", "Das Speichern von Stimmabdrücken ist in den Einstellungen ausgeschaltet (speakers.store_voiceprints)"));
    Ok(())
}

/// Learns a voice from a recording of this person alone, which `source` describes; returns how
/// many voiceprints are new.
pub fn enroll_recording(db: &Voiceprints, name: &str, samples: &[f32], source: &str, consent: bool, config: &Config) -> Result<usize> {
    let name = name.trim();
    may_learn(db, name, consent, &config.speakers)?;
    let speech: Vec<f32> = crate::vad::Vad::new(&crate::models::vad()?, 0.5, 0.25)?
        .regions(samples, 0.5, 0.2)?
        .iter()
        .flat_map(|r| slice(samples, r.0, r.1))
        .copied()
        .collect();
    let least = (MIN_PIECE * SAMPLE_RATE as f64) as usize;
    let pieces: Vec<&[f32]> = speech.chunks((PIECE * SAMPLE_RATE as f64) as usize).filter(|c| c.len() >= least).collect();
    ensure!(!pieces.is_empty(), tr!("Not enough speech: it takes at least 3 seconds", "Zu wenig Sprache: Es braucht mindestens 3 Sekunden"));
    let (embedder, kind) = (Embedder::new(&config.speakers)?, Kind::of(&pieces));
    let learn = pieces.iter().map(|c| Ok(Sample { vector: embedder.embed(c)?, seconds: c.len() as f64 / SAMPLE_RATE as f64, kind })).collect::<Result<Vec<_>>>()?;
    Ok(enroll(db, name, &config.speakers.embedding_model, &learn, consent, &config.speakers, source)?.1)
}

/// Names a speaker of a session. With `db`, also learns their voice; then nothing changes if
/// that fails. Returns how many voiceprints are new.
pub fn name_speaker(session: &Path, speaker: &str, name: &str, consent: bool, config: &Config, db: Option<&Voiceprints>) -> Result<usize> {
    let name = name.trim();
    ensure!(!name.is_empty(), tr!("The name is empty", "Der Name ist leer"));
    let path = store::transcript_path(session);
    let mut transcript = Transcript::load(&path)?;
    let index = transcript.speakers.iter().position(|s| s.id == speaker).ok_or_else(|| anyhow!(tr!("There is no speaker {speaker} in this session", "Es gibt keinen Sprecher {speaker} in dieser Sitzung")))?;
    let (mut person, mut added) = (None, 0);
    if let Some(db) = db {
        may_store(&config.speakers)?;
        let mut exemplars = Exemplars::load(session)?.unwrap_or_default();
        if exemplars.of(speaker).is_empty() {
            exemplars = from_recording(session, &transcript, config)?;
            exemplars.save(session, db.cipher()?.is_some())?;
        }
        let own = exemplars.of(speaker);
        ensure!(!own.is_empty(), tr!("{speaker} has no 3 seconds of speech without others talking", "{speaker} spricht nirgends 3 Sekunden, ohne dass andere reden"));
        let (keep, share) = consistent(&own.iter().map(|e| e.vector.as_slice()).collect::<Vec<_>>());
        ensure!(share >= MIN_CONSISTENT, tr!("{speaker} does not sound like one person: probably two voices were taken for one", "{speaker} klingt nicht nach einer Person: Wahrscheinlich wurden zwei Stimmen für eine gehalten"));
        let samples: Vec<Sample> = keep.iter().map(|i| own[*i]).map(|e| Sample { vector: e.vector.clone(), seconds: e.seconds, kind: e.kind }).collect();
        let source = session.file_name().unwrap_or_default().to_string_lossy();
        let (id, n) = enroll(db, name, &exemplars.model, &samples, consent, &config.speakers, &source)?;
        (person, added) = (Some(id), n);
    }
    transcript.speakers[index] = Speaker { id: speaker.into(), label: name.into(), person_id: person, confirmed: true, suggestion: None, score: None };
    transcript.save(&path)?;
    Ok(added)
}

/// "No, this is not Anna."
pub fn decline_suggestion(session: &Path, speaker: &str) -> Result<()> {
    let path = store::transcript_path(session);
    let mut transcript = Transcript::load(&path)?;
    transcript.speakers.iter_mut().filter(|s| s.id == speaker).for_each(|s| s.suggestion = None);
    transcript.save(&path)
}

/// For sessions without exemplars, such as those made before their speakers were corrected.
fn from_recording(session: &Path, transcript: &Transcript, config: &Config) -> Result<Exemplars> {
    let channels = store::recording(session)?;
    let embedder = Embedder::new(&config.speakers)?;
    extract(&channels, transcript, &config.speakers.embedding_model, &mut |clip| embedder.embed(clip))
}

/// Compares a session's speakers with the voiceprints of today.
pub fn identify_session(session: &Path, config: &Config, db: &Voiceprints) -> Result<Transcript> {
    let path = store::transcript_path(session);
    let mut transcript = Transcript::load(&path)?;
    let mut exemplars = match Exemplars::load(session)? {
        Some(exemplars) => exemplars,
        None => from_recording(session, &transcript, config)?,
    };
    let before = transcript.speakers.len();
    identify(&mut transcript, &mut exemplars, &config.speakers, db)?;
    if transcript.speakers.len() != before {
        store::keep_version(&path)?;
        if may_store(&config.speakers).is_ok() {
            exemplars.save(session, db.cipher()?.is_some())?;
        }
    }
    transcript.save(&path)?;
    Ok(transcript)
}

/// What the recogniser says about a file's speakers, as part of the transcript's metadata.
pub fn summary(matches: &[(String, Match)]) -> Vec<String> {
    let line = |(speaker, m): &(String, Match)| {
        let (_, name) = m.person.as_ref()?;
        Some(if m.decision == Decision::Known {
            tr!("{speaker} is {name} (score {:.2})", "{speaker} ist {name} (Ähnlichkeit {:.2})", m.score)
        } else {
            tr!("{speaker} might be {name} (score {:.2})", "{speaker} könnte {name} sein (Ähnlichkeit {:.2})", m.score)
        })
    };
    matches.iter().filter_map(line).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::align::tests::word;
    use crate::model::Segment;
    use crate::voiceprints::tests::sample;

    fn exemplar(speaker: &str, vector: &[f32]) -> Exemplar {
        Exemplar { speaker: speaker.into(), vector: vector.to_vec(), seconds: 5.0, segment: "seg-0".into(), kind: Kind::Unknown }
    }

    fn exemplars(items: &[(&str, &[f32])]) -> Exemplars {
        Exemplars { model: "m".into(), items: items.iter().map(|(s, v)| exemplar(s, v)).collect() }
    }

    fn segment(speaker: &str, t0: f64, t1: f64) -> Segment {
        let mut words = vec![word(" a", t0, (t0 + t1) / 2.0), word(" b", (t0 + t1) / 2.0, t1)];
        words.iter_mut().for_each(|w| w.speaker_id = Some(speaker.into()));
        Segment { t0, t1, words, speaker_id: Some(speaker.into()), lang: None, channel_id: "default".into(), id: format!("seg-{t0}") }
    }

    fn transcript(segments: Vec<Segment>) -> Transcript {
        let mut speakers: Vec<Speaker> = Vec::new();
        for s in &segments {
            let id = s.speaker_id.clone().unwrap();
            if !speakers.iter().any(|x| x.id == id) {
                speakers.push(Speaker { label: format!("Speaker {}", &id[1..]), id, person_id: None, confirmed: false, suggestion: None, score: None });
            }
        }
        Transcript::new(segments, speakers, Default::default())
    }

    fn db(people: &[(&str, &[f32])]) -> Voiceprints {
        let db = Voiceprints::in_memory();
        for (name, vector) in people {
            let id = db.add_person(name, true).unwrap();
            db.learn(id, "m", &[sample(vector)], None, 30).unwrap();
        }
        db
    }

    fn decisions(db: &Voiceprints, exemplars: &Exemplars) -> Vec<Decision> {
        let settings = Speakers::default();
        Matcher::new(db, "m", &settings).unwrap().identify_all(exemplars).into_iter().map(|m| m.1.decision).collect()
    }

    const ANNA: &[f32] = &[1.0, 0.0, 0.0];

    #[test]
    fn known_similar_and_unknown_voices() {
        let db = db(&[("Anna", ANNA), ("Ben", &[0.0, 1.0, 0.0])]);
        let found = decisions(&db, &exemplars(&[("S1", &[1.0, 0.1, 0.0]), ("S2", &[0.1, 0.7, 0.7]), ("S3", &[0.0, 0.0, 1.0])]));
        assert_eq!(found, [Decision::Known, Decision::Suggest, Decision::Unknown]);
        assert_eq!(decisions(&Voiceprints::in_memory(), &exemplars(&[("S1", ANNA)])), [Decision::Unknown]);
    }

    #[test]
    fn a_voice_between_two_people_is_only_suggested() {
        let db = db(&[("Anna", ANNA), ("Anne", &[0.9, 0.3, 0.0])]);
        assert_eq!(decisions(&db, &exemplars(&[("S1", &[1.0, 0.1, 0.0])])), [Decision::Suggest]);
    }

    #[test]
    fn a_split_person_is_known_twice_but_suggested_once() {
        let db = db(&[("Anna", ANNA)]);
        let found = decisions(&db, &exemplars(&[("S1", ANNA), ("S2", &[1.0, 0.2, 0.0]), ("S3", &[0.7, 0.7, 0.0])]));
        assert_eq!(found, [Decision::Known, Decision::Known, Decision::Unknown]);
    }

    #[test]
    fn mixed_voices_and_little_speech_are_only_suggested() {
        let db = db(&[("Anna", ANNA)]);
        let other: &[f32] = &[0.0, 0.0, 1.0];
        assert_eq!(decisions(&db, &exemplars(&[("S1", ANNA), ("S1", ANNA), ("S1", other)])), [Decision::Suggest]);
        let mut short = exemplars(&[("S1", ANNA)]);
        short.items[0].segment.clear();
        assert_eq!(decisions(&db, &short), [Decision::Suggest]);
    }

    #[test]
    fn telephone_speech_is_compared_with_telephone_voiceprints() {
        let db = Voiceprints::in_memory();
        let id = db.add_person("Anna", true).unwrap();
        let phone: &[f32] = &[0.0, 1.0, 0.0];
        db.learn(id, "m", &[Sample { kind: Kind::Wideband, ..sample(ANNA) }, Sample { kind: Kind::Narrowband, ..sample(phone) }], None, 30).unwrap();
        let mut call = exemplars(&[("S1", phone)]);
        call.items[0].kind = Kind::Narrowband;
        assert_eq!(decisions(&db, &call), [Decision::Known]);
        call.items[0].kind = Kind::Wideband;
        assert_eq!(decisions(&db, &call), [Decision::Unknown]);
    }

    #[test]
    fn parts_of_one_person_are_joined() {
        let db = db(&[("Anna", ANNA)]);
        let mut t = transcript(vec![segment("S1", 0.0, 4.0), segment("S2", 4.0, 12.0), segment("S3", 12.0, 20.0)]);
        let mut e = exemplars(&[("S1", ANNA), ("S2", ANNA), ("S3", &[0.0, 1.0, 0.0])]);
        let matches = identify(&mut t, &mut e, &Speakers::default(), &db).unwrap();
        assert_eq!(t.speakers.iter().map(|s| (s.id.as_str(), s.label.as_str())).collect::<Vec<_>>(), [("S2", "Anna"), ("S3", "Speaker 3")]);
        assert!(t.segments[0].speaker_id.as_deref() == Some("S2") && t.segments[0].words.iter().all(|w| w.speaker_id.as_deref() == Some("S2")));
        assert_eq!((matches.len(), e.items[0].speaker.as_str()), (2, "S2"));
        assert_eq!(summary(&matches), ["S2 is Anna (score 1.00)"]);
    }

    #[test]
    fn names_given_by_the_user_stay() {
        let db = db(&[("Anna", ANNA)]);
        let mut t = transcript(vec![segment("S1", 0.0, 4.0), segment("S2", 4.0, 12.0)]);
        t.speakers[0].label = "Berta".into();
        t.speakers[0].confirmed = true;
        identify(&mut t, &mut exemplars(&[("S1", ANNA), ("S2", ANNA)]), &Speakers::default(), &db).unwrap();
        assert_eq!(t.speakers.iter().map(|s| s.label.as_str()).collect::<Vec<_>>(), ["Berta", "Anna"]);
        // but others may join somebody the user gave that name
        t.speakers[0].label = "Anna".into();
        identify(&mut t, &mut exemplars(&[("S1", ANNA), ("S2", ANNA)]), &Speakers::default(), &db).unwrap();
        assert_eq!(t.speakers.iter().map(|s| s.id.as_str()).collect::<Vec<_>>(), ["S1"]);
    }

    #[test]
    fn people_talking_at_once_are_not_joined() {
        let db = db(&[("Anna", ANNA)]);
        let mut t = transcript(vec![segment("S1", 0.0, 10.0), segment("S2", 5.0, 12.0)]);
        identify(&mut t, &mut exemplars(&[("S1", ANNA), ("S2", ANNA)]), &Speakers::default(), &db).unwrap();
        assert_eq!(t.speakers.len(), 2);
    }

    #[test]
    fn exemplars_are_clean_long_pieces_from_everywhere() {
        let mut segments: Vec<Segment> = (0..40).map(|i| segment("S1", i as f64 * 5.0, i as f64 * 5.0 + 4.0)).collect();
        segments[0].words[0].overlap = true;
        segments.push(segment("S2", 200.0, 202.0));
        segments.push(segment("S2", 203.0, 205.0));
        segments.push(segment("S3", 206.0, 207.0));
        let channels = [(String::new(), vec![0.1; 210 * SAMPLE_RATE])];
        let found = extract(&channels, &transcript(segments), "m", &mut |clip| Ok(vec![clip.len() as f32])).unwrap();
        assert_eq!((found.of("S1").len(), found.of("S2").len(), found.of("S3").len()), (8, 1, 0));
        assert!(found.of("S1").iter().all(|e| e.segment != "seg-0" && e.vector == [4.0 * SAMPLE_RATE as f32]));
        assert!(found.of("S2")[0].segment.is_empty() && found.of("S2")[0].seconds == 4.0);
    }

    #[test]
    fn exemplars_are_stored_and_read_back() {
        let dir = tempfile::tempdir().unwrap();
        assert_eq!(Exemplars::load(dir.path()).unwrap(), None);
        let mut all = exemplars(&[("S1", ANNA), ("S2", &[0.5, 0.25, 0.0])]);
        all.items[1].kind = Kind::Narrowband;
        for encrypt in [false, true] {
            all.save(dir.path(), encrypt).unwrap();
            assert_eq!(Exemplars::load(dir.path()).unwrap().unwrap(), all);
            // one of them, never both
            assert_eq!((dir.path().join(EXEMPLARS).exists(), dir.path().join(EXEMPLARS_ENCRYPTED).exists()), (!encrypt, encrypt));
        }
        std::fs::write(dir.path().join(EXEMPLARS_ENCRYPTED), "x").unwrap();
        assert!(Exemplars::load(dir.path()).is_err());
    }

    #[test]
    fn naming_a_speaker_teaches_their_voice_only_with_consent() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(store::TRANSCRIPT);
        transcript(vec![segment("S1", 0.0, 4.0)]).save(&path).unwrap();
        exemplars(&[("S1", ANNA)]).save(dir.path(), false).unwrap();
        let (db, mut config) = (Voiceprints::in_memory(), Config::default());
        let name = |consent, config: &Config, db: Option<&Voiceprints>| name_speaker(dir.path(), "S1", " Anna ", consent, config, db);
        assert!(name(false, &config, Some(&db)).unwrap_err().to_string().contains("consent"));
        config.speakers.store_voiceprints = false;
        assert!(name(true, &config, Some(&db)).is_err());
        assert!(db.persons().unwrap().is_empty() && !Transcript::load(&path).unwrap().speakers[0].confirmed);
        assert_eq!(name(true, &config, None).unwrap(), 0);
        assert!(db.persons().unwrap().is_empty());
        config.speakers.store_voiceprints = true;
        assert_eq!(name(true, &config, Some(&db)).unwrap(), 1);
        let speaker = Transcript::load(&path).unwrap().speakers.remove(0);
        assert_eq!((speaker.label.as_str(), speaker.confirmed, speaker.person_id), ("Anna", true, Some(db.find("Anna").unwrap().unwrap().id)));
        assert_eq!(name(false, &config, Some(&db)).unwrap(), 0); // agreed before, known already
    }
}
