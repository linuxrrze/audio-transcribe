"""Are people who were named once recognised in later recordings?

Works on datasets in which the same people appear in several recordings (AMI: 4 meetings
per group). It goes through the same code as the app:

1. *Enroll:* the first recording of a person runs through the offline pipeline; the
   person's largest label is named with ``name_speaker`` (its voiceprints are stored).
2. *Recognise:* every other recording runs through the pipeline and
   ``identify_exemplars`` labels its speakers from the voiceprints.

Only half of the people are enrolled at a time (two folds), so every meeting also has
strangers, who must not get anyone's name. Recordings used for enrollment in a fold are
not scored in it. Rates are shares of reference speech, both folds added up:

    not named            speech of enrolled people not under their own name
    not even suggested   ... and not under a label with their name as suggestion either
    wrong name           speech of anyone (enrolled or not) under another person's name;
                         includes what diarization mixed into a correctly named label
    wrong label          speech under labels named after someone other than the person
                         heard most in them - the errors of identification itself
    wrong suggestion     the same for suggestions ("Is this X?")

plus the usual cpWER / DER / impurity / speaker count, which show what merging the labels
of one known person changes.

Recordings are prepared in parallel (``--jobs``). Voice embeddings are cached by the audio
they were computed from, so a second run takes seconds and stays correct when the code that
cuts or groups the audio changes.
"""

from __future__ import annotations

import copy
import hashlib
import itertools
import json
import multiprocessing
import os
import tempfile
from collections import defaultdict
from collections.abc import Callable
from concurrent.futures import Executor, Future, ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from transcribe.bench.suite import run
from transcribe.bench.suite.data import Dataset, Recording
from transcribe.core.config import Config
from transcribe.speakers.embedder import Embedder
from transcribe.speakers.identity import (
    Exemplar,
    extract_exemplars,
    identify_exemplars,
    name_speaker,
    save_exemplars,
)
from transcribe.speakers.voiceprint_db import VoiceprintDB
from transcribe.storage.transcript_model import Segment, Speaker, Transcript, Word

FOLDS = 2


class CachingEmbedder:
    """Embeddings of one recording, kept in ``path`` by a hash of the audio clip."""

    def __init__(self, load: Callable[[], Embedder], model_id: str, path: Path) -> None:
        self.model_id, self._load, self._path = model_id, load, path
        self._embedder: Embedder | None = None
        self._new = False
        self._seen: dict[str, np.ndarray] = {}
        if path.exists():
            with np.load(path) as data:
                self._seen = dict(zip(data["keys"].tolist(), data["vectors"], strict=True))

    def embed(self, audio: np.ndarray) -> np.ndarray:
        k = hashlib.sha1(np.ascontiguousarray(audio, np.float32).tobytes()).hexdigest()
        if k not in self._seen:
            self._embedder = self._embedder or self._load()
            self._seen[k] = self._embedder.embed(audio)
            self._new = True
        return self._seen[k]

    def save(self) -> None:
        if self._new:
            tmp = self._path.with_name(self._path.stem + ".tmp.npz")
            np.savez(tmp, keys=np.array(list(self._seen)), vectors=np.stack(
                list(self._seen.values())))
            tmp.replace(self._path)


@dataclass
class Prepared:
    transcript: Transcript  # speakers from the pipeline, nobody named
    exemplars: list[Exemplar]


_engines: run.Engines | None = None  # one per worker process


def _prepare(ds_name: str, rec: Recording, condition: str, c: Config) -> Prepared:
    global _engines
    _engines = engines = _engines or run.Engines()
    cache = run.cache_dir(rec, condition)
    cache.mkdir(parents=True, exist_ok=True)
    audio = _audio(Dataset(ds_name), rec, condition, cache / "audio.npy")
    model = c.speakers.embedding_model
    embedder = CachingEmbedder(lambda: engines.embedder(c), model, cache / f"emb-{model}.npz")
    words, _ = run.offline_words(rec, condition, lambda: audio, c, engines, embedder)
    t = _transcript(words)
    exemplars = extract_exemplars(audio, t, embedder)
    embedder.save()
    return Prepared(t, exemplars)


def _audio(ds: Dataset, rec: Recording, condition: str, path: Path) -> np.ndarray:
    """Simulating a condition takes up to a minute per meeting: keep the result (~4 MB per
    minute of audio)."""
    if condition == "clean":
        return run.load_audio_for(ds, rec, condition)
    if not path.exists():
        tmp = path.with_name("audio.tmp.npy")
        np.save(tmp, run.load_audio_for(ds, rec, condition))
        tmp.replace(path)
    return np.load(path)


def _score_all(rec: Recording, t: Transcript, enrolled: set[str]) -> dict[str, float]:
    m = score(rec, t, enrolled)
    run._score(rec, [w for s in t.segments for w in s.words],
               [(s.t0, s.t1, s.speaker_id or "?") for s in t.segments], m)
    return m


def _overlaps(ref: list[tuple[float, float, str]], segments: list[Segment]
              ) -> dict[tuple[str, str], float]:
    """Seconds of each reference speaker under each label."""
    out: dict[tuple[str, str], float] = defaultdict(float)
    for a, b, person in ref:
        for s in segments:
            d = min(b, s.t1) - max(a, s.t0)
            if d > 0 and s.speaker_id:
                out[person, s.speaker_id] += d
    return out


def score(rec: Recording, transcript: Transcript, enrolled: set[str]) -> dict[str, float]:
    m = dict.fromkeys(("id_not_named", "id_missed", "id_wrong", "id_wrong_label",
                       "id_wrong_suggestion", "id_known_total", "id_total"), 0.0)
    overlaps = _overlaps(rec.ref_turns(), transcript.segments)
    mostly = _majority(overlaps)
    for (person, sid), seconds in overlaps.items():
        spk = transcript.speakers[sid]
        name = spk.label if spk.person_id is not None else None
        m["id_total"] += seconds
        if name not in (None, person):
            m["id_wrong"] += seconds
        if name not in (None, mostly[sid][1]):
            m["id_wrong_label"] += seconds
        if spk.suggestion not in (None, mostly[sid][1]):
            m["id_wrong_suggestion"] += seconds
        if person in enrolled:
            m["id_known_total"] += seconds
            if name != person:
                m["id_not_named"] += seconds
                if spk.suggestion != person:
                    m["id_missed"] += seconds
    return m


def _majority(overlaps: dict[tuple[str, str], float]) -> dict[str, tuple[float, str]]:
    """Label -> (seconds, person) of the person heard most under it."""
    best: dict[str, tuple[float, str]] = {}
    for (person, sid), seconds in overlaps.items():
        best[sid] = max(best.get(sid, (0.0, "")), (seconds, person))
    return best


def _transcript(words: list[Word]) -> Transcript:
    from transcribe.diarize.align import words_to_segments

    segs = words_to_segments(words, max_pause=1.0)
    t = Transcript(segs, {s.speaker_id: Speaker(s.speaker_id, f"Speaker {s.speaker_id[1:]}")
                          for s in segs if s.speaker_id})
    t.number_segments(force=True)
    return t


def _sum(a: dict[str, float], b: dict[str, float]) -> dict[str, float]:
    return {k: a.get(k, 0.0) + b.get(k, 0.0) for k in a.keys() | b.keys()}


def _enroll(people: list[str], first: dict[str, Recording], how: str, c: Config,
            prepared: dict[tuple[str, str], Prepared], db: VoiceprintDB,
            progress: run.ProgressFn) -> set[str]:
    """Name each person in their first recording, as a user would. Returns who worked."""
    enrolled = set()
    for person in people:
        for condition in how.split("/"):
            p = prepared[first[person].id, condition]
            sid = _label_of(first[person], p.transcript, person)
            if sid is None:
                continue
            with tempfile.TemporaryDirectory(prefix="transcribe-") as tmp:
                session = Path(tmp)
                p.transcript.save(session / "transcript.json")
                save_exemplars(session, p.exemplars, c.speakers.embedding_model)
                try:
                    name_speaker(session, session / "transcript.json", sid, person, c,
                                 consent=True, db=db)
                    enrolled.add(person)
                except ValueError as e:  # voices mixed, too little speech
                    progress(f"  {person} not enrolled ({condition}): {e}")
    return enrolled


def run_identify(datasets: list[str], split: str, conditions: list[str], enroll: list[str],
                 grid: list[dict[str, str]], base: Config, out: Path, jobs: int = 4,
                 progress: run.ProgressFn = print) -> list[run.Result]:
    """Results (one per recording, condition and setting) go to ``out/results.jsonl``,
    which is replaced. ``enroll``: conditions of the enrollment recording, "clean/phone"
    enrolls from both."""
    base = copy.deepcopy(base)
    base.asr.cpu_threads = base.speakers.num_threads = max(1, (os.cpu_count() or 4) // jobs)
    results = []
    with ProcessPoolExecutor(jobs, multiprocessing.get_context("spawn")) as pool:
        for name, overrides in itertools.product(datasets, grid):
            recs = list(Dataset(name).recordings(split))
            if not recs:
                raise FileNotFoundError(f"Dataset {name!r} not built; see `build --help`")
            results += _run_one(name, recs, conditions, enroll, overrides,
                                run.configure(base, overrides), pool, progress)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.jsonl").write_text(
        "".join(json.dumps(asdict(r)) + "\n" for r in results), encoding="utf-8")
    return results


def _run_one(name: str, recs: list[Recording], conditions: list[str], enroll: list[str],
             overrides: dict[str, str], c: Config, pool: Executor,
             progress: run.ProgressFn) -> list[run.Result]:
    first: dict[str, Recording] = {}
    seen: dict[str, int] = defaultdict(int)
    for rec in recs:
        for person in rec.speakers:
            first.setdefault(person, rec)
            seen[person] += 1
    people = sorted(p for p in first if seen[p] > 1)
    if not people:
        raise ValueError(f"Nobody appears in more than one recording of {name!r}")

    sources = {first[p].id for p in people}
    enroll_conditions = {x for how in enroll for x in how.split("/")}
    todo = {(rec.id, cond): pool.submit(_prepare, name, rec, cond, c)
            for rec in recs for cond in dict.fromkeys([*conditions, *sorted(enroll_conditions)])
            if cond in conditions or rec.id in sources}
    prepared = {}
    for (rec_id, cond), future in todo.items():
        prepared[rec_id, cond] = future.result()
        progress(f"{name}/{rec_id} [{cond}] prepared")

    scores: dict[tuple[str, str, str], list[Future]] = defaultdict(list)
    for how, fold in itertools.product(enroll, range(FOLDS)):
        members = people[fold::FOLDS]
        db = VoiceprintDB(":memory:")
        enrolled = _enroll(members, first, how, c, prepared, db, progress)
        progress(f"enroll={how}, fold {fold + 1}: {len(enrolled)} of {len(members)} enrolled")
        used = {first[p].id for p in members}
        for rec, cond in itertools.product(recs, conditions):
            if rec.id in used:
                continue
            p = prepared[rec.id, cond]
            t = copy.deepcopy(p.transcript)
            if p.exemplars:
                identify_exemplars(t, c.speakers.embedding_model, p.exemplars, c, db)
            scores[how, rec.id, cond].append(pool.submit(_score_all, rec, t, enrolled))
        db.close()

    by_id = {rec.id: rec for rec in recs}
    results = []
    for (how, rec_id, cond), futures in scores.items():
        m: dict[str, float] = {}
        for f in futures:
            m = _sum(m, f.result())
        for k in ("hyp_speakers", "ref_speakers"):
            m[k] /= len(futures)
        rec = by_id[rec_id]
        results.append(run.Result(name, rec.id, rec.split, cond,
                                  run.label({"enroll": how, **overrides}), rec.duration,
                                  {k: round(float(v), 5) for k, v in m.items()}))
    return results


def _label_of(rec: Recording, t: Transcript, person: str) -> str | None:
    """The label a user would name ``person``: the largest one that is mostly them."""
    best = _majority(_overlaps(rec.ref_turns(), t.segments))
    mine = [(seconds, sid) for sid, (seconds, who) in best.items() if who == person]
    return max(mine)[1] if mine else None
