"""The Python app's benchmark suite on the Rust version: same audio, same scoring.

    uv run python rust/benchmarks/suite.py WORK --data ami synth-de-piper \\
        --conditions clean phone [--limit N] [--identify clean phone] \\
        [--jobs 2 --threads 6] [--tx PATH]

`tx transcribe` runs on each recording, with settings, sessions and known people of its own
in WORK, and is not repeated if its transcript is there. The Python app's results come from
the suite's "fast" pipeline and its cache (docs/BENCHMARKS.md). Both are scored by the
suite: WORK/results.md, and with --identify WORK/identify.md.

For --identify all recordings must be there, so without --limit.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import shutil
import subprocess
import tempfile
import time
import wave
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np

from transcribe.bench.suite import identify as suite
from transcribe.bench.suite import run
from transcribe.bench.suite.data import Dataset, Recording
from transcribe.core.config import Config
from transcribe.diarize.align import words_to_segments
from transcribe.storage.transcript_model import Transcript


def folder(work: Path, rec: Recording, condition: str) -> Path:
    return work / rec.dataset / rec.id / condition.replace(":", "_")


def session(work: Path, rec: Recording, condition: str) -> Path | None:
    done = list(folder(work, rec, condition).glob("transcribe/sessions/*/transcript.json"))
    return done[0].parent if done else None


def transcribe(tx: str, models: Path | None, work: Path, rec: Recording, condition: str) -> None:
    """A condition is simulated here, so the program reads the same samples as the suite."""
    if session(work, rec, condition):
        return
    home = folder(work, rec, condition)
    home.mkdir(parents=True, exist_ok=True)
    audio = run.load_audio_for(Dataset(rec.dataset), rec, condition)
    file = home / "audio.wav"
    with wave.open(str(file), "wb") as f:
        f.setparams((1, 2, 16000, 0, "NONE", ""))
        f.writeframes((np.clip(audio, -1, 1) * 32767).round().astype("<i2").tobytes())
    started = time.perf_counter()
    language = ["-l", rec.language] if rec.language else []
    done = subprocess.run([tx, "transcribe", "--no-keep-audio", *language, str(file)],
                          env={**os.environ, "XDG_DATA_HOME": str(home),
                               "XDG_CONFIG_HOME": str(work / "config"),
                               **({"TRANSCRIBE_MODELS_DIR": str(models)} if models else {})},
                          capture_output=True, text=True)
    seconds = time.perf_counter() - started
    file.unlink()
    if done.returncode:
        raise RuntimeError(f"{rec.id} [{condition}]: {done.stderr[-2000:]}")
    (home / "seconds").write_text(str(seconds))
    print(f"{rec.dataset}/{rec.id} [{condition}] {seconds / rec.duration:.3f} x real time",
          flush=True)


def score(work: Path, rec: Recording, condition: str) -> run.Result:
    found = session(work, rec, condition)
    assert found
    words = [w for s in Transcript.load(found / "transcript.json").segments for w in s.words]
    m: dict[str, float] = {"rtf_total": float((folder(work, rec, condition) / "seconds")
                                              .read_text()) / rec.duration}
    segments = words_to_segments(words, max_pause=1.0)
    run._score(rec, words, [(s.t0, s.t1, s.speaker_id or "?") for s in segments], m)
    return run.Result(rec.dataset, rec.id, rec.split, condition, "app=rust", rec.duration,
                      {k: round(float(v), 5) for k, v in m.items()})


def identify(tx: str, work: Path, name: str, split: str, conditions: list[str],
             enroll: list[str]) -> list[run.Result]:
    """Like ``bench.suite.identify``, with `tx speakers name` and `tx speakers identify`:
    half of the people are named in their first recording, then looked for in the others."""
    recs = list(Dataset(name).recordings(split))
    first: dict[str, Recording] = {}
    seen: Counter[str] = Counter()
    for rec in recs:
        for person in rec.speakers:
            first.setdefault(person, rec)
            seen[person] += 1
    people = sorted(p for p in first if seen[p] > 1)

    def copy(rec: Recording, condition: str, to: Path) -> Path:
        found = session(work, rec, condition)
        assert found
        return Path(shutil.copytree(found, to / "session", dirs_exist_ok=True))

    def call(db: Path, *args: str) -> subprocess.CompletedProcess[str]:
        env = {**os.environ, "XDG_DATA_HOME": str(db.parent),
               "XDG_CONFIG_HOME": str(work / "config")}
        return subprocess.run([tx, "speakers", "--db", str(db), *args], env=env,
                              capture_output=True, text=True)

    scores: dict[tuple[str, str, str], list[dict[str, float]]] = defaultdict(list)
    for how, fold in itertools.product(enroll, range(suite.FOLDS)):
        members = people[fold::suite.FOLDS]
        with tempfile.TemporaryDirectory(prefix="transcribe-") as tmp:
            db, enrolled = Path(tmp) / "voices.sqlite", set()
            for person, condition in itertools.product(members, how.split("/")):
                with tempfile.TemporaryDirectory(dir=tmp) as one:
                    there = copy(first[person], condition, Path(one))
                    label = suite._label_of(first[person], Transcript.load(
                        there / "transcript.json"), person)
                    if label is None:
                        continue
                    done = call(db, "name", str(there), label, person, "--consent")
                    print(f"  {person} ({condition}): {(done.stdout + done.stderr).strip()}")
                    if done.returncode == 0:
                        enrolled.add(person)
            print(f"enroll={how}, fold {fold + 1}: {len(enrolled)} of {len(members)} enrolled")
            used = {first[p].id for p in members}
            for rec, condition in itertools.product(recs, conditions):
                if rec.id in used:
                    continue
                with tempfile.TemporaryDirectory(dir=tmp) as one:
                    there = copy(rec, condition, Path(one))
                    done = call(db, "identify", str(there))
                    if done.returncode:
                        raise RuntimeError(f"{rec.id}: {done.stderr}")
                    scores[how, rec.id, condition].append(suite._score_all(
                        rec, Transcript.load(there / "transcript.json"), enrolled))
    by_id = {rec.id: rec for rec in recs}
    results = []
    for (how, rec_id, condition), folds in scores.items():
        m: dict[str, float] = {}
        for one in folds:
            m = suite._sum(m, one)
        for k in ("hyp_speakers", "ref_speakers"):
            m[k] /= len(folds)
        rec = by_id[rec_id]
        results.append(run.Result(name, rec_id, rec.split, condition, f"enroll={how},app=rust",
                                  rec.duration, {k: round(float(v), 5) for k, v in m.items()}))
    return results


def report(work: Path, results: list[run.Result], name: str) -> None:
    (work / f"{name}.jsonl").write_text(
        "".join(json.dumps(asdict(r)) + "\n" for r in results), encoding="utf-8")
    text = (run.markdown(run.summarize(results)) + "\n"
            + run.paired_markdown(run.paired(results, "app=python")))
    (work / f"{name}.md").write_text(text, encoding="utf-8")
    print(text)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("work", type=Path)
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--split", default="dev")
    ap.add_argument("--conditions", nargs="+", default=["clean"])
    ap.add_argument("--limit", type=int)
    ap.add_argument("--identify", nargs="+", metavar="CONDITION", default=[],
                    help="also: who is recognised after being named in such a recording")
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--threads", type=int, default=6, help="of each job")
    ap.add_argument("--tx", default=str(Path(__file__).parent.parent / "target/release/tx"))
    ap.add_argument("--models", type=Path, help="model folder of tx, if another one")
    a = ap.parse_args()
    a.work = a.work.resolve()
    settings = a.work / "config/transcribe/config.toml"
    settings.parent.mkdir(parents=True, exist_ok=True)
    settings.write_text(f"[asr]\ncpu_threads = {a.threads}\n\n"
                        f"[speakers]\nnum_threads = {a.threads}\n")
    todo = [(rec, condition) for name in a.data for condition in a.conditions
            for rec in list(Dataset(name).recordings(a.split))[:a.limit]]
    if not todo:
        raise SystemExit("No recordings; see `python -m transcribe.bench.suite build --help`")
    with ThreadPoolExecutor(a.jobs) as pool:
        list(pool.map(lambda x: transcribe(a.tx, a.models, a.work, *x), todo))

    engines, results = run.Engines(), []
    for rec, condition in todo:
        python = run.evaluate(Dataset(rec.dataset), rec, condition, Config(),
                              {"app": "python"}, engines)
        results += [python, score(a.work, rec, condition)]
    report(a.work, results, "results")
    if a.identify:
        python = suite.run_identify(a.data, a.split, a.conditions, a.identify, [{}], Config(),
                                    a.work / "python", a.jobs)
        for r in python:
            r.config += ",app=python"
        rust = [r for name in a.data
                for r in identify(a.tx, a.work, name, a.split, a.conditions, a.identify)]
        report(a.work, python + rust, "identify")


if __name__ == "__main__":
    main()
