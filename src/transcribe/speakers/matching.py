"""Open-set speaker identification against the voiceprint DB."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from enum import Enum

import numpy as np

from transcribe.audio.bandwidth import NARROWBAND, UNKNOWN, WIDEBAND
from transcribe.speakers.voiceprint_db import VoiceprintDB


def l2norm(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 0 else v


class Decision(Enum):
    KNOWN = "known"  # score >= high threshold: label automatically
    SUGGEST = "suggest"  # between thresholds: ask the user ("Is this Alice?")
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class Match:
    person_id: int | None
    name: str | None
    score: float
    decision: Decision


class SpeakerMatcher:
    """Open-set identification against the voiceprint DB.

    Score = mean of the cosine to a person's centroid and to their best-k exemplars.
    Raw speaker-embedding cosines are inflated by shared channel/room characteristics
    (different people in one recording can score ~0.8), so a decision needs both an
    absolute threshold and a ``margin`` over the best competing candidate.
    """

    def __init__(self, db: VoiceprintDB, model_id: str, high: float = 0.75, low: float = 0.60,
                 margin: float = 0.10, top_k: int = 3) -> None:
        if low > high:
            raise ValueError("low threshold must not exceed high threshold")
        self.db, self.model_id = db, model_id
        self.high, self.low, self.margin, self.top_k = high, low, margin, top_k
        self.reload()

    def reload(self) -> None:
        by_person: dict[int, list[tuple[str, np.ndarray]]] = defaultdict(list)
        for vp in self.db.voiceprints(self.model_id):
            by_person[vp.person_id].append((vp.channel_type, l2norm(vp.vector)))
        self._exemplars = {ch: {pid: np.stack(_for_channel(vecs, ch))
                                for pid, vecs in by_person.items()}
                           for ch in (WIDEBAND, NARROWBAND, UNKNOWN)}
        self._centroids = {ch: {pid: l2norm(m.mean(axis=0)) for pid, m in people.items()}
                           for ch, people in self._exemplars.items()}
        self._names = {p.id: p.display_name for p in self.db.persons()}

    @property
    def empty(self) -> bool:
        return not self._exemplars

    def score_all(self, embedding: np.ndarray, channel_type: str = UNKNOWN
                  ) -> list[tuple[int, float]]:
        """(person, score), best first, against voiceprints suited to ``channel_type``."""
        e = l2norm(np.asarray(embedding, dtype=np.float32))
        ch = channel_type if channel_type in self._exemplars else UNKNOWN
        scores = []
        for pid, ex in self._exemplars[ch].items():
            sims = np.sort(ex @ e)[::-1][: self.top_k]
            scores.append((pid, 0.5 * float(self._centroids[ch][pid] @ e)
                           + 0.5 * float(sims.mean())))
        return sorted(scores, key=lambda s: s[1], reverse=True)

    def _decide(self, pid: int, score: float, competitor: float) -> Match:
        if score >= self.high and score - competitor >= self.margin:
            return Match(pid, self._names.get(pid), score, Decision.KNOWN)
        if score >= self.low:
            return Match(pid, self._names.get(pid), score, Decision.SUGGEST)
        return Match(None, None, score, Decision.UNKNOWN)

    def identify(self, embedding: np.ndarray, channel_type: str = UNKNOWN) -> Match:
        scores = self.score_all(embedding, channel_type)
        if not scores:
            return Match(None, None, 0.0, Decision.UNKNOWN)
        pid, score = scores[0]
        runner_up = scores[1][1] if len(scores) > 1 else -1.0
        return self._decide(pid, score, runner_up)

    def identify_session(self, speakers: dict[str, list[np.ndarray]],
                         channel_types: dict[str, str] | None = None) -> dict[str, Match]:
        """Identify all speakers of a session, each by the centroid of its exemplars.

        Several speakers may be the same person: diarization splits people, the more the
        longer the recording. So the margin is measured against other *persons* only, not
        against other speakers of the session. But a middling score means less once a
        better match for that person is in the session: only a person's best speaker is
        suggested from the low threshold on, any other needs the high one.
        """
        types = channel_types or {}
        result = {sid: self.identify(np.mean([l2norm(e) for e in vecs], axis=0),
                                       types.get(sid, UNKNOWN))
                  if vecs else Match(None, None, 0.0, Decision.UNKNOWN)
                  for sid, vecs in speakers.items()}
        best: dict[int | None, float] = {}
        for m in result.values():
            best[m.person_id] = max(m.score, best.get(m.person_id, 0.0))
        return {sid: m if m.score >= self.high or m.score == best[m.person_id]
                else Match(None, None, m.score, Decision.UNKNOWN)
                for sid, m in result.items()}


def _for_channel(vecs: list[tuple[str, np.ndarray]], channel_type: str) -> list[np.ndarray]:
    """A person's voiceprints to compare with speech from ``channel_type``.

    The telephone band changes a voice's embedding, so telephone speech is compared with
    telephone voiceprints and wideband speech with the others - if the person has any.
    """
    if channel_type == NARROWBAND:
        fit = [v for ch, v in vecs if ch == NARROWBAND]
    elif channel_type == WIDEBAND:
        fit = [v for ch, v in vecs if ch != NARROWBAND]
    else:
        fit = []
    return fit or [v for _, v in vecs]
