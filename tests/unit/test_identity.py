import numpy as np
import pytest
from cryptography.fernet import Fernet

from tests.unit.fakes import FakeEmbedder, ScriptedWorld, fake_vad, utterance
from tests.unit.test_live_session import ArraySource
from transcribe.audio.base import SAMPLE_RATE
from transcribe.core.config import Config
from transcribe.core.events import SpeakerIdentified
from transcribe.live.session import LiveSession
from transcribe.live.streamer import StreamerConfig
from transcribe.speakers import identity
from transcribe.speakers.crypto import ENV_KEY, FernetCipher, NullCipher, make_cipher
from transcribe.speakers.identity import (
    Exemplar,
    SessionIdentity,
    apply_matches,
    enroll_vectors,
    extract_exemplars,
    load_exemplars,
    name_speaker,
    save_exemplars,
)
from transcribe.speakers.live_tracker import LiveSpeakerTracker
from transcribe.speakers.matching import Decision, Match, SpeakerMatcher
from transcribe.speakers.voiceprint_db import VoiceprintDB
from transcribe.storage.transcript_model import Segment, Speaker, Transcript, Word

DIM = 16
rng = np.random.default_rng(1)


@pytest.fixture(autouse=True)
def _reseed():
    """Each test gets the same random voices regardless of test order."""
    global rng
    rng = np.random.default_rng(1)


def voice():
    v = rng.normal(size=DIM).astype(np.float32)
    return v / np.linalg.norm(v)


def near(v, noise=0.05):
    return v + noise * rng.normal(size=DIM).astype(np.float32)


@pytest.fixture
def db():
    store = VoiceprintDB(":memory:")
    yield store
    store.close()


@pytest.fixture
def key(monkeypatch):
    k = Fernet.generate_key()
    monkeypatch.setenv(ENV_KEY, k.decode())
    return k


# --- storage -----------------------------------------------------------------------------
def test_encrypted_vectors_need_the_key(tmp_path, key):
    path = tmp_path / "vp.sqlite"
    enc = VoiceprintDB(path, FernetCipher(key))
    p = enc.add_person("Ann", consent=True)
    v = voice()
    enc.add_voiceprint(p.id, "m", v)
    raw = enc._conn.execute("SELECT vector FROM voiceprint").fetchone()[0]
    assert v.tobytes() not in raw  # not stored in clear
    assert np.allclose(enc.voiceprints("m")[0].vector, v)
    enc.close()
    with pytest.raises(RuntimeError, match="encrypted"):
        VoiceprintDB(path, NullCipher()).voiceprints("m")
    assert make_cipher(True).encrypted


def test_add_exemplars_skips_duplicates_and_caps(db):
    p = db.add_person("Ann", consent=True)
    base = voice()
    assert db.add_exemplars(p.id, "m", [base, base * 1.0001], [3, 3]) == 1
    db.add_exemplars(p.id, "m", [voice() for _ in range(10)], [3] * 10, max_per_person=5)
    assert len(db.voiceprints("m", p.id)) == 5


def test_export_import_roundtrip(tmp_path, db):
    p = db.add_person("Ann", consent=True)
    db.add_exemplars(p.id, "m", [voice(), voice()], [3, 4])
    out = tmp_path / "export.json"
    assert db.export_json(out) == 2
    other = VoiceprintDB(":memory:")
    assert other.import_json(out) == (1, 2)
    assert other.import_json(out) == (1, 0)  # idempotent: duplicates skipped
    assert other.find_person("Ann").consent_at is not None


# --- matching ----------------------------------------------------------------------------
def make_db_with(db, people):
    for name, v in people.items():
        p = db.add_person(name, consent=True)
        db.add_exemplars(p.id, "m", [near(v) for _ in range(3)], [3, 3, 3])


def test_split_speaker_is_recognised_under_every_label(db):
    ann, bob = voice(), voice()
    make_db_with(db, {"Ann": ann, "Bob": bob})
    res = SpeakerMatcher(db, "m").identify_session(
        {"S1": [near(ann)], "S2": [near(bob)], "S3": [near(ann)], "S4": [voice()], "S5": []})
    assert {sid: (r.name, r.decision) for sid, r in res.items()} == {
        "S1": ("Ann", Decision.KNOWN), "S2": ("Bob", Decision.KNOWN),
        "S3": ("Ann", Decision.KNOWN), "S4": (None, Decision.UNKNOWN),
        "S5": (None, Decision.UNKNOWN)}


def test_only_the_best_speaker_is_suggested_at_a_middling_score(db):
    axes = np.eye(DIM, dtype=np.float32)
    db.add_exemplars(db.add_person("Ann", consent=True).id, "m", [axes[0]], [3])

    def scoring(x):
        return [x * axes[0] + np.sqrt(1 - x * x) * axes[1]]

    m = SpeakerMatcher(db, "m", high=0.75, low=0.6)
    res = m.identify_session({"S1": scoring(0.7), "S2": scoring(0.65)})
    assert [r.decision for r in res.values()] == [Decision.SUGGEST, Decision.UNKNOWN]
    res = m.identify_session({"S1": scoring(0.7), "S2": scoring(0.9)})
    assert [r.decision for r in res.values()] == [Decision.UNKNOWN, Decision.KNOWN]


def test_voiceprints_of_the_same_channel_type_are_preferred(db):
    wide, phone, old = np.eye(DIM, dtype=np.float32)[:3]
    ann = db.add_person("Ann", consent=True)
    for v, kind in ((wide, "wideband"), (phone, "narrowband"), (old, "unknown")):
        db.add_exemplars(ann.id, "m", [v], [3], kind)
    bob = db.add_person("Bob", consent=True)  # never heard on the phone
    bob_voice = np.eye(DIM, dtype=np.float32)[3]
    db.add_exemplars(bob.id, "m", [bob_voice], [3], "wideband")
    m = SpeakerMatcher(db, "m")

    def score(v, kind, who=ann):
        return dict(m.score_all(v, kind))[who.id]

    assert score(phone, "narrowband") == pytest.approx(1)
    assert score(wide, "narrowband") == pytest.approx(0)
    assert score(phone, "wideband") == pytest.approx(0)
    assert score(old, "wideband") > 0.5  # stored before channel types: still used
    assert score(phone, "unknown") > 0.3  # everything
    assert score(bob_voice, "narrowband", bob) == pytest.approx(1)  # better than nothing


def test_margin_turns_ambiguous_match_into_suggestion(db):
    ann = voice()
    twin = ann + 0.02 * voice()
    make_db_with(db, {"Ann": ann, "Twin": twin})
    res = SpeakerMatcher(db, "m").identify(near(ann, 0.01))
    assert res.decision is Decision.SUGGEST


def test_empty_db_returns_unknown(db):
    assert SpeakerMatcher(db, "m").identify_session({"S1": [voice()]})["S1"].decision \
        is Decision.UNKNOWN


# --- exemplars & identities --------------------------------------------------------------
def transcript_with(segments):
    return Transcript(segments=segments, speakers={
        s.speaker_id: Speaker(s.speaker_id, f"Speaker {s.speaker_id[1:]}")
        for s in segments})


def test_extract_exemplars_gates_quality():
    audio = np.full(20 * SAMPLE_RATE, 0.1, np.float32)
    overlap_word = Word(" x", 6, 9, speaker_id="S2", overlap=True)
    segs = [Segment(0, 4, [Word(" a", 0, 4)], "S1", id="1"),
            Segment(4.5, 5, [Word(" b", 4.5, 5)], "S1", id="2"),
            Segment(6, 9, [overlap_word], "S2", id="3"),
            Segment(10, 11.8, [Word(" c", 10, 11.8)], "S3", id="4"),
            Segment(12, 13.5, [Word(" d", 12, 13.5)], "S3", id="5")]
    ex = extract_exemplars(audio, transcript_with(segs), FakeEmbedder())
    assert [(e.speaker_id, e.segment_id) for e in ex] == [("S1", "1"), ("S3", "")]
    assert ex[1].duration == pytest.approx(3.3)  # S3: concatenated short segments


@pytest.mark.parametrize("encrypted", [False, True])
def test_exemplars_roundtrip(tmp_path, key, encrypted):
    cipher = make_cipher(encrypted)
    ex = [Exemplar("S1", voice(), 3.0, "a"), Exemplar("S2", voice(), 2.5, "b")]
    path = save_exemplars(tmp_path, ex, "m", cipher)
    assert path.name.endswith(".enc") == encrypted
    model, back = load_exemplars(tmp_path, cipher)
    assert model == "m" and [e.speaker_id for e in back] == ["S1", "S2"]
    assert np.allclose(back[0].vector, ex[0].vector)


def test_exemplars_come_from_the_whole_recording():
    """S1 is Ann in the first half (long lines) and someone else in the second."""
    segs, t = [], 0
    for i in range(20):
        d = 6 if i < 10 else 4
        segs.append(Segment(t, t + d, [Word(" a", t, t + d)], "S1", id=str(i)))
        t += d + 1
    ex = extract_exemplars(np.full(t * SAMPLE_RATE, 0.1, np.float32), transcript_with(segs),
                           FakeEmbedder(), per_speaker=4)
    assert [e.segment_id for e in ex] == ["0", "5", "10", "15"]  # of the 16 longest
    assert len({e.segment_id for e in extract_exemplars(
        np.full(t * SAMPLE_RATE, 0.1, np.float32), transcript_with(segs), FakeEmbedder())}) == 8


def test_exemplars_know_their_channel_type(tmp_path):
    noise = rng.normal(size=8 * SAMPLE_RATE).astype(np.float32) * 0.1
    spectrum = np.fft.rfft(noise)
    spectrum[np.fft.rfftfreq(len(noise), 1 / SAMPLE_RATE) > 3400] = 0
    phone = np.fft.irfft(spectrum, len(noise)).astype(np.float32)
    # one of two participants of the same recording has dialled in
    segs = [Segment(0, 8, [Word(" a", 0, 8)], "S1", id="1"),
            Segment(8, 16, [Word(" b", 8, 16)], "S2", id="2")]
    ex = extract_exemplars(np.concatenate([noise, phone]), transcript_with(segs), FakeEmbedder())
    expected = {"S1": "wideband", "S2": "narrowband"}
    assert identity.channel_types(ex) == expected
    save_exemplars(tmp_path, ex, "m")
    assert identity.channel_types(load_exemplars(tmp_path)[1]) == expected


def known(name="Ann", pid=1):
    return Match(pid, name, 0.9, Decision.KNOWN)


def split_transcript():
    """S1 (3 s), S2 (5 s), S3 (1 s), S4 (2 s), one after the other."""
    t, segs = 0, []
    for i, seconds in enumerate((3, 5, 1, 2), 1):
        segs.append(Segment(t, t + seconds, [Word(" x", t, t + seconds, speaker_id=f"S{i}")],
                            f"S{i}", id=str(i)))
        t += seconds
    return transcript_with(segs)


def test_merge_known_joins_labels_of_one_person():
    t = split_transcript()
    matches = {"S1": known(), "S2": known(), "S3": Match(1, "Ann", 0.7, Decision.SUGGEST),
               "S4": known("Bob", 2)}
    apply_matches(t, matches)
    assert identity.merge_known(t, matches) == {"S1": "S2"}  # into the one with more speech
    assert [s.speaker_id for s in t.segments] == ["S2", "S2", "S3", "S4"]
    assert t.segments[0].words[0].speaker_id == "S2"
    assert set(t.speakers) == {"S2", "S3", "S4"} and t.speakers["S2"].label == "Ann"


def test_merge_known_respects_names_given_by_the_user():
    t = split_transcript()
    t.speakers["S1"] = Speaker("S1", "Ann", None, confirmed=True)  # named without enrolling
    t.speakers["S2"] = Speaker("S2", "Carla", None, confirmed=True)
    matches = {sid: known() for sid in ("S1", "S2", "S3")}
    apply_matches(t, matches)
    assert identity.merge_known(t, matches) == {"S3": "S1"}
    assert t.speakers["S2"].label == "Carla" and t.speakers["S1"].confirmed


def test_merge_known_keeps_people_talking_at_once_apart():
    segs = [Segment(0, 5, [Word(" x", 0, 5)], "S1", channel_id="mic", id="1"),
            Segment(1, 4, [Word(" y", 1, 4)], "S2", channel_id="system", id="2")]
    t = transcript_with(segs)
    matches = {"S1": known(), "S2": known()}
    assert identity.merge_known(t, matches) == {} and len(t.speakers) == 2


@pytest.mark.parametrize("merge", [True, False])
def test_process_session_merges_split_person(tmp_path, db, merge):
    voices = {0.1: voice(), 0.2: voice()}  # loudness -> voice

    class ByLoudness:
        model_id = "m"

        def embed(self, audio):
            return near(voices[round(float(audio[0]), 1)], 0.02)

    make_db_with(db, {"Ann": voices[0.1]})
    segs = [Segment(i * 4, i * 4 + 4, [Word(" x", i * 4, i * 4 + 4, speaker_id=sid)], sid,
                    id=str(i)) for i, sid in enumerate(("S1", "S2", "S3"))]
    audio = np.repeat(np.float32([0.1, 0.2, 0.1]), 4 * SAMPLE_RATE)
    config = Config()
    config.speakers.merge_known = merge
    t = transcript_with(segs)
    matches = identity.process_session(tmp_path, audio, t, ByLoudness(), config, db)
    left = {"S1", "S2"} if merge else {"S1", "S2", "S3"}
    assert set(t.speakers) == set(matches) == left
    assert [t.speakers[s.speaker_id].label for s in t.segments] == ["Ann", "Speaker 2", "Ann"]
    # the stored exemplars follow
    assert {e.speaker_id for e in load_exemplars(tmp_path)[1]} == left


def test_apply_matches_respects_confirmed():
    t = Transcript(speakers={"S1": Speaker("S1", "Speaker 1"),
                             "S2": Speaker("S2", "Speaker 2"),
                             "S3": Speaker("S3", "Carla", 7, confirmed=True)})
    changed = apply_matches(t, {
        "S1": Match(1, "Ann", 0.9, Decision.KNOWN),
        "S2": Match(2, "Bob", 0.7, Decision.SUGGEST),
        "S3": Match(1, "Ann", 0.95, Decision.KNOWN)})
    assert changed == ["S1", "S2"]
    assert (t.speakers["S1"].label, t.speakers["S1"].person_id) == ("Ann", 1)
    assert (t.speakers["S2"].label, t.speakers["S2"].suggestion) == ("Speaker 2", "Bob")
    assert t.speakers["S3"].label == "Carla"


def test_enroll_requires_consent_and_storage(db):
    cfg = Config()
    with pytest.raises(PermissionError, match="consent"):
        enroll_vectors(db, "Ann", "m", [voice()], [3], consent=False, config=cfg)
    assert enroll_vectors(db, "Ann", "m", [voice()], [3], consent=True, config=cfg)[1] == 1
    cfg.speakers.store_voiceprints = False
    with pytest.raises(PermissionError, match="disabled"):
        enroll_vectors(db, "Ann", "m", [voice()], [3], consent=True, config=cfg)


def test_name_speaker_enrolls_and_confirms(tmp_path, db):
    t = transcript_with([Segment(0, 3, [Word(" hi", 0, 3)], "S2", id="1")])
    t.save(tmp_path / "transcript.json")
    save_exemplars(tmp_path, [Exemplar("S2", voice(), 3.0, "1", "narrowband")], "m")
    added = name_speaker(tmp_path, tmp_path / "transcript.json", "S2", "Ann", Config(),
                         consent=True, db=db)
    assert added == 1
    spk = Transcript.load(tmp_path / "transcript.json").speakers["S2"]
    assert (spk.label, spk.confirmed, spk.person_id) == ("Ann", True, db.find_person("Ann").id)
    assert [vp.channel_type for vp in db.voiceprints("m")] == ["narrowband"]


# --- live --------------------------------------------------------------------------------
def test_live_session_identifies_enrolled_speaker(tmp_path, db, monkeypatch):
    # FakeEmbedder gives one "voice" per language; enroll the German voice as Anna.
    german = FakeEmbedder().embed(np.full(SAMPLE_RATE, 0.1, np.float32))
    p = db.add_person("Anna", consent=True)
    db.add_exemplars(p.id, "fake", [german], [3.0])
    monkeypatch.setattr(identity, "open_db", lambda config, path=None: db)
    words = (utterance("hallo zusammen wie geht es", 0.3, "de")
             + utterance("fine thanks and you", 3.0, "en"))
    world = ScriptedWorld(words)
    session = LiveSession(
        ArraySource(world.audio(5.5)), world, tmp_path, ["de", "en"], fake_vad,
        embedder=FakeEmbedder(), tracker=LiveSpeakerTracker(),
        streamer_config=StreamerConfig(step=0.5),
        identity=SessionIdentity(Config(), FakeEmbedder(), db))
    events = []
    session.bus.subscribe(events.append)
    final = session.run_sync()
    ids = [e for e in events if isinstance(e, SpeakerIdentified)]
    assert [(e.speaker_id, e.label, e.decision) for e in ids] == [("S1", "Anna", "known")]
    assert final.speakers["S1"].label == "Anna" and final.speakers["S2"].label == "Speaker 2"
    assert (tmp_path / "exemplars.npz").exists()


def test_weak_speaker_is_only_suggested(db):
    from transcribe.speakers.identity import match_speakers

    ann = voice()
    make_db_with(db, {"Ann": ann})
    res = match_speakers(SpeakerMatcher(db, "m"), {"S1": [near(ann)]}, weak={"S1"})
    assert (res["S1"].name, res["S1"].decision) == ("Ann", Decision.SUGGEST)


def test_mixed_speaker_is_only_suggested(db):
    from transcribe.speakers.identity import match_speakers

    ann, bob = voice(), voice()
    make_db_with(db, {"Ann": ann})
    m = SpeakerMatcher(db, "m")
    clean = match_speakers(m, {"S1": [near(ann) for _ in range(4)]})
    assert clean["S1"].decision is Decision.KNOWN
    mixed = match_speakers(m, {"S1": [near(ann), near(ann), near(bob), near(bob)]})
    assert mixed["S1"].decision is Decision.SUGGEST
