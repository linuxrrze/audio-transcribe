# Transcribe in Rust

A port of the Python app in this repository, started on the branch `rust`: one program
without Python, built like [pkcs11-manager](https://github.com/linuxrrze/pkcs-manager)
(a Rust crate with a Slint window). The Python app stays the reference until this one can do
the same. Both use the same `config.toml`, model folder and session folders, so they can be
used side by side and compared, also with the benchmark suite's data.

## Build

    cargo build --release                  # command line only
    cargo build --release --features gui   # with the window (`tx gui`)

Needs a C++ compiler and CMake (for whisper.cpp), on Linux also `pkg-config` and
`libasound2-dev`, and for the window `libfontconfig1-dev`. The first build downloads sherpa-onnx's library from
GitHub (or set `SHERPA_ONNX_LIB_DIR`). GPU: add the feature `vulkan`, `metal` or `cuda`
(not tried yet).

`tx transcribe` downloads the models it needs the first time, and the window offers to.
`tx models list` and `tx models download` do it separately. The Python app finds the speaker
models and `ggml:` models that were downloaded here, and the other way round.

## What takes the place of what

| Python app | here |
|---|---|
| faster-whisper, or whisper.cpp as a server process | whisper.cpp linked in (`whisper-rs`), `asr.rs` |
| sherpa-onnx (speakers, voice embeddings) | the same library and models (`sherpa-onnx`), `diarize.rs` |
| sherpa-onnx `FastClustering` | not in its Rust interface: `kodama`, `cluster.rs` |
| Silero VAD from faster-whisper | Silero in whisper.cpp, same rules for regions, `vad.rs` |
| PyAV (FFmpeg) | `symphonia`, libopus and `rubato`; an installed program `ffmpeg` for the rest, `audio.rs` |
| model download from Hugging Face and GitHub | the same files with `ureq`, `models.rs` |
| voiceprints: `sqlite3`, NumPy | the same database (`rusqlite`) and `exemplars.npz`, `voiceprints.rs`, `identity.rs`, `npz.rs` |
| PortAudio; WASAPI loopback; a helper program on macOS | `cpal`, which records outputs, too; on Linux `parec` for all; on macOS the same helper for single applications; `live/capture.rs`, `pulse.rs`, `tap.rs` |
| `cryptography` (Fernet), `keyring` | the same format with `aes`, `cbc`, `hmac`, and the same entry in the keyring (`secret-service`, `keyring`), `crypto.rs` |
| `live/`, `asr/streaming.py`, `speakers/live_tracker.py` | `live/` |
| PySide6 | Slint, `gui.rs` and `ui/`; playing: `cpal`, `player.rs` |
| gettext | Slint's bundled translations, `lang/`; elsewhere both texts side by side in `tr!`, `lang.rs`, and the command line's help in `german.rs` |

## Status

| | |
|---|---|
| Transcribing files: speakers, languages, second speaker pass, vocabulary | works |
| Sessions (same format); export as txt, md, srt, vtt, json | works |
| Transcribing a session again (`tx refine`, and in the window); sessions with several channels | works |
| Window: sessions, transcribing a file | works; ✓ after a title: transcribed once more, ●: recorded |
| English and German: window, command line, messages; `TRANSCRIBE_LANG` | works; messages about wrong arguments and from libraries are English |
| Window: asks before it closes while something is recorded, transcribed, downloaded or saved | works; a recording is stopped properly then |
| Window: correcting text and speakers, joining speakers, vocabulary (also import and export), settings, setting up again | works |
| Window: playing, following the line that is heard | works with ALSA's file output; not heard on a real sound card yet |
| First-run setup in the window and as `tx setup`: models for the computer, languages | works |
| Window: known people: add, rename, join, consent, notes, single voiceprints, delete, learn from a recording, import and export | works |
| Model download: command line and window | works |
| Opus (WebM, Ogg voice messages), mono and stereo | works |
| AMR, WMA, Opus with more than two channels | works if `ffmpeg` is installed |
| Known speakers: naming, recognising, suggestions, joining split speakers; `tx speakers` | works |
| Encrypted voiceprints (`speakers.encrypt_voiceprints`) | works, and both apps read each other's, tried with the key in `TRANSCRIBE_VOICEPRINT_KEY`; the keyring only in the workflow |
| Learning a voice from the microphone: window, `tx speakers enroll --record` | written, tried only without a microphone |
| Changing sessions: `tx sessions list, speakers, rename, merge, assign, edit` | works |
| Levels of all devices: `tx levels`, “Check devices…” | works, tried without real devices |
| Live transcription, `tx live` and in the window: microphone, what the computer plays, both (calls, echoes left out), one application; speakers and known people at once; transcribing the recording again at the end | works on Linux, tried with a PulseAudio server without real devices |
| – on Windows and macOS: microphone and what the computer plays | written, not tried at all |
| – one application on macOS | written, not tried at all |
| A recording that was interrupted | all but the last 10 seconds are there; `tx refine` completes the session |
| Debian package | works on Ubuntu 26.04; the workflow tries it on Debian 13 and Ubuntu 24.04, too |
| ZIP files for Windows and macOS | the workflow builds both, opens the window and transcribes a sentence on clean systems |

First comparison, both with whisper.cpp `small` on the CPU. One short recording each: enough
to see that nothing is broken, not to rank them.

| | Python | Rust |
|---|---|---|
| Synthetic dialogue, German and English, 41 s | | all 8 sentences, 2 of 2 speakers right |
| – word times, Rust against Python | | median 0.00 s, at most 0.03 s apart |
| – speech recognition alone | 18.1 s | 17.9 s |
| AMI IS1008a, minutes 2–5, 4 people: word errors | 28.5 % | 25.6 % |
| – speakers found | 5 | 4 |

Known speakers, against the Python app: on the same sessions and database both take the same
pieces of speech and give the same names, suggestions and scores (the dialogue, and five
minutes each of AMI ES2011b and c with voices named in ES2011a). In those two meetings all
four names given were right; the other two speakers stayed unnamed.

Live transcription of the dialogue (`small` on the CPU, `examples/latency.rs`): a sentence is
in the transcript 2.1 to 2.5 s after it ends (median of two runs), at most 8.1 s, which is the
first sentence of somebody who goes on talking. The Python app with faster-whisper: 4.0 s and
7.6 s (`../docs/BENCHMARKS.md`). In a simulated call, in which the microphone also heard the
other person from the loudspeakers, the final transcript had every sentence once and with the
right speaker.

How: whisper.cpp encodes 30 seconds even for four. Live, it only encodes what is there and one
second more (`audio_context` in `asr.rs`): 0.5 s instead of 2 s, with nearly the same text and
word times on ten pieces of the dialogue. So a second engine is not needed. Files and the
transcription after a recording still use all 30 seconds, as Whisper was trained.

## What the Python app has and this does not

The condition for taking its place. Compared command by command and dialog by dialog:

| | |
|---|---|
| Evidence | the benchmark suite (`benchmarks/suite.py`) has not run completely yet; live recording was not tried with real devices, nor one application on macOS |
| Graphics cards | the features `vulkan`, `metal` and `cuda` exist but were never tried, and the packages are for the processor only |
| Releases | nothing is released, and the APT repository has only the Python app |
| Keyring | on KDE the Python app may keep its key in KWallet, which is not read here: give it in `TRANSCRIBE_VOICEPRINT_KEY` |
| Other speech recognition | `--engine` and `tx plugins`: there is only whisper.cpp |

Some options have other names than there, see `tx help`. Turning encryption on encrypts new
voiceprints, not those stored before, as in the Python app.

## Packages

    packaging/linux/deb.sh        # Debian package, for this and newer releases of the system
    packaging/windows/zip.sh      # on Windows, in Git's bash
    packaging/macos/app.sh        # on a Mac, for its kind of processor

The results are in `target/package`. `.github/workflows/rust.yml` runs them for every push to
the branch `rust`, installs or unpacks the results on clean systems, opens the window and
transcribes a spoken sentence there (`packaging/check.sh`). It also stores encrypted
voiceprints with the key in each system's keyring (`packaging/check-keyring.sh`). The packages can be downloaded
from the workflow's page; nothing is released. The Debian package has the same name as the
Python app's and takes its place when installed; its version, such as 0.2.0+72, counts commits.

They need a processor with AVX2 (from about 2013 on), otherwise the program says so. They are
as fast as a build for this one processor (18.0 to 18.2 s for the dialogue, both).

## Next steps

1. The whole benchmark suite, graphics cards, and recording with real devices, to decide about switching.
2. With the benchmark: encode less also for files. That would make the transcription after a
   recording much faster, which has many short pieces if people change the language.

## Trying the window without a screen

    xvfb-run -a cargo run --release --features gui --example dialogs -- out-dir
    xvfb-run -a cargo run --release --features gui --example shots -- talk.mp3 out-dir
    xvfb-run -a cargo run --release --features gui --example record -- talk.wav 36 out-dir

They save screenshots and check what happens; none touches your sessions, settings or known
people. `dialogs` uses a made-up session and needs no models, `shots` transcribes, `record`
records (a file, as if it were the microphone).

## Traps

- whisper.cpp's own tokenizer must not be called, so no `set_initial_prompt`: its
  `std::regex` gets mixed up with the copies in sherpa-onnx's library, and the program
  aborts with "free(): invalid pointer". `asr.rs` has its own.
- whisper.cpp is built for the processor of the building computer. The packaging scripts turn
  that off (`GGML_NATIVE=OFF`), in a target folder of their own: its build script does not
  notice a change.
- whisper-rs's bundled bindings do not compile on Windows. `packaging/windows/zip.sh` takes the
  setting out of `.cargo/config.toml` for the build, and for that needs libclang.
- Features of a crate that only another one asks for can be missing on another system: the
  code then compiles on Linux alone (`alloc` of `cbc`). The workflow builds for all three.
- cargo-deb only warns when it does not find out the dependencies; `deb.sh` fails then.
- On Windows the Python app's folders are in `%LOCALAPPDATA%\transcribe\transcribe`, not where
  the crate `dirs` would put them (`app_folder` in `config.rs`).
- After a live call, whisper.cpp's language detection also encodes only that little. Hence
  `Whisper::end_live` before anything else, and `live_language` instead of
  `detect_language` meanwhile.
- In the live transcript, somebody who answers in another language within 0.4 s can be
  translated or left out: Whisper has one language per utterance. The transcription at the
  end finds the languages by speaker.
- whisper.cpp leaves out short sentences now and then when it gets half a minute at once.
  `hear_again` in `asr.rs` decodes speech that got no words once more. Shorter windows are no
  remedy: they made more errors.
- sherpa-onnx cannot be stopped while it looks for speakers: cancelling waits for it.
- `config.toml` belongs to both apps, and the Python app refuses settings it does not know:
  save only what it has. `Config::save` changes what differs and leaves the rest alone.
