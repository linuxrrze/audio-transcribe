# Transcribe in Rust

A port of the Python app in this repository, started on the branch `rust`: one program
without Python, built like [pkcs11-manager](https://github.com/linuxrrze/pkcs-manager)
(a Rust crate with a Slint window). The Python app stays the reference until this one can do
the same. Both use the same `config.toml`, model folder and session folders, so they can be
used side by side and compared, also with the benchmark suite's data.

## Build

    cargo build --release                  # command line only
    cargo build --release --features gui   # with the window (`tx gui`)

Needs a C++ compiler and CMake (for whisper.cpp); on Linux the window also needs
`pkg-config` and `libfontconfig1-dev`. The first build downloads sherpa-onnx's library from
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
| PyAV (FFmpeg) | `symphonia`, libopus and `rubato`, `audio.rs` |
| model download from Hugging Face and GitHub | the same files with `ureq`, `models.rs` |
| voiceprints: `sqlite3`, NumPy | the same database (`rusqlite`) and `exemplars.npz`, `voiceprints.rs`, `identity.rs`, `npz.rs` |
| PySide6 | Slint, `gui.rs` and `ui/` |
| gettext | Slint's bundled translations, `lang/` |

## Status

| | |
|---|---|
| Transcribing files: speakers, languages, second speaker pass, vocabulary | works |
| Sessions (same format), text and JSON export | works |
| Window: list and read sessions, transcribe a file; English and German | works |
| Model download: command line and window | works |
| Opus (WebM, Ogg voice messages), mono and stereo | works |
| Opus with more than two channels, AMR, WMA | to do: there is no decoder for them here |
| First-run setup: choosing a model for the computer, languages | to do, with the settings |
| Known speakers: naming, recognising, suggestions, joining split speakers; `tx speakers` | works |
| Encrypted voiceprints (`speakers.encrypt_voiceprints`) | to do: with it on, nothing is stored, and encrypted ones are not read |
| Managing known people in the window; learning a voice from the microphone | to do |
| Editing and playing in the window, joining and correcting speakers, settings, other exports | to do |
| Live transcription: microphone, system and application audio | to do, the largest part |
| Packages (deb, Windows, macOS) | to do |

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

## Next steps

1. The window: editing, playing, known people, settings and first-run setup, exports.
2. Live transcription. whisper.cpp was slower than faster-whisper here on the CPU (8.2 s
   against 4.0 s until text appears, `../docs/BENCHMARKS.md`); `ct2rs`, which runs the
   faster-whisper models, is the alternative to try first.
3. Packages, then the benchmark suite on both versions to decide about switching.

## Traps

- whisper.cpp's own tokenizer must not be called, so no `set_initial_prompt`: its
  `std::regex` gets mixed up with the copies in sherpa-onnx's library, and the program
  aborts with "free(): invalid pointer". `asr.rs` has its own.
- whisper.cpp is built for the processor of the building computer (`GGML_NATIVE`). Packages
  must turn that off and choose a common set of instructions, or they crash elsewhere.
- sherpa-onnx cannot be stopped while it looks for speakers: cancelling waits for it.
