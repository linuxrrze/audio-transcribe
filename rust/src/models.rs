//! The model files and their download, in the same folders and under the same names as in the
//! Python app: `ggml:small` for Whisper, and the speaker models by their names.

use std::fs::{File, TryLockError};
use std::io::{Read, Seek, Write};
use std::path::{Component, Path, PathBuf};
use std::time::Duration;

use anyhow::{anyhow, bail, ensure, Context, Result};
use sha2::{Digest, Sha256};

use crate::config::{app_folder, Config};

const WHISPER: &str = "https://huggingface.co/ggerganov/whisper.cpp/resolve/main";
const SHERPA: &str = "https://github.com/k2-fsa/sherpa-onnx/releases/download";
const VAD: &str = "silero-vad";
const VAD_FILE: &str = "ggml-silero-v6.2.0.bin";

/// Gets the bytes done and the size (0: unknown); an error cancels.
pub type Progress<'a> = &'a mut dyn FnMut(u64, u64) -> Result<()>;

/// Everything but the Whisper models.
pub struct Asset {
    pub name: &'static str,
    pub description: &'static str,
    path: &'static str,
    sha256: &'static str,
    mb: u32,
}

pub const ASSETS: [Asset; 4] = [
    Asset {
        name: VAD,
        description: "Silero VAD 6.2 (MIT): finds speech",
        path: "https://huggingface.co/ggml-org/whisper-vad/resolve/main/ggml-silero-v6.2.0.bin",
        sha256: "2aa269b785eeb53a82983a20501ddf7c1d9c48e33ab63a41391ac6c9f7fb6987",
        mb: 1,
    },
    Asset {
        name: "pyannote-segmentation-3.0",
        description: "pyannote segmentation 3.0 (MIT): finds speaker changes",
        path: "speaker-segmentation-models/sherpa-onnx-pyannote-segmentation-3-0.tar.bz2",
        sha256: "24615ee884c897d9d2ba09bb4d30da6bb1b15e685065962db5b02e76e4996488",
        mb: 7,
    },
    Asset {
        name: "nemo-titanet-small",
        description: "NVIDIA NeMo TitaNet-small (CC-BY-4.0): tells voices apart; default",
        path: "speaker-recongition-models/nemo_en_titanet_small.onnx", // spelled like this there
        sha256: "ad4a1802485d8b34c722d2a9d04249662f2ece5d28a7a039063ca22f515a789e",
        mb: 40,
    },
    Asset {
        name: "wespeaker-resnet34-lm",
        description: "WeSpeaker ResNet34-LM: tells voices apart",
        path: "speaker-recongition-models/wespeaker_en_voxceleb_resnet34_LM.onnx",
        sha256: "e9848563da86f263117134dfd7ad63c92355b37de492b55e325400c9d9c39012",
        mb: 27,
    },
];

/// Download sizes of the usual Whisper models in MB.
pub const WHISPER_MB: [(&str, u32); 9] = [
    ("tiny", 78),
    ("base", 148),
    ("small", 488),
    ("medium", 1534),
    ("large-v2", 3095),
    ("large-v3", 3095),
    ("large-v3-q5_0", 1081),
    ("large-v3-turbo", 1625),
    ("large-v3-turbo-q5_0", 574),
];

impl Asset {
    fn url(&self) -> String {
        if self.path.starts_with("https:") { self.path.into() } else { format!("{SHERPA}/{}", self.path) }
    }
}

pub fn dir() -> Result<PathBuf> {
    if let Some(dir) = std::env::var_os("TRANSCRIBE_MODELS_DIR").filter(|d| !d.is_empty()) {
        return Ok(PathBuf::from(dir));
    }
    let folder = app_folder(dirs::cache_dir())?;
    Ok(if cfg!(windows) { folder.join("Cache") } else { folder }.join("models"))
}

/// The file of a Whisper model ("small"), or the ggml file itself.
pub fn whisper(name: &str) -> Result<PathBuf> {
    if name.ends_with(".bin") {
        let path = PathBuf::from(name);
        ensure!(path.is_file(), tr!("The model {name} does not exist", "Das Modell {name} gibt es nicht"));
        return Ok(path);
    }
    find(&dir()?, &format!("ggml:{name}"))
}

pub fn vad() -> Result<PathBuf> {
    find(&dir()?, VAD)
}

/// A speaker model in ONNX format.
pub fn onnx(name: &str) -> Result<PathBuf> {
    find(&dir()?, name)
}

fn find(root: &Path, name: &str) -> Result<PathBuf> {
    present(root, name).ok_or_else(|| anyhow!(tr!("The model {name} is missing. Get it with: tx models download {name}", "Das Modell {name} fehlt. Herunterladen mit: tx models download {name}")))
}

/// Where a model that is a single file belongs.
fn single_file(root: &Path, name: &str) -> Option<PathBuf> {
    let file = match name.strip_prefix("ggml:") {
        Some(model) => format!("ggml-{model}.bin"),
        None if name == VAD => VAD_FILE.into(),
        None => return None,
    };
    Some(root.join("whisper.cpp").join(file))
}

fn present(root: &Path, name: &str) -> Option<PathBuf> {
    match single_file(root, name) {
        Some(path) => path.is_file().then_some(path),
        None => onnx_in(&root.join(name)),
    }
}

/// The only ONNX file in a folder, or `model.onnx` of an unpacked archive.
fn onnx_in(dir: &Path) -> Option<PathBuf> {
    let mut folders = vec![dir.to_path_buf()];
    while let Some(folder) = folders.pop() {
        let mut files: Vec<PathBuf> = Vec::new();
        for entry in std::fs::read_dir(&folder).into_iter().flatten().flatten() {
            let path = entry.path();
            if path.is_dir() {
                folders.push(path);
            } else if path.extension().is_some_and(|e| e == "onnx") {
                files.push(path);
            }
        }
        files.sort();
        if let Some(model) = files.iter().find(|f| f.file_name().is_some_and(|n| n == "model.onnx")).or(files.first()) {
            return Some(model.clone());
        }
    }
    None
}

/// What the configuration uses, by name.
pub fn needed(config: &Config, diarize: bool) -> Vec<String> {
    let mut names = Vec::new();
    if !config.asr.model.ends_with(".bin") {
        names.push(format!("ggml:{}", config.asr.model));
    }
    let better = &config.live.refine_model;
    if config.live.refine && !better.is_empty() && *better != config.asr.model && !better.ends_with(".bin") {
        names.push(format!("ggml:{better}"));
    }
    names.push(VAD.into());
    if diarize {
        names.extend([config.speakers.segmentation_model.clone(), config.speakers.embedding_model.clone()]);
    }
    names
}

/// The needed models that are not there yet.
pub fn missing(config: &Config, diarize: bool) -> Result<Vec<String>> {
    let root = dir()?;
    Ok(needed(config, diarize).into_iter().filter(|name| present(&root, name).is_none()).collect())
}

pub fn is_present(name: &str) -> Result<bool> {
    Ok(present(&dir()?, name).is_some())
}

/// The download size in MB, if it is known.
pub fn size_mb(name: &str) -> Option<u32> {
    match name.strip_prefix("ggml:") {
        Some(model) => WHISPER_MB.iter().find(|m| m.0 == model).map(|m| m.1),
        None => ASSETS.iter().find(|a| a.name == name).map(|a| a.mb),
    }
}

/// The size of several downloads, such as "536 MB"; nothing if one is unknown.
pub fn total_size(names: &[String]) -> Option<String> {
    let mb: u32 = names.iter().map(|n| size_mb(n)).sum::<Option<u32>>()?;
    Some(if mb >= 1000 { format!("{:.1} GB", f64::from(mb) / 1000.0) } else { format!("{mb} MB") })
}

/// Where a model comes from, and its checksum if it is known.
fn source(name: &str) -> Result<(String, Option<&'static str>)> {
    if let Some(model) = name.strip_prefix("ggml:") {
        let plain = !model.is_empty() && model.chars().all(|c| c.is_ascii_alphanumeric() || "._-".contains(c));
        ensure!(plain, tr!("Unknown model {name}", "Unbekanntes Modell {name}"));
        return Ok((format!("{WHISPER}/ggml-{model}.bin"), None));
    }
    match ASSETS.iter().find(|a| a.name == name) {
        Some(asset) => Ok((asset.url(), Some(asset.sha256))),
        None => bail!(tr!("Unknown model {name}. Whisper models are called ggml:small or similar; see: tx models list", "Unbekanntes Modell {name}. Whisper-Modelle heißen ggml:small oder ähnlich, siehe: tx models list")),
    }
}

/// Fails for names that cannot be downloaded.
pub fn check_name(name: &str) -> Result<()> {
    source(name).map(drop)
}

/// Downloads a model unless it is there.
pub fn download(name: &str, progress: Progress) -> Result<()> {
    let (url, sha256) = source(name)?;
    install(&dir()?, name, &url, sha256, progress).with_context(|| tr!("Cannot download the model {name}", "Das Modell {name} kann nicht heruntergeladen werden"))
}

/// A model appears in its place only once it is complete and checked.
fn install(root: &Path, name: &str, url: &str, sha256: Option<&str>, progress: Progress) -> Result<()> {
    if present(root, name).is_some() {
        return Ok(());
    }
    std::fs::create_dir_all(root).with_context(|| format!("{}", root.display()))?;
    let part = root.join(format!(".{}.rust.part", name.replace(':', "-")));
    let mut file = File::options().create(true).read(true).write(true).truncate(false).open(&part)?;
    match file.try_lock() {
        Ok(()) => {}
        Err(TryLockError::WouldBlock) => bail!(tr!("It is already being downloaded", "Es wird schon heruntergeladen")),
        Err(TryLockError::Error(_)) => {} // a file system without locks
    }
    let result = fetch(url, &mut file, progress).and_then(|found| {
        if let Some(expected) = sha256 {
            ensure!(found == expected, tr!("The file is damaged or not the expected one (checksum {found})", "Die Datei ist beschädigt oder nicht die erwartete (Prüfsumme {found})"));
        }
        put(root, name, url, file, &part)
    });
    let _ = std::fs::remove_file(&part); // gone already after a success with a single file
    result?;
    ensure!(present(root, name).is_some(), tr!("The download does not contain the model", "Der Download enthält das Modell nicht"));
    Ok(())
}

/// `file` is `part`, opened and locked: on Windows nothing else can read it then, and a folder
/// with an open file in it cannot be renamed.
fn put(root: &Path, name: &str, url: &str, mut file: File, part: &Path) -> Result<()> {
    if let Some(path) = single_file(root, name) {
        std::fs::create_dir_all(path.parent().expect("it is in a folder"))?;
        return Ok(std::fs::rename(part, path)?);
    }
    let staging = tempfile::Builder::new().prefix(".staging-").tempdir_in(root)?;
    let content = staging.path().join("model");
    std::fs::create_dir(&content)?;
    if url.ends_with(".tar.bz2") {
        file.rewind()?;
        unpack(file, &content)?;
    } else {
        std::fs::rename(part, content.join(url.rsplit('/').next().unwrap_or("model.onnx")))?;
        drop(file);
    }
    let target = root.join(name);
    if target.exists() {
        std::fs::remove_dir_all(&target)?; // without a model in it, see `present`
    }
    Ok(std::fs::rename(content, target)?)
}

/// Only plain files and folders: `tar` itself skips paths that lead out of `target`.
fn unpack(archive: File, target: &Path) -> Result<()> {
    let mut archive = tar::Archive::new(bzip2::read::BzDecoder::new(std::io::BufReader::new(archive)));
    for entry in archive.entries()? {
        let mut entry = entry?;
        let kind = entry.header().entry_type();
        let inside = entry.path()?.components().all(|c| matches!(c, Component::Normal(_) | Component::CurDir));
        if inside && (kind.is_file() || kind.is_dir()) {
            entry.unpack_in(target)?;
        }
    }
    Ok(())
}

/// Writes what is at the address to `file` and returns its SHA-256.
fn fetch(url: &str, file: &mut File, progress: Progress) -> Result<String> {
    let agent = ureq::Agent::new_with_config(
        ureq::Agent::config_builder()
            .user_agent("transcribe")
            .timeout_connect(Some(Duration::from_secs(30)))
            // not for the whole download, which may take long
            .timeout_per_read(Some(Duration::from_secs(60)))
            .build(),
    );
    progress(0, 0)?;
    let body = match agent.get(url).call() {
        Ok(response) => response.into_body(),
        Err(ureq::Error::StatusCode(404)) => bail!(tr!("There is no such model", "Dieses Modell gibt es nicht")),
        Err(e) => return Err(e.into()),
    };
    let size = body.content_length().unwrap_or(0);
    let (mut reader, mut hash, mut done) = (body.into_reader(), Sha256::new(), 0);
    let mut buffer = vec![0; 1 << 18];
    file.set_len(0)?;
    loop {
        let n = reader.read(&mut buffer)?;
        if n == 0 {
            break;
        }
        file.write_all(&buffer[..n])?;
        hash.update(&buffer[..n]);
        done += n as u64;
        progress(done, size)?;
    }
    ensure!(size == 0 || done == size, tr!("The connection ended early", "Die Verbindung ist vorzeitig abgebrochen"));
    file.sync_all()?;
    Ok(hash.finalize().iter().map(|byte| format!("{byte:02x}")).collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;

    /// A web server for one request, which may claim a larger size than it sends.
    fn serve(content: Vec<u8>, size: usize, status: &'static str) -> String {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut request = Vec::new();
            while !request.ends_with(b"\r\n\r\n") {
                let mut byte = [0];
                stream.read_exact(&mut byte).unwrap();
                request.push(byte[0]);
            }
            write!(stream, "HTTP/1.1 {status}\r\nContent-Length: {size}\r\nConnection: close\r\n\r\n").unwrap();
            let _ = stream.write_all(&content);
        });
        format!("http://{address}")
    }

    fn sha(content: &[u8]) -> String {
        Sha256::digest(content).iter().map(|b| format!("{b:02x}")).collect()
    }

    fn files(root: &Path) -> Vec<String> {
        std::fs::read_dir(root).unwrap().map(|e| e.unwrap().file_name().into_string().unwrap()).collect()
    }

    #[test]
    fn a_whisper_model_is_downloaded_with_progress() {
        let root = tempfile::tempdir().unwrap();
        let content = vec![7; 600_000];
        let url = serve(content.clone(), content.len(), "200 OK");
        let mut last = (0, 0);
        install(root.path(), "ggml:x", &url, None, &mut |done, size| {
            last = (done, size);
            Ok(())
        })
        .unwrap();
        assert_eq!(last, (600_000, 600_000));
        assert_eq!(std::fs::read(root.path().join("whisper.cpp/ggml-x.bin")).unwrap(), content);
        assert_eq!(files(root.path()), ["whisper.cpp"]);
        // it is there now: no second request, which the server would not answer
        install(root.path(), "ggml:x", &url, None, &mut |_, _| Ok(())).unwrap();
    }

    #[test]
    fn an_archive_is_checked_and_unpacked() {
        let mut builder = tar::Builder::new(bzip2::write::BzEncoder::new(Vec::new(), bzip2::Compression::fast()));
        for name in ["some/model.int8.onnx", "some/model.onnx"] {
            let mut header = tar::Header::new_gnu();
            header.set_size(4);
            header.set_mode(0o644);
            builder.append_data(&mut header, name, &b"onnx"[..]).unwrap();
        }
        let content = builder.into_inner().unwrap().finish().unwrap();
        let root = tempfile::tempdir().unwrap();
        let url = |content: &Vec<u8>| serve(content.clone(), content.len(), "200 OK") + "/a.tar.bz2";
        let error = install(root.path(), "seg", &url(&content), Some(&sha(b"other")), &mut |_, _| Ok(())).unwrap_err();
        assert!(error.to_string().contains("checksum"), "{error}");
        assert!(files(root.path()).is_empty());
        install(root.path(), "seg", &url(&content), Some(&sha(&content)), &mut |_, _| Ok(())).unwrap();
        assert_eq!(present(root.path(), "seg").unwrap(), root.path().join("seg/some/model.onnx"));
        assert_eq!(files(root.path()), ["seg"]);
    }

    #[test]
    fn nothing_is_left_of_a_download_that_fails() {
        let root = tempfile::tempdir().unwrap();
        let fails = |url: String, progress: Progress| install(root.path(), "ggml:x", &url, None, progress).unwrap_err().to_string();
        fails(serve(vec![1; 1000], 2000, "200 OK"), &mut |_, _| Ok(())); // cut off
        assert!(fails(serve(vec![], 0, "404 Not Found"), &mut |_, _| Ok(())).contains("no such model"));
        let cancel = &mut |done, _| if done > 0 { bail!("cancelled") } else { Ok(()) };
        assert_eq!(fails(serve(vec![1; 1000], 1000, "200 OK"), cancel), "cancelled");
        assert!(files(root.path()).is_empty());
    }

    #[test]
    fn a_model_is_downloaded_only_once_at_a_time() {
        let root = tempfile::tempdir().unwrap();
        let other = File::create(root.path().join(".ggml-x.rust.part")).unwrap();
        other.try_lock().unwrap();
        let error = install(root.path(), "ggml:x", "http://127.0.0.1:1", None, &mut |_, _| Ok(())).unwrap_err();
        assert!(error.to_string().contains("already"), "{error}");
        assert_eq!(files(root.path()).len(), 1); // the other one's
    }

    #[test]
    fn names_and_sizes() {
        let config = Config::default();
        let names = needed(&config, true);
        assert_eq!(names, ["ggml:small", VAD, "pyannote-segmentation-3.0", "nemo-titanet-small"]);
        assert_eq!(total_size(&names).unwrap(), "536 MB");
        assert_eq!(total_size(&["ggml:large-v3".into()]).unwrap(), "3.1 GB");
        assert_eq!(total_size(&["ggml:other".into()]), None);
        assert_eq!(needed(&config, false).len(), 2);
        assert!(names.iter().all(|n| check_name(n).is_ok()));
        assert!(["ggml:", "ggml:../x", "whisper:small", "nothing"].iter().all(|n| check_name(n).is_err()));
    }
}
