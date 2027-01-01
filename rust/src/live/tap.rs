//! Single applications on macOS, by the helper program `transcribe-audiotap`
//! (`../helpers/macos-audiotap`), which takes what a process plays from Core Audio (macOS 14.2).

use std::path::{Path, PathBuf};
use std::process::Command;

use serde::Deserialize;

use super::capture::{Device, Kind, APP};
use crate::SAMPLE_RATE;

const HELPER: &str = "transcribe-audiotap";

pub fn missing() -> String {
    tr!(
        "A single application can only be recorded with the helper program transcribe-audiotap, on macOS 14.2 or newer",
        "Eine einzelne Anwendung kann nur mit dem Hilfsprogramm transcribe-audiotap aufgenommen werden, ab macOS 14.2"
    )
}

/// Beside this program, or where the Python app looks for it, too.
fn helper() -> Option<PathBuf> {
    let beside = std::env::current_exe().and_then(|p| p.canonicalize()).ok().and_then(|p| Some(p.parent()?.join(HELPER)));
    let named = std::env::var_os("TRANSCRIBE_AUDIOTAP").map(PathBuf::from);
    let path = std::env::var_os("PATH").unwrap_or_default();
    beside.into_iter().chain(named).chain(std::env::split_paths(&path).map(|dir| dir.join(HELPER))).find(|p| p.is_file())
}

pub fn available() -> bool {
    helper().is_some()
}

/// A process with sound.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Process {
    pid: u32,
    name: String,
    playing: bool,
}

fn processes() -> Vec<Process> {
    let Some(helper) = helper() else { return Vec::new() };
    let output = |command: &mut Command| command.output().map(|o| String::from_utf8_lossy(&o.stdout).into_owned()).unwrap_or_default();
    let list = output(Command::new(helper).arg("--list"));
    let ids = parse(&list, "").iter().map(|p| p.pid.to_string()).collect::<Vec<_>>().join(",");
    if ids.is_empty() { Vec::new() } else { parse(&list, &output(Command::new("ps").args(["-o", "pid=,comm=", "-p", &ids]))) }
}

/// From the helper's list, a JSON object per line, and the names that `ps` has.
fn parse(list: &str, names: &str) -> Vec<Process> {
    #[derive(Deserialize)]
    struct Row {
        pid: u32,
        #[serde(default)]
        bundle: String,
        #[serde(default)]
        output: bool,
    }
    // "  501 /Applications/zoom.us.app/Contents/MacOS/zoom.us"
    let named = |pid: u32| {
        names.lines().filter_map(|l| l.trim().split_once(' ')).find(|(id, _)| id.parse() == Ok(pid)).and_then(|(_, path)| Some(Path::new(path.trim()).file_name()?.to_string_lossy().into_owned()))
    };
    let name = |row: &Row| named(row.pid).unwrap_or_else(|| if row.bundle.is_empty() { row.pid.to_string() } else { row.bundle.clone() });
    list.lines().filter_map(|l| serde_json::from_str::<Row>(l).ok()).map(|row| Process { pid: row.pid, name: name(&row), playing: row.output }).collect()
}

/// Each application once; those that play come first.
pub fn devices() -> Vec<Device> {
    apps(&processes())
}

fn apps(processes: &[Process]) -> Vec<Device> {
    let mut found: Vec<Device> = Vec::new();
    for p in processes {
        match found.iter_mut().find(|d| d.name == p.name) {
            Some(app) => app.active |= p.playing,
            None => found.push(Device { kind: Kind::App, id: format!("{APP}{}", p.name), name: p.name.clone(), active: p.playing }),
        }
    }
    found.sort_by_key(|d| (!d.active, d.name.to_lowercase()));
    found
}

/// What records an application now: a command for each of its processes.
pub fn commands(app: &str) -> Vec<(String, Command)> {
    let Some(helper) = helper() else { return Vec::new() };
    let command = |pid: u32| {
        let mut command = Command::new(&helper);
        command.args(["--rate", &SAMPLE_RATE.to_string(), "--pid", &pid.to_string()]);
        (pid.to_string(), command)
    };
    let pids = app.trim().parse().map_or_else(|_| those(app, &processes()), |pid| vec![pid]);
    pids.into_iter().map(command).collect()
}

fn those(app: &str, all: &[Process]) -> Vec<u32> {
    let low = app.trim().to_lowercase();
    let fits = |exactly: bool| -> Vec<u32> {
        all.iter().filter(|p| if exactly { p.name.to_lowercase() == low } else { p.name.to_lowercase().contains(&low) }).map(|p| p.pid).collect()
    };
    let exact = fits(true);
    if exact.is_empty() { fits(false) } else { exact }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn processes_have_the_names_of_their_programs() {
        let list = "{\"pid\": 501, \"bundle\": \"us.zoom.xos\", \"output\": true}\n{\"pid\": 77, \"bundle\": \"com.apple.Music\", \"output\": false}\n{\"pid\": 78, \"bundle\": \"\"}\nnoise\n";
        let found = parse(list, "  501 /Applications/zoom.us.app/Contents/MacOS/zoom.us\n");
        assert_eq!(found.iter().map(|p| p.name.as_str()).collect::<Vec<_>>(), ["zoom.us", "com.apple.Music", "78"]);
        assert_eq!((those("ZOOM", &found), those("zoom.us", &found), those("nothing", &found)), (vec![501], vec![501], vec![]));
        let shown = apps(&found);
        assert_eq!((shown.len(), shown[0].id.as_str(), shown[0].active), (3, "app:zoom.us", true));
    }
}
