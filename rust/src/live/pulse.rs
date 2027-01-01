//! PulseAudio, and PipeWire's server for its clients, by `pactl`.

use std::process::Command;
use std::sync::LazyLock;

use regex::Regex;
use serde_json::Value;

use super::capture::{choose, Device, Kind, APP};

const MONITOR: &str = ".monitor";

fn pactl(arguments: &[&str]) -> Option<String> {
    // Otherwise the text is in the user's language
    let out = Command::new("pactl").args(arguments).env("LC_ALL", "C.UTF-8").output().ok()?;
    out.status.success().then(|| String::from_utf8_lossy(&out.stdout).into_owned())
}

/// Whether there is a server, and parec to record from it.
pub fn available() -> bool {
    Command::new("parec").arg("--version").output().is_ok() && pactl(&["info"]).is_some()
}

/// parec's argument for a microphone or a monitor: by its id, or by a part of its name.
pub fn device(wanted: &str) -> String {
    let known = || {
        let all = sources();
        let ids = all.iter().map(|s| s.0.clone()).collect::<Vec<_>>();
        let names = all.iter().map(|s| s.1.clone()).collect::<Vec<_>>();
        choose(wanted, &ids).or_else(|_| choose(wanted, &names)).ok().map(|i| ids[i].clone())
    };
    // The server knows what @DEFAULT_SOURCE@ is, and says so if there is no such device
    let id = if wanted.starts_with('@') { None } else { known() };
    format!("--device={}", id.as_deref().unwrap_or(wanted))
}

/// The source that has what an output plays.
pub fn monitor(output: &str) -> String {
    if output.ends_with(MONITOR) || !sources().iter().any(|s| s.0 == format!("{output}{MONITOR}")) { output.into() } else { format!("{output}{MONITOR}") }
}

/// Id and name of all that can be recorded.
fn sources() -> Vec<(String, String)> {
    let json = pactl(&["-f", "json", "list", "sources"]).and_then(|text| serde_json::from_str::<Vec<Value>>(&text).ok());
    if let Some(json) = json {
        let field = |v: &Value, key: &str| v.get(key).and_then(Value::as_str).map(String::from);
        return json.iter().filter_map(|v| field(v, "name").map(|id| (id.clone(), field(v, "description").unwrap_or(id)))).collect();
    }
    let short = pactl(&["list", "short", "sources"]).unwrap_or_default();
    short.lines().filter_map(|l| l.split('\t').nth(1)).map(|id| (id.to_string(), id.to_string())).collect()
}

pub fn devices() -> Vec<Device> {
    let usual = |what: &str| pactl(&[what]).unwrap_or_default().trim().to_string();
    let (source, sink) = (usual("get-default-source"), usual("get-default-sink"));
    let mut found: Vec<Device> = sources()
        .into_iter()
        .map(|(id, name)| match id.strip_suffix(MONITOR) {
            Some(output) => Device { kind: Kind::Output, active: output == sink, name: name.trim_start_matches("Monitor of ").into(), id: output.into() },
            None => Device { kind: Kind::Microphone, active: id == source, id, name },
        })
        .collect();
    found.extend(apps(&streams()));
    found.sort_by_key(|d| d.kind as u8);
    found
}

/// Something that is played.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Stream {
    pub index: u32,
    pub app: String,
    binary: String,
    pid: Option<u32>,
    paused: bool,
}

impl Stream {
    fn new(index: u32, property: impl Fn(&str) -> Option<String>, paused: bool) -> Self {
        let property = |key: &str| property(key).filter(|v| !v.is_empty());
        let binary = property("application.process.binary").unwrap_or_default();
        let app = property("application.name").or((!binary.is_empty()).then(|| binary.clone())).or(property("media.name"));
        Self { index, app: app.unwrap_or_else(|| format!("#{index}")), binary, pid: property("application.process.id").and_then(|p| p.parse().ok()), paused }
    }
}

pub fn streams() -> Vec<Stream> {
    // Some versions write JSON that is none
    let json = pactl(&["-f", "json", "list", "sink-inputs"]).and_then(|text| from_json(&text));
    json.unwrap_or_else(|| from_text(&pactl(&["list", "sink-inputs"]).unwrap_or_default()))
}

fn from_json(text: &str) -> Option<Vec<Stream>> {
    let list: Vec<Value> = if text.trim().is_empty() { Vec::new() } else { serde_json::from_str(text).ok()? };
    list.iter()
        .map(|v| {
            let property = |key: &str| {
                let value = v.get("properties")?.get(key)?;
                Some(value.as_str().map_or_else(|| value.to_string(), String::from))
            };
            Some(Stream::new(v.get("index")?.as_u64()? as u32, property, v.get("corked").and_then(Value::as_bool).unwrap_or(false)))
        })
        .collect()
}

fn from_text(text: &str) -> Vec<Stream> {
    static PROPERTY: LazyLock<Regex> = LazyLock::new(|| Regex::new(r#"(?m)^\s+([\w.\-]+) = "(.*)"$"#).expect("valid"));
    let parts = text.split("Sink Input #").skip(1);
    parts
        .filter_map(|part| {
            let index = part.lines().next()?.trim().parse().ok()?;
            let property = |key: &str| PROPERTY.captures_iter(part).find(|c| &c[1] == key).map(|c| c[2].replace("\\\"", "\""));
            let paused = part.lines().any(|l| l.trim().strip_prefix("Corked:").is_some_and(|v| v.trim() == "yes"));
            Some(Stream::new(index, property, paused))
        })
        .collect()
}

/// An application's streams, by its process id or name. The whole name is better than a part:
/// "Chrome" does not mean "Chromium" if both play.
pub fn streams_of(app: &str, all: &[Stream]) -> Vec<Stream> {
    let low = app.trim().to_lowercase();
    let those = |fits: &dyn Fn(&Stream) -> bool| all.iter().filter(|s| fits(s)).cloned().collect::<Vec<_>>();
    if let Ok(pid) = low.parse::<u32>() {
        return those(&|s| s.pid == Some(pid));
    }
    let exact = those(&|s| s.app.to_lowercase() == low || s.binary.to_lowercase() == low);
    if exact.is_empty() { those(&|s| s.app.to_lowercase().contains(&low) || s.binary.to_lowercase().contains(&low)) } else { exact }
}

/// Each application once; those that play come first.
fn apps(streams: &[Stream]) -> Vec<Device> {
    let mut found: Vec<Device> = Vec::new();
    for stream in streams {
        match found.iter_mut().find(|d| d.name == stream.app) {
            Some(app) => app.active |= !stream.paused,
            None => found.push(Device { kind: Kind::App, id: format!("{APP}{}", stream.app), name: stream.app.clone(), active: !stream.paused }),
        }
    }
    found.sort_by_key(|d| (!d.active, d.name.to_lowercase()));
    found
}

#[cfg(test)]
mod tests {
    use super::*;

    const TEXT: &str = "Sink Input #42\n\tDriver: PipeWire\n\tCorked: no\n\tProperties:\n\t\tapplication.name = \"Firefox\"\n\t\tapplication.process.id = \"4711\"\n\t\tapplication.process.binary = \"firefox-bin\"\n\nSink Input #43\n\tCorked: yes\n\tProperties:\n\t\tmedia.name = \"A \\\"song\\\"\"\n";
    const JSON: &str = r#"[{"index":42,"corked":false,"properties":{"application.name":"Firefox","application.process.id":"4711","application.process.binary":"firefox-bin"}},
        {"index":43,"corked":true,"properties":{"media.name":"A \"song\""}}]"#;

    #[test]
    fn both_forms_of_the_list_are_read() {
        let streams = from_text(TEXT);
        assert_eq!(from_json(JSON).unwrap(), streams);
        assert_eq!((streams[0].app.as_str(), streams[0].pid, streams[1].app.as_str(), streams[1].paused), ("Firefox", Some(4711), "A \"song\"", true));
        assert_eq!(from_json("").unwrap(), []);
        assert!(from_json("[{").is_none());
    }

    #[test]
    fn an_application_is_found_by_name_or_process() {
        let stream = |index, app: &str, pid| Stream { index, app: app.into(), binary: app.to_lowercase(), pid: Some(pid), paused: false };
        let all = [stream(1, "Chromium", 10), stream(2, "Chrom", 11), stream(3, "Firefox", 12), stream(4, "Firefox", 12)];
        let found = |app: &str| streams_of(app, &all).iter().map(|s| s.index).collect::<Vec<_>>();
        assert_eq!(found("chrom"), [2]);
        assert_eq!(found("chromi"), [1]);
        assert_eq!(found("12"), [3, 4]);
        assert!(found("13").is_empty());
        assert_eq!(apps(&all).len(), 3);
    }
}
