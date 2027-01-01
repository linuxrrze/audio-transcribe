//! Checking the sound devices, and learning a voice from the microphone.

use std::cell::{Cell, RefCell};
use std::rc::Rc;
use std::sync::atomic::Ordering;
use std::time::Duration;

use anyhow::ensure;
use slint::{Model, VecModel};

use super::live::share;
use super::{on_app, App, DeviceRow, Dialog};
use crate::live::capture::{devices, record_for, Device, Kind, Meter, Source};

/// Seconds to learn a voice from
const LISTEN: f64 = 20.0;

#[derive(Default)]
pub(super) struct Check {
    /// What is measured, with its rows
    meter: RefCell<Option<(Meter, Rc<VecModel<DeviceRow>>)>>,
    found: RefCell<Vec<Device>>,
    timer: slint::Timer,
    /// Opening devices takes a moment; the dialog may be closed by then
    opening: Cell<u32>,
}

fn source(device: &Device) -> Source {
    let id = Some(device.id.clone());
    if device.kind == Kind::Microphone { Source::Microphone(id) } else { Source::output(id) }
}

impl App {
    /// Shows how loud all devices are.
    pub(super) fn check_devices(&self) {
        let w = &self.window;
        self.stop_watching(); // some devices can only be opened once
        w.set_devices(Default::default());
        w.set_searching_devices(true);
        w.set_dialog(Dialog::Devices);
        let opening = self.check.opening.get() + 1;
        self.check.opening.set(opening);
        std::thread::spawn(move || {
            let found = devices();
            let meter = Meter::start(&found.iter().map(source).collect::<Vec<_>>());
            on_app(move |app| {
                if app.check.opening.get() == opening {
                    app.show_devices(found, meter);
                }
            });
        });
    }

    fn show_devices(&self, found: Vec<Device>, meter: Meter) {
        let w = &self.window;
        self.offer_devices(&found);
        let row = |d: &Device| DeviceRow { name: d.name.as_str().into(), kind: d.kind as i32, active: d.active, level: 0.0, most: 0.0, receiving: true, problem: Default::default() };
        let rows = Rc::new(VecModel::from_iter(found.iter().map(row)));
        w.set_devices(rows.clone().into());
        w.set_searching_devices(false);
        *self.check.found.borrow_mut() = found;
        *self.check.meter.borrow_mut() = Some((meter, rows));
        self.check.timer.start(slint::TimerMode::Repeated, Duration::from_millis(100), || {
            if let Some(app) = super::APP.with(|a| a.borrow().upgrade()) {
                app.show_all_levels();
            }
        });
    }

    fn show_all_levels(&self) {
        if let Some((meter, rows)) = &mut *self.check.meter.borrow_mut() {
            for (i, reading) in meter.read().iter().enumerate() {
                let Some(old) = rows.row_data(i) else { continue };
                let receiving = reading.receiving();
                let level = if receiving { share(reading.level) } else { 0.0 };
                let new = DeviceRow { level, most: share(reading.most), receiving, problem: reading.problem.clone().unwrap_or_default().into(), ..old.clone() };
                if new != old {
                    rows.set_row_data(i, new);
                }
            }
        }
    }

    pub(super) fn stop_checking(&self) {
        self.check.opening.set(self.check.opening.get() + 1);
        self.check.timer.stop();
        *self.check.meter.borrow_mut() = None;
        self.window.set_dialog(Dialog::None);
        if self.window.get_live_open() {
            self.watch_levels(false);
        }
    }

    /// Chooses a device for the recording. One of another kind than chosen so far is recorded
    /// as well.
    pub(super) fn use_device(&self, index: usize) {
        if let Some(device) = self.check.found.borrow().get(index) {
            self.choose_device(device);
        }
        self.stop_checking();
    }

    pub(super) fn open_microphone(&self) {
        let w = &self.window;
        w.set_listening(false);
        w.set_listen_seconds(LISTEN as i32);
        w.set_listen_level(0.0);
        w.set_dialog_error("".into());
        w.set_dialog(Dialog::Microphone);
        std::thread::spawn(|| {
            let found = devices();
            on_app(move |app| app.offer_devices(&found));
        });
    }

    /// Records the chosen person and learns the voice.
    pub(super) fn listen(&self) {
        let w = &self.window;
        let Some(person) = w.get_people().row_data(w.get_person().max(0) as usize) else { return };
        self.stop_watching();
        self.cancel.store(false, Ordering::Relaxed);
        w.set_dialog_error("".into());
        w.set_listen_share(0.0);
        w.set_listening(true);
        let (cancel, source) = (self.cancel.clone(), self.chosen_microphone());
        std::thread::spawn(move || {
            let heard = record_for(&source, LISTEN, |done, level| {
                ensure!(!cancel.load(Ordering::Relaxed), "cancelled");
                on_app(move |app| {
                    app.window.set_listen_share(done as f32);
                    app.window.set_listen_level(share(level));
                });
                Ok(())
            });
            let cancelled = cancel.load(Ordering::Relaxed);
            on_app(move |app| {
                app.window.set_listening(false);
                match heard {
                    _ if cancelled => {}
                    Ok(samples) => {
                        app.window.set_dialog(Dialog::People);
                        app.learn(person.name.into(), "mic".into(), move || Ok(samples));
                    }
                    Err(e) => app.window.set_dialog_error(format!("{e:#}").into()),
                }
            });
        });
    }

    pub(super) fn stop_listening(&self) {
        if self.window.get_listening() {
            self.cancel.store(true, Ordering::Relaxed);
        }
    }
}
