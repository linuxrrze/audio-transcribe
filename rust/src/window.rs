//! The desktop app as a program of its own, for Windows: there `tx gui` has a console window.
#![cfg_attr(windows, windows_subsystem = "windows")]

fn main() {
    let smoke_test = std::env::args().any(|arg| arg == "--smoke-test");
    if let Err(error) = transcribe::check_processor().and_then(|()| transcribe::gui::run(smoke_test)) {
        eprintln!("{error:#}");
        if !smoke_test {
            // Without a console nobody sees the line above
            rfd::MessageDialog::new().set_level(rfd::MessageLevel::Error).set_title("Transcribe").set_description(format!("{error:#}")).show();
        }
        std::process::exit(1);
    }
}
