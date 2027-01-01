fn main() {
    #[cfg(feature = "gui")]
    {
        let config = slint_build::CompilerConfiguration::new()
            .with_style("fluent".into())
            .with_bundled_translations("lang")
            .with_default_translation_context(slint_build::DefaultTranslationContext::None);
        println!("cargo:rerun-if-changed=lang");
        slint_build::compile_with_config("ui/app.slint", config).expect("Slint UI failed to compile");
    }
    #[cfg(windows)]
    describe_program();
}

/// Gives the program its icon and what Windows shows about it.
#[cfg(windows)]
fn describe_program() {
    println!("cargo:rerun-if-changed=assets/transcribe.ico");
    winresource::WindowsResource::new()
        .set_icon("assets/transcribe.ico")
        .set("ProductName", "Transcribe")
        // The name in the task manager
        .set("FileDescription", "Transcribe")
        .set("LegalCopyright", "2026 Marcel Ritter, AGPL-3.0-or-later")
        .compile()
        .expect("the program's icon is built in");
}
