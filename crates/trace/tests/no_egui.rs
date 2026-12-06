use std::path::Path;

#[test]
fn the_crate_does_not_depend_on_egui_or_eframe() {
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml");
    let text = std::fs::read_to_string(&manifest).expect("the manifest is readable");
    assert!(!text.contains("egui"), "crates/trace must not depend on egui:\n{text}");
    assert!(!text.contains("eframe"), "crates/trace must not depend on eframe:\n{text}");
}
