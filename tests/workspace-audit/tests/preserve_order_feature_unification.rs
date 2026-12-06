use std::path::{Path, PathBuf};
use std::process::Command;

fn workspace_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("workspace root")
        .to_path_buf()
}

#[test]
fn cross_crate_serde_json_preserve_order_feature_unification_keeps_jcs_hashes_identical() {
    let root = workspace_root();
    let manifest_path = root.join("tests/preserve-order-regression/Cargo.toml");
    let target_dir = root.join("target/preserve-order-regression");

    let cargo = env!("CARGO");
    let output = Command::new(cargo)
        .arg("test")
        .arg("--manifest-path")
        .arg(&manifest_path)
        .arg("--target-dir")
        .arg(&target_dir)
        .arg("--locked")
        .output()
        .expect("failed to invoke cargo for preserve_order regression crate");

    assert!(
        output.status.success(),
        "preserve_order feature-unification regression crate failed:\n--- stdout ---\n{}\n--- stderr ---\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
}
