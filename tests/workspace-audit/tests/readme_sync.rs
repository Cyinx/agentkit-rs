use std::fs;
use std::path::{Path, PathBuf};

fn workspace_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("workspace root")
        .to_path_buf()
}

/// The README is the crate's `readme` on crates.io, so its example must never rot: the single
/// Rust block in `README.md` has to be the compiled `readme_quickstart` example, byte for byte.
#[test]
fn readme_quickstart_block_is_the_compiled_example() {
    let root = workspace_root();
    let readme = fs::read_to_string(root.join("README.md")).expect("read README.md");
    let example =
        fs::read_to_string(root.join("crates/agentkit-runtime-core/examples/readme_quickstart.rs"))
            .expect("read examples/readme_quickstart.rs");

    let mut rust_blocks = readme.split("```rust\n").skip(1);
    let block = rust_blocks
        .next()
        .expect("README.md has no ```rust block")
        .split("```")
        .next()
        .expect("README rust block is closed");
    assert!(
        rust_blocks.next().is_none(),
        "README.md has more than one ```rust block; keep exactly one so the pairing with \
         examples/readme_quickstart.rs stays unambiguous"
    );

    assert_eq!(
        block.trim(),
        example.trim(),
        "README.md quickstart and examples/readme_quickstart.rs have diverged"
    );
}
