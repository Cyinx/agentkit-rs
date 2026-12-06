use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fs;
use std::path::{Path, PathBuf};

fn workspace_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("workspace root")
        .to_path_buf()
}

fn core_crate_dir() -> PathBuf {
    workspace_root().join("crates/agentkit-runtime-core")
}

fn collect_rs_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let entries = fs::read_dir(dir).expect("read src dir");
    for entry in entries {
        let path = entry.expect("dir entry").path();
        if path.is_dir() {
            collect_rs_files(&path, out);
        } else if path.extension().and_then(|e| e.to_str()) == Some("rs") {
            out.push(path);
        }
    }
}

/// Strips `//` line comments and `/* ... */` block comments so audit checks do not
/// trigger on documentation explaining what is forbidden.
fn strip_comments(source: &str) -> String {
    let bytes = source.as_bytes();
    let mut out = String::with_capacity(source.len());
    let mut i = 0;
    let mut in_string = false;

    while i < bytes.len() {
        if in_string {
            let b = bytes[i];
            out.push(b as char);
            if b == b'\\' && i + 1 < bytes.len() {
                i += 1;
                out.push(bytes[i] as char);
            } else if b == b'"' {
                in_string = false;
            }
            i += 1;
            continue;
        }

        if bytes[i] == b'"' {
            in_string = true;
            out.push('"');
            i += 1;
        } else if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'/' {
            i += 2;
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
        } else if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
            i += 2;
            let mut depth = 1usize;
            while i + 1 < bytes.len() && depth > 0 {
                if bytes[i] == b'/' && bytes[i + 1] == b'*' {
                    depth += 1;
                    i += 2;
                } else if bytes[i] == b'*' && bytes[i + 1] == b'/' {
                    depth -= 1;
                    i += 2;
                } else {
                    i += 1;
                }
            }
        } else {
            out.push(bytes[i] as char);
            i += 1;
        }
    }

    out
}

fn parse_lockfile_packages(lock_contents: &str) -> BTreeMap<String, Vec<String>> {
    let mut graph: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut current_name: Option<String> = None;
    let mut in_deps = false;

    for raw_line in lock_contents.lines() {
        let line = raw_line.trim();
        if line == "[[package]]" {
            current_name = None;
            in_deps = false;
            continue;
        }
        if let Some(rest) = line.strip_prefix("name = \"")
            && let Some(name) = rest.strip_suffix('"')
        {
            current_name = Some(name.to_string());
            graph.entry(name.to_string()).or_default();
            in_deps = false;
            continue;
        }
        if line == "dependencies = [" {
            in_deps = true;
            continue;
        }
        if in_deps {
            if line == "]" {
                in_deps = false;
                continue;
            }
            if let Some(start) = line.find('"')
                && let Some(end) = line[start + 1..].find('"')
            {
                let dep_spec = &line[start + 1..start + 1 + end];
                let dep_name = dep_spec.split_whitespace().next().unwrap_or(dep_spec);
                if let Some(pkg) = current_name.as_ref() {
                    graph
                        .entry(pkg.clone())
                        .or_default()
                        .push(dep_name.to_string());
                }
            }
        }
    }

    graph
}

#[test]
fn agentkit_runtime_core_enforces_forbid_unsafe_code_and_zero_forbidden_source_imports() {
    let src_dir = core_crate_dir().join("src");
    let lib_rs = fs::read_to_string(src_dir.join("lib.rs")).expect("read src/lib.rs");
    let lib_stripped = strip_comments(&lib_rs);
    assert!(
        lib_stripped.contains("#![forbid(unsafe_code)]"),
        "agentkit-runtime-core/src/lib.rs must actively declare `#![forbid(unsafe_code)]` outside comments"
    );

    let mut files = Vec::new();
    collect_rs_files(&src_dir, &mut files);
    assert!(
        !files.is_empty(),
        "expected source files in agentkit-runtime-core/src"
    );

    let forbidden_tokens = [
        "tokio",
        "rusqlite",
        "sqlx",
        "reqwest",
        "hyper",
        "std::fs",
        "std::net",
        "std::process",
        "std::env",
        "std::thread",
        "SystemTime",
        "Instant",
        "Mutex",
        "RwLock",
        "OnceLock",
        "LazyLock",
        "RefCell",
        "Cell",
        "rand::",
        "getrandom",
        "keyring",
        "struct OwnerEpoch",
        "owner_epoch:",
        "CancelAck",
        "InDoubtWorker",
    ];

    let forbidden_callback_patterns = [
        "pub trait RuntimeHooks",
        "pub trait ToolResolver",
        "pub trait PromptResolver",
        "pub trait ContextTransform",
        "pub trait RuntimeToolGate",
        "pub trait Hook",
        "pub trait Callback",
        "dyn Fn(",
        "dyn FnMut(",
        "dyn FnOnce(",
        "impl Fn(",
        "impl FnMut(",
        "impl FnOnce(",
    ];

    for file in files {
        let raw = fs::read_to_string(&file).expect("read source file");
        let stripped = strip_comments(&raw);

        for token in forbidden_tokens {
            assert!(
                !stripped.contains(token),
                "forbidden Sans-I/O token `{token}` found in {}",
                file.display()
            );
        }

        for pattern in forbidden_callback_patterns {
            assert!(
                !stripped.contains(pattern),
                "forbidden callback/hook pattern `{pattern}` found in {} (violates ADR-0002)",
                file.display()
            );
        }

        // Check `unsafe` keyword outside `#![forbid(unsafe_code)]`
        let without_forbid = stripped.replace("#![forbid(unsafe_code)]", "");
        assert!(
            !without_forbid.contains("unsafe "),
            "unsafe block/fn found in {}",
            file.display()
        );
        assert!(
            !without_forbid.contains("unsafe{"),
            "unsafe block found in {}",
            file.display()
        );
    }
}

#[test]
fn agentkit_runtime_core_cargo_toml_and_transitive_deps_are_pure() {
    let manifest =
        fs::read_to_string(core_crate_dir().join("Cargo.toml")).expect("read Cargo.toml");

    // Extract only the `[dependencies]` section (ignore dev-dependencies if any are added later)
    let mut in_deps = false;
    let mut deps_section = String::new();
    for line in manifest.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with('[') {
            in_deps = trimmed == "[dependencies]" || trimmed == "[build-dependencies]";
            continue;
        }
        if in_deps {
            deps_section.push_str(trimmed);
            deps_section.push('\n');
        }
    }

    let forbidden_crates = [
        "tokio",
        "rusqlite",
        "libsqlite3-sys",
        "sqlx",
        "rand",
        "getrandom",
        "reqwest",
        "hyper",
        "mio",
        "socket2",
        "keyring",
        "uuid",
        "chrono",
        "time",
        "fs-err",
        "tempfile",
    ];

    for forbidden in forbidden_crates {
        assert!(
            !deps_section.contains(forbidden),
            "forbidden crate `{forbidden}` declared in agentkit-runtime-core/Cargo.toml"
        );
    }

    // Verify workspace metadata: Apache-2.0, Rust 1.85+, Edition 2024, LICENSE file present.
    let root_manifest =
        fs::read_to_string(workspace_root().join("Cargo.toml")).expect("read root Cargo.toml");
    assert!(root_manifest.contains("edition = \"2024\""));
    assert!(root_manifest.contains("rust-version = \"1.85\""));
    assert!(root_manifest.contains("license = \"Apache-2.0\""));
    assert!(
        workspace_root().join("LICENSE").exists(),
        "workspace root must contain Apache-2.0 LICENSE file"
    );

    // Walk Cargo.lock transitive dependency closure of `agentkit-runtime-core`
    let lock_path = workspace_root().join("Cargo.lock");
    assert!(
        lock_path.exists(),
        "Cargo.lock must exist to verify transitive dependency purity"
    );
    let lock_contents = fs::read_to_string(&lock_path).expect("read Cargo.lock");
    let graph = parse_lockfile_packages(&lock_contents);
    assert!(
        graph.contains_key("agentkit-runtime-core"),
        "expected `agentkit-runtime-core` package in Cargo.lock"
    );
    let mut visited = BTreeSet::new();
    let mut queue = VecDeque::new();
    queue.push_back("agentkit-runtime-core".to_string());

    while let Some(pkg) = queue.pop_front() {
        if !visited.insert(pkg.clone()) {
            continue;
        }
        if let Some(deps) = graph.get(&pkg) {
            for dep in deps {
                queue.push_back(dep.clone());
            }
        }
    }

    for forbidden in forbidden_crates {
        assert!(
            !visited.contains(forbidden),
            "forbidden transitive crate `{forbidden}` reached from agentkit-runtime-core in Cargo.lock (closure: {visited:?})"
        );
    }
}
