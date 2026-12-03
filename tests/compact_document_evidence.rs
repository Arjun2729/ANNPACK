//! End-to-end experimental compact receipt compatibility and mutation checks.
use std::process::Command;

use serde_json::Value;

fn run(args: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_annpack"))
        .args(args)
        .output()
        .expect("run annpack")
}

fn ok(args: &[&str]) -> Value {
    let out = run(args);
    assert!(
        out.status.success(),
        "command {args:?}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    serde_json::from_slice(&out.stdout).expect("JSON output")
}

#[test]
fn compact_url_roundtrip_and_legacy_compatibility() {
    let tmp = tempfile::tempdir().unwrap();
    let source = tmp.path().join("docs");
    std::fs::create_dir(&source).unwrap();
    for i in 0..5 {
        std::fs::write(
            source.join(format!("doc-{i}.md")),
            format!("# Component {i}\n\n## Recovery\n\nTOKEN{i} recovery instructions and configuration.\n"),
        )
        .unwrap();
    }
    let ordinary = tmp.path().join("ordinary.annpack");
    let compact = tmp.path().join("compact.annpack");
    let ordinary = ordinary.to_str().unwrap();
    let compact = compact.to_str().unwrap();
    let source = source.to_str().unwrap();
    let a = ok(&[
        "build",
        source,
        "--output",
        ordinary,
        "--name",
        "compact-test",
        "--version",
        "1",
        "--base-url",
        "https://example.test/docs",
        "--json",
    ]);
    let b = ok(&[
        "build",
        source,
        "--output",
        compact,
        "--name",
        "compact-test",
        "--version",
        "1",
        "--base-url",
        "https://example.test/docs",
        "--json",
        "--experimental-compact-documents",
    ]);
    assert_ne!(a["root_hash"], b["root_hash"]);
    assert!(
        ok(&["audit-compact-documents", compact])["verified"]
            .as_bool()
            .unwrap()
    );
    assert!(!run(&["audit-compact-documents", ordinary]).status.success());
    let old = ok(&["search", ordinary, "TOKEN2", "--json"]);
    let new = ok(&["search", compact, "TOKEN2", "--json"]);
    let id = new["results"][0]["passage_id"].as_str().unwrap();
    assert_eq!(
        old["results"][0]["passage_id"],
        new["results"][0]["passage_id"]
    );
    let full_path = tmp.path().join("full.json");
    let compact_path = tmp.path().join("compact.json");
    let full = full_path.to_str().unwrap();
    let receipt = compact_path.to_str().unwrap();
    assert!(
        run(&["receipt", compact, id, "--output", full])
            .status
            .success()
    );
    assert!(
        ok(&["verify-evidence", full, "--json"])["verified"]
            .as_bool()
            .unwrap()
    );
    assert!(
        run(&[
            "receipt",
            compact,
            id,
            "--output",
            receipt,
            "--experimental-compact-documents",
        ])
        .status
        .success()
    );
    assert!(
        ok(&["verify-compact-evidence", receipt])["verified"]
            .as_bool()
            .unwrap()
    );
    assert!(
        !run(&["verify-evidence", receipt, "--json"])
            .status
            .success()
    );
    assert!(!run(&["verify-compact-evidence", full]).status.success());
    assert!(
        !run(&[
            "receipt",
            ordinary,
            id,
            "--output",
            receipt,
            "--experimental-compact-documents",
        ])
        .status
        .success()
    );
    let original: Value = serde_json::from_slice(&std::fs::read(receipt).unwrap()).unwrap();
    assert!(original["base"]["documents_bytes_b64"].is_null());
    assert!(original["base"]["canonical_url"].is_null());
    assert!(!original["canonical_url"].as_str().unwrap().is_empty());
    for (field, replacement) in [
        ("document_id", Value::String("not-the-document".into())),
        ("document_url", Value::String("https://wrong.test".into())),
        ("canonical_url", Value::String("https://wrong.test".into())),
        ("document_index", Value::from(99)),
        ("document_proof", Value::Array(Vec::new())),
    ] {
        let mut bad = original.clone();
        bad[field] = replacement;
        std::fs::write(receipt, serde_json::to_vec(&bad).unwrap()).unwrap();
        assert!(
            !run(&["verify-compact-evidence", receipt]).status.success(),
            "{field}"
        );
    }
}
