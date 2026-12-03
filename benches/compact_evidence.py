#!/usr/bin/env python3
"""Measure native full vs compact URL receipts; not a synthetic receipt-size model."""
import argparse
import json
import pathlib
import statistics
import subprocess
import tempfile
import time
import zlib


def call(binary, *args):
    start = time.perf_counter()
    result = subprocess.run([binary, *map(str, args)], capture_output=True, check=True)
    return result.stdout, (time.perf_counter() - start) * 1000


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", default="target/release/annpack")
    parser.add_argument("--sizes", nargs="+", type=int, default=[100, 1000, 10000])
    parser.add_argument("--samples", type=int, default=5)
    args = parser.parse_args()
    binary = str(pathlib.Path(args.binary).resolve())
    rows = []
    for size in args.sizes:
        if size < 1 or args.samples < 1:
            raise ValueError("positive sizes and samples required")
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            docs = root / "docs"
            docs.mkdir()
            for i in range(size):
                (docs / f"component-{i:06}.md").write_text(
                    f"# Component {i}\n\n## Recovery\n\n"
                    f"TOKEN{i:06} authenticates a configuration recovery request.\n",
                    encoding="utf8",
                )
            pack = root / "knowledge.annpack"
            _, build_ms = call(
                binary, "build", docs, "--output", pack,
                "--name", "compact-benchmark", "--version", "1",
                "--base-url", "https://example.test/docs",
                "--experimental-compact-documents", "--json",
            )
            audit, audit_ms = call(binary, "audit-compact-documents", pack)
            assert json.loads(audit)["verified"] is True
            samples = []
            for j in range(min(args.samples, size)):
                index = j * size // min(args.samples, size)
                data, _ = call(binary, "search", pack, f"TOKEN{index:06}", "--json")
                passage = json.loads(data)["results"][0]["passage_id"]
                full, compact = root / "full.json", root / "compact.json"
                _, full_ms = call(binary, "receipt", pack, passage, "--output", full)
                _, compact_ms = call(binary, "receipt", pack, passage, "--output", compact,
                                     "--experimental-compact-documents")
                f, c = full.read_bytes(), compact.read_bytes()
                r1, fv = call(binary, "verify-evidence", full, "--json")
                r2, cv = call(binary, "verify-compact-evidence", compact)
                assert json.loads(r1)["verified"] and json.loads(r2)["verified"]
                assert json.loads(f)["canonical_url"] == json.loads(c)["canonical_url"]
                samples.append({
                    "full_bytes": len(f), "compact_bytes": len(c),
                    "full_deflate_bytes": len(zlib.compress(f)),
                    "compact_deflate_bytes": len(zlib.compress(c)),
                    "full_issue_ms": full_ms, "compact_issue_ms": compact_ms,
                    "full_verify_ms": fv, "compact_verify_ms": cv,
                })
            rows.append({
                "documents": size, "build_ms": build_ms, "full_audit_ms": audit_ms,
                "samples": len(samples),
                **{key: statistics.median([s[key] for s in samples]) for key in samples[0]},
            })
    print(json.dumps({
        "scope": "Native CLI, process-inclusive timings; each receipt invocation starts a new process, so does not measure in-process proof-cache reuse. Corpus synthetic. No ranking or competitor claim.",
        "rows": rows,
    }, indent=2))


if __name__ == "__main__":
    main()
