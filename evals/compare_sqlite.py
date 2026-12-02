#!/usr/bin/env python3
"""Compare lexical retrieval on identical verified passages; not a RAG quality claim."""
import argparse
import hashlib
import json
import math
import platform
import re
import sqlite3
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from evaluate import load_qrels


def call(args):
    start = time.perf_counter()
    result = subprocess.run(args, check=True, capture_output=True, text=True)
    return json.loads(result.stdout), (time.perf_counter() - start) * 1000


def sqlite_search(path, query, k):
    # FTS5 syntax is not a user-facing search language here. Quote every
    # word and join with OR; no raw query operators are executed.
    tokens = re.findall(r"[^\W_]+", query, flags=re.UNICODE)
    if not tokens:
        return []
    expression = " OR ".join('"' + token + '"' for token in tokens)
    with sqlite3.connect(path) as db:
        return [
            row[0] for row in db.execute(
                "select id from passages where passages match ? "
                "order by bm25(passages), id limit ?", (expression, k)
            )
        ]


def stats(samples):
    return {
        "median_ms": statistics.median(samples),
        "p95_ms": sorted(samples)[math.ceil(len(samples) * .95) - 1],
    }


def main():
    # Same process-inclusive measurement model as the native CLI. Each
    # SQLite query starts a fresh Python process rather than a warmed DB.
    if len(sys.argv) == 5 and sys.argv[1] == "sqlite-query":
        print(json.dumps(sqlite_search(sys.argv[2], sys.argv[3], int(sys.argv[4]))))
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", default="target/release/annpack")
    parser.add_argument("--pack", required=True)
    parser.add_argument("--queries", required=True)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--output")
    args = parser.parse_args()
    if not 1 <= args.k <= 1000:
        parser.error("k must be 1..1000")
    binary, pack = str(Path(args.binary).resolve()), str(Path(args.pack).resolve())
    records = load_qrels(Path(args.queries))
    verified, verify_ms = call([binary, "verify", pack, "--json"])
    if verified.get("integrity_verified") is not True:
        raise RuntimeError("artifact integrity not verified")
    root = verified["root_hash"]
    passages, _ = call([binary, "export-passages", pack])
    ids = {p["id"] for p in passages}
    if len(ids) != len(passages):
        raise ValueError("duplicate passage IDs")
    for record in records:
        targets = set(record.get("relevant_passage_ids", []))
        if not targets or not targets <= ids:
            raise ValueError("all queries need resolved passage-level judgments")
        if record.get("relevant_source_paths"):
            raise ValueError("source-level judgments are not supported by this comparison")

    with tempfile.TemporaryDirectory() as temp:
        database = Path(temp) / "passages.sqlite"
        start = time.perf_counter()
        with sqlite3.connect(database) as db:
            db.execute("create virtual table passages using fts5(id UNINDEXED, text)")
            db.executemany("insert into passages values (?,?)",
                           [(p["id"], p["text"]) for p in passages])
        build_ms = (time.perf_counter() - start) * 1000
        timings = {"annpack": [], "sqlite_fts5": []}
        outcomes = {"annpack": [], "sqlite_fts5": []}
        first_hit = None
        for index, record in enumerate(records):
            commands = {
                "annpack": [binary, "search", pack, record["query"], "--mode", "lexical",
                            "--limit", str(args.k), "--json"],
                "sqlite_fts5": [sys.executable, __file__, "sqlite-query", str(database),
                                record["query"], str(args.k)],
            }
            # Alternate ordering to avoid always giving one arm the warm cache.
            for mode in (list(commands) if index % 2 == 0 else list(reversed(commands))):
                response, ms = call(commands[mode])
                if mode == "annpack":
                    if response["pack"]["root_hash"] != root:
                        raise RuntimeError("pack changed during benchmark")
                    ranked = [h["passage_id"] for h in response["results"]]
                    if ranked and first_hit is None:
                        first_hit = ranked[0]
                else:
                    ranked = response
                if len(set(ranked)) != len(ranked) or not set(ranked) <= ids:
                    raise RuntimeError("invalid ranked result")
                targets = set(record["relevant_passage_ids"])
                recall = len(set(ranked) & targets) / len(targets)
                rank = next((i for i, hit in enumerate(ranked, 1) if hit in targets), None)
                outcomes[mode].append((recall, 1 / rank if rank else 0.0))
                timings[mode].append(ms)
        report = {
            "schema": "annpack-lexical-substitution-v1",
            "platform": platform.platform(),
            "sqlite_version": sqlite3.sqlite_version,
            "pack_root": root,
            "pack_sha256": hashlib.sha256(Path(pack).read_bytes()).hexdigest(),
            "qrels_sha256": hashlib.sha256(Path(args.queries).read_bytes()).hexdigest(),
            "queries": len(records),
            "passages": len(passages),
            "k": args.k,
            "pack_bytes": Path(pack).stat().st_size,
            "sqlite_bytes": database.stat().st_size,
            "sqlite_index_only_build_ms": build_ms,
            "annpack_full_verify_ms": verify_ms,
            "results": {
                mode: {**stats(timings[mode]),
                       "macro_recall": statistics.mean(v[0] for v in values),
                       "mrr": statistics.mean(v[1] for v in values)}
                for mode, values in outcomes.items()
            },
            "scope": "Same passage texts, lexical ranking only, process-inclusive timings. "
                     "SQLite has no equivalent cryptographic verification; sizes and build "
                     "costs are not feature-equivalent. Judgments must be human-validated "
                     "before any external quality claim.",
        }
        if first_hit:
            receipt = Path(temp) / "receipt.json"
            subprocess.run([binary, "receipt", pack, first_hit, "--output", str(receipt)],
                           check=True, capture_output=True)
            _, ms = call([binary, "verify-evidence", str(receipt), "--json"])
            report["receipt_sample"] = {"bytes": receipt.stat().st_size,
                                        "verify_ms": ms,
                                        "passage_id": first_hit}
    encoded = json.dumps(report, indent=2) + "\n"
    if args.output:
        Path(args.output).write_text(encoded, encoding="utf-8")
    print(encoded, end="")


if __name__ == "__main__":
    main()
