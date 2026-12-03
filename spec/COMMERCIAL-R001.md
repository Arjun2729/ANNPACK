# Commercial R001 pilot evidence

These are test tools, not a new wire contract or a production feature claim.

## Matched lexical substitution
```sh
cargo build --release
evals/corpora/reproduce-okf-hard-negatives.sh
python3 evals/compare_sqlite.py --pack target/okf-eval/core.annpack \
  --queries evals/corpora/okf-hard-negatives.jsonl --output target/sqlite-comparison.json
```
The comparison gives SQLite FTS5 the exact same verified passages, avoids raw
FTS syntax, measures process-inclusive latency, and reports retrieval metrics,
storage, and a sampled offline receipt size. Existing labels are machine-authored.
Do not claim superiority, or treat SQLite's lack of proofs as an invalid test.

Next corpus: human-written support and policy queries with negation, temporal
conditions, numerical limits, exceptions, and realistic distractors. Keep
judgment authors independent of both retrieval implementations.

## Multi-pack lock preflight

`scripts/verify_knowledge_lock.py` is an experimental operator-side check, not
an approved signed lock format. It delegates all trust checks to the existing
CLI and requires explicit retained state for every entry. No weaker fallback.
Supply exact file SHA-256 in addition to artifact root; the two are distinct.
Do not trust an untrusted lock file or claim atomic runtime use. Example:

```json
{
  "schema": "annpack-pilot-lock-v1",
  "packs": [{
    "name": "support",
    "path": "support.annpack",
    "sha256": "<64 lowercase hex>",
    "root": "<64 lowercase hex>",
    "trust_root": "trust.json",
    "channel_state": "channel.json",
    "retained_state": "retained.json",
    "publisher": "example.com",
    "corpus": "support",
    "channel": "production"
  }]
}
```

Use the retained-state file from your existing release verification procedure.
No state is advanced by the preflight; the consumer owns that policy.

## Release gates

- The [production PQC assurance policy](COMMERCIAL-PQC.md) defines the
  mandatory gate for any PQC-enabled release. Do not equate a detached
  post-quantum signature or a migration roadmap with production support.

- Fresh CI, dependency audit, short fuzz and attested install must all pass.
- Manual release smoke on each advertised platform; verify package registry
  installation and release asset availability before announcing the pilot.
- Independent reviewer must derive attacks from the specification, not tests.
- Obtain real customer measurements before implementing compact receipts,
  multiproofs, new retrieval defaults, or a multi-pack wire format.
- Existing protocol and verifier stay compatible; no speculative new standard.
