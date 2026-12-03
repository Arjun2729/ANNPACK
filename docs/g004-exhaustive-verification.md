# G004 exact-ranking baseline

This experimental baseline lets a consumer check an untrusted retrieval
response against its own locally audited ANNPACK release. The consumer pins the
release root out of band, opens that exact artifact, and calls
`SearchEngine::verify_search_response` with the original query and scoring
options. Verification recomputes the result from all lexical postings and all
IVF lists, then compares the ordered passage IDs, score components, ranks, and
passage evidence hashes.

`search_exhaustive` is the matching reference query path. It disables IVF
pruning by probing every list and prevents candidate-depth truncation before
hybrid fusion. This gives us an exact baseline against which bounded indexes
and proof-carrying responses can be measured.

## What exact means here

Vector scores are exact dot products over the float32 values committed in the
current ANN-1 artifact, accumulated as f64 by the reference runtime. Lexical
scores use the existing ANNPACK BM25 profile and deterministic ordinal tie
break. Hybrid results use the existing absolute-score fusion rule. This does
not assert that committed embeddings preserve the relevance order of the
original floating-point model outputs, or that a publisher indexed every
source passage honestly.

This is a full-index verification baseline. The consumer needs the pinned pack
and pays the full scan cost. It is not the compact G004 witness protocol and
does not claim low-bandwidth outsourced verification. A future quantized
profile must define its quantizer and score as part of the committed retrieval
semantics; silently quantizing ANN-1 float32 values would change the profile.

## Related verifiable-retrieval work

These are technical comparators, not evidence that this prototype is novel.

* [VERIF (ePrint 2026/1802)](https://eprint.iacr.org/2026/1802) proves a
  service-consistent IVF-Flat execution: top-centroid selection, authenticated
  routing, exact scoring of routed vectors, final top-k selection, and context
  binding. Its dedicated PIOP avoids a general circuit implementation; the
  paper reports large prover and memory improvements against a matched Plonky2
  implementation. Its proof model is stronger than local recomputation, but it
  introduces a ZK prover and verifier cost.
* [VeriRAG (ePrint 2026/637)](https://eprint.iacr.org/2026/637) combines ZK
  retrieval with ANNS to avoid exhaustive search and optimizes vector lookup and
  chunk merging. It is a useful privacy-preserving retrieval comparator; this
  baseline instead spends local scan work and does not hide the index from the
  consumer.
* [V3DB (arXiv:2603.03065)](https://arxiv.org/abs/2603.03065) uses fixed-shape,
  versioned IVF-PQ snapshots and audit-on-demand ZK proofs. Its index shaping,
  snapshot pinning, and proof-cost-aware configuration are relevant design
  inputs. This baseline pins an ANNPACK artifact root and uses its existing
  IVF-Flat and lexical sections; it does not reproduce V3DB's proof system or
  privacy guarantees.

The useful comparison question is whether an authenticated exact-index path can
meet the same omission and release-pinning checks with lower operator/client
cost for the workloads ANNPACK serves. A full local scan is not a performance
claim against these proof systems. No superiority or novelty claim follows
from the current baseline.

## Reproduction

```sh
annpack search release.annpack "query text" --mode lexical --json > response.json
annpack verify-search release.annpack response.json "query text" \
  --mode lexical --pinned-root "$TRUSTED_ROOT"
```

Use the same query vector, profile, limit, candidate depth, probe count, and
weights that produced the response. `verify-search` checks every section in the
local pack before it checks the response. The response file is untrusted input;
the pinned root must come from the consumer's release policy, not from that
response.

The library API is also available directly:

```rust
let engine = SearchEngine::open_path("release.annpack")?;
let response = engine.search(query, &server_options)?;
engine.verify_search_response(
    &response,
    query,
    &server_options,
    trusted_release_root,
)?;
```

The test `exhaustive_hybrid_verifier_rejects_omission_ties_and_wrong_release_pin`
checks deterministic ties, omitted winners, and release-pin mismatch against a
small vector-bearing pack. Benchmark results must report the pack size, passage
count, vector dimensions, query workload, and whether the OS page cache was
warm; an exhaustive scan's latency is corpus and hardware dependent.

The repository includes a small reproducible latency/transfer harness. For a
real documentation pack already in the checkout:

```sh
cargo bench --bench exhaustive-retrieval -- \
  --pack docs/packs/fastapi-docs-0.115.12.annpack \
  --query "dependency injection request validation" \
  --mode lexical --limit 10 --candidate-depth 50 --iterations 25
```

It reports provider search time, verifier open and first verification time,
warm verification p50/p95, artifact bytes, response JSON bytes, and ranking
agreement. “Cold” means an empty `SearchEngine` runtime cache; the operating
system page cache is uncontrolled. This baseline stores the whole pack locally,
so response bytes alone are not a proof-bandwidth comparison. The FastAPI pack
supports lexical timing only; a semantic benchmark needs a pinned vector-bearing
release and query vectors from the same canonical embedding runtime.

The first recorded run is in
[`benches/history/2026-12-03-g004-exhaustive-fastapi.json`](../benches/history/2026-12-03-g004-exhaustive-fastapi.json).
It measured 5.56 ms for first verification after open, 0.113 ms warm p50, and
0.126 ms warm p95 on the 1,864-passage lexical pack. This is one local machine
and one query; it is not a general latency claim.
