# G003: experimental compact canonical-URL evidence

Status: experimental candidate; not Core or a registered extension. No default
artifact bytes, default builder options, or legacy v2 receipt schema change.
Independent review and successful native integration tests are mandatory.

## Wire commitment

Opt-in builds add the raw Manifest JSON field
`experimental_document_url_root` (64 lowercase hexadecimal characters).
The existing `document_count` supplies the tree size. The order is exactly the
stored Documents JSON array order, with unique document IDs. Leaves commit only
the exact UTF-8 ID and optional URL, not the whole metadata object:

    BLAKE3("ANNPACK3-EXPERIMENTAL-DOCUMENT-URL" || NUL ||
           LE64(id_bytes.len) || id_bytes ||
           (0x00 if absent, else 0x01 || LE64(url_bytes.len) || url_bytes))

Internal nodes and odd-last promotion follow EVIDENCE-v1. The raw Manifest
bytes are authenticated by the existing directory and artifact root. No
independent signing key or second source of publisher authority is introduced.

The distinct `annpack-experimental-compact-url-v1` envelope contains:
`base` (an ordinary v2 receipt with no URL claim or Documents bytes),
`document_id`, `document_url`, `document_index`, `document_proof`, and
`canonical_url`. The verifier checks the base receipt, the exact document
position and proof shape, document ID equality with the passage record, and
the URL reconstructed from document URL plus authenticated passage anchor.
Missing roots or malformed/mixed schemas fail, not silently fall back to v2.
Publisher identity remains separate; require the trusted key or externally
pinned artifact root for authority, as with existing receipts.

The auxiliary root is an assertion of the artifact publisher. The full
`audit-compact-documents` command checks it against the authenticated original
Documents array; pin the audited artifact root when publisher correctness
is not assumed. A pack-free receipt cannot establish that independent
cross-section consistency against a dishonest publisher.

## Commands (candidate)

```sh
annpack build docs --name demo --version 1 --base-url https://example.test \
  --output knowledge.annpack --experimental-compact-documents
annpack audit-compact-documents knowledge.annpack
annpack receipt knowledge.annpack PASSAGE_ID --experimental-compact-documents -o receipt.json
annpack verify-compact-evidence receipt.json
```

Ordinary v2 receipts are still available for opt-in artifacts. This candidate
does not change MCP, WASM, bundle or binding formats. A derived writer may drop
the extra raw Manifest field; compact issuance then refuses until a new
commitment is explicitly generated. This is an experiment, not a compatibility
promise for unknown fields through arbitrary transformations.

## Complexity

The metadata witness is O(log N) hashes rather than an entire compressed
catalogue. The whole receipt also includes the existing passage proof, raw
manifest, directory, and signature; it is not constant size. Lazy in-process
trees amortize path extraction to O(log N) after O(N) initial tree construction;
first-use still scans passages and metadata and uses about 64 bytes per leaf
for each tree. Separate CLI invocations do not share that cache. The research
prototype's fixed-width disk sidecar and batch multiproofs are not implemented
in the native candidate. Do not claim sublinear first-use or measured native
speed until CI runs.

Run native benchmark after compiling:
```sh
cargo build --release --locked
python3 benches/compact_evidence.py
```

G003 ranking experiments are separate: impact-prefix and authenticated
bitplane score envelopes, with exact candidate checks and full publisher-index
audit. They use a different experimental scorer, not Core's normative
tokenizer/ranking. Authenticated ranked search and bit-sliced indexes have
substantial prior art. No novelty or competitor superiority claim is made.
