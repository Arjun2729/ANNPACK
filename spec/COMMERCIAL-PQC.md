# Production post-quantum evidence assurance

Status: proposed product release policy; implementation and release gates
below are mandatory for a release advertised as supporting the PQC profile.
This is not a claim that the current release implements that profile.

## Product decision

ANNPack will support a production post-quantum evidence profile, not merely
an experimental detached signature. The existing classical profile remains
available for legacy interoperability. A customer choosing the PQC profile
must be able to require it without a silent fallback. ADR-0011 is the
architectural basis. The normative wire specification and implementation
must be reviewed together; this policy does not assign wire identifiers.

The first supported scope is authenticated knowledge releases and agent-run
evidence: publisher identity and authorization, committed knowledge and
retrieval receipts, workload identity and signed run evidence, and the
consumer verification policy that decides whether those objects may be used.
A standalone signature over an export is not sufficient to satisfy this
scope.

## Algorithm and migration requirements

- Use FIPS 204 ML-DSA (proposed initial parameter set ML-DSA-65) through a
  maintained, reviewed implementation; do not ship research arithmetic as
  a production cryptographic implementation.
- Provide an explicit hybrid authentication profile with independently
  authorized classical and PQ keys. Both signatures must cover the same
  canonical, domain-separated statement and its algorithm/profile,
  object type, identities, role, scope and key identifiers. Both must
  verify under the required profile; OR acceptance is not hybrid security.
  Key authorization and rotation must not depend solely on a classical
  signature when claiming PQ authenticity.
- Preserve legacy artifacts byte-for-byte and their explicit historical
  semantics. Never infer a PQ claim from successful legacy verification.
  Reject unknown algorithms, missing required signatures, untrusted or
  mis-scoped keys, and algorithm-confusion or downgrade attempts.
- Inventory each security-relevant hash and commitment independently of
  signature migration. Specify security targets and justify digest widths
  and algorithms for each claim. Do not silently reinterpret legacy roots.
  If new roots are required, version them and bind the original evidence
  to the new commitment before relevant primitives become untrustworthy.
- Separate issuance, historical occurrence, current authorization,
  verification time and externally witnessed time. A newly added PQ
  signature is not retroactive proof of the validity of old signatures.
  Define trusted renewal, retirement, revocation, key rollover and
  observation-bounded anti-rollback behavior.
- Identify classical-only dependencies (TLS, identity providers, Sigstore,
  transparency logs and witnesses, key custody, etc.) and report the
  limitations of each assurance profile. No end-to-end PQ claim while
  required trust paths remain quantum-vulnerable.

## Release gate

A production PQC profile is released only when all the following are true:

1. Normative, versioned wire and key-authorization contracts and exact
   signed-byte test vectors are published. Independent role and consumer
   policy checks cover publisher, release, workload and relevant trust roots.
2. Native CLI issuance and verification, evidence export, and the supported
   customer integration path enforce the profile. Unsupported environments
   fail closed when PQC is required; they do not report a weaker result as
   success. Existing legacy vectors and root identities remain unchanged.
3. FIPS 204 known-answer and cross-implementation verification tests pass.
   Negative tests cover missing signatures, wrong algorithms and keys,
   hybrid stripping, cross-object/scope substitution, malformed lengths,
   revoked keys, stale or equivocated release state, rollback and
   concurrent policy transitions. Fuzzing and dependency audit pass.
4. A real documentation release and an agent-run attestation can be
   issued, independently verified offline under the required PQC policy,
   superseded/revoked, and verified historically without being accepted
   for current use. The test must exercise actual production code.
5. Publish matched size, signing, verification, memory and throughput
   measurements for classical and hybrid profiles on supported systems,
   including key provisioning, cold and warm verification, and long-lived
   evidence storage. Avoid performance or compliance claims not measured.
6. Complete independent security review and package/release smoke tests.
   Document key custody, migration, failure and recovery procedures,
   third-party trust assumptions, supported platforms and limitations.

## Customer positioning

Lead with independently verifiable knowledge and agent evidence, with
production PQC support as a committed release objective. Once the above
gate passes, advertise the exact supported hybrid profile and its scope,
not blanket quantum safety or FIPS module validation. Existing classical
developer outreach may continue with accurate claims while the PQC-enabled
release is being prepared. Do not let unrelated research or experimental
optimizations become release prerequisites.

References:
- https://csrc.nist.gov/pubs/fips/204/final
- https://csrc.nist.gov/pubs/ir/8547/final
- https://www.ncsc.gov.uk/guidance/pqc-migration-timelines
- [ADR-0011](decisions/0011-cryptographic-suite-identification.md)
