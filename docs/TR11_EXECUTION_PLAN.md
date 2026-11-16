# TR11 Execution Plan

Status date: 2026-11-15

This document is the working implementation and verification ledger for
TR11 - Tokenizer and production data pipeline. `ROADMAP.md` remains the status
and sequencing authority, `ARCHITECTURE.md` remains the design-decision
authority, public headers own API contracts, and `README.md` describes only
verified user-facing behavior.

## Live baseline

- Branch: `main`
- Starting commit: `f5250fb53e6c65874cae7977ba39e359e9c4c94c`
- Starting worktree: clean
- Starting hosted evidence: GitHub Actions run `43599922870`, all ten supported
  jobs passed at the starting commit.
- TR0-TR3: complete; TR3 owner-approved for its documented CPU/reference scope.
- TR10: complete and owner-approved; Release remains unset.
- TR11: Implementation complete; independent-review Verification IN PROGRESS
  pending fresh hosted evidence; Approval and Release remain unset.
- SCALE-0 and SC1-SC4: not authorized by this plan.

The starting implementation includes the canonical byte tokenizer and its TEZK
descriptor, tokenizer identity in datasets and training checkpoints, SHA-256
and streaming file hashing, canonical manifest records, three-way dataset split
metadata, the TEZR record codec, and the canonical in-memory TEZM v1 container.

## Dependency graph and bounded sequence

```text
TEZM record/container foundation (complete)
  -> durable transactional manifest save/load
  -> manifest policy audit and deterministic accepted-record plan
  -> bounded-memory source verification and shard materialization
  -> exact reconciliation and dataset/shard publication
  -> versioned dataset identity in checkpoints
  -> CLI build/train/resume/test/infer integration
  -> byte-versus-subword evidence gate
  -> real TR11 aggregate gate
  -> documentation and full local/hosted verification
```

No downstream component may manufacture an identity that the preceding
component did not authenticate. In particular, training may not infer a
manifest, tokenizer, filter, split, or shard identity from filenames or legacy
split boundaries.

## Architecture decisions

### Manifest persistence

Options considered:

1. Directly overwrite the destination. Simple, but exposes truncation and loses
   the previous accepted manifest on write failure.
2. Write a temporary file and use a generic remove/rename pair. Portable in
   appearance, but creates a destination-missing interval and weakens Windows
   replacement semantics.
3. Publish a unique same-directory temporary file only after complete write,
   userspace flush, platform sync, close, and atomic platform replacement.

Option 3 is selected, matching the established checkpoint durability contract.
POSIX additionally syncs the containing directory after replacement. Windows
uses write-through replacement. This is a software ordering guarantee, not
physical power-loss certification.

Independent review made the publication boundary explicit: successful atomic
replacement is the commit point. Pre-commit failure preserves the prior
destination and removes the owned temporary file. After replacement, the API
returns publication success even if a POSIX parent-directory sync or close
reports uncertainty, because returning an ordinary failure would falsely imply
that the old destination remained. Publication success is not physical
power-loss certification.

Load uses a bounded exact-size buffer and the existing transactional TEZM
decoder. The manifest file is metadata, not corpus storage. The file and record
limits are explicit constants, and all conversions among `uint64_t`, `size_t`,
file offsets, and allocation sizes are checked before allocation or mutation.

### Materialization and sharding

The reference large-corpus path treats every accepted source file as one
immutable logical shard instead of copying the corpus into a second set of
files. The transactionally published accepted TEZM is the shard descriptor;
the source SHA-256 and byte count remain the content identity. A nonzero seed
produces a versioned SHA-256 split-local order key. Each shard identity binds
that seed, split, ordinal, and complete canonical TEZR record. Test,
validation, and train never share an order or sampling domain.

The reference sampler chooses uniformly across every valid next-token window
in the requested split, never crosses a source boundary, streams the complete
chosen source, and reauthenticates its recorded size and SHA-256 before
publishing the window or advanced RNG. It uses O(context size) allocation but
is O(source bytes) per sample. This is the correctness path; a future indexed
or cached reader must prove exact equivalence before replacing it.

The in-memory `top_dataset` adapter remains available for bounded inputs and is
constructed transactionally from the accepted manifest. It caps the final
contiguous corpus at 256 MiB. Larger consumers use the logical-shard plan and
sampler rather than concatenating the entire corpus.

### Filtering and contamination

Filtering is versioned and deterministic. Every source produces exactly one
stable machine-readable disposition: accepted or one rejection reason. Exact
duplicates use byte count plus SHA-256. Near-duplicate detection uses a
documented canonical byte-shingle signature and threshold; it is conservative
and is not semantic plagiarism detection. Evaluation contamination is checked
before publication, with train records rejected when their exact or qualifying
near-duplicate identity overlaps validation or test.

Encoding, language, quality, unsafe-content, and personal-data policies operate
only on evidence the C11 reference implementation can test reproducibly. Binary
or uncertain content is rejected with an explicit reason rather than guessed.
The limitations and false-positive/false-negative risks are documented in
`ARCHITECTURE.md`.

### Checkpoint and compatibility policy

Legacy raw-file CLI operation remains supported. It keeps the canonical byte
tokenizer and its existing legacy two-way split semantics. A manifest build has
a canonical manifest identity, filter version, three-way split sizes, and shard
identity. New checkpoint versions persist those fields explicitly. Migration is
allowed only where old fields have one unambiguous value; legacy checkpoint
formats do not silently acquire a manifest identity or test split.

Resume validates the complete dataset identity before replacing live training
state. Inference validates tokenizer identity from the checkpoint and does not
require corpus data. Test evaluation uses only the persisted test partition.

### Tokenizer decision gate

The byte tokenizer remains the canonical supported tokenizer unless controlled
measurements justify an incompatible migration. A separately versioned subword
candidate is evaluated on fixed multilingual and arbitrary-byte fixtures for
compression, token sequence length, throughput, coverage, and reversibility.
The fixture is evidence about the fixture only, not a production-corpus claim.

## Planned public API surface

Names may be refined during implementation, but contracts may not be weakened.

- `ml_dataset_manifest_save_file(path, records, record_count)`
  - accepts only a fully valid accepted manifest;
  - publishes canonical TEZM bytes transactionally;
  - preserves an existing destination on every pre-replacement failure.
- `ml_dataset_manifest_load_file(path, records, capacity, out_count)`
  - validates exact file length and complete TEZM semantics;
  - preserves records and count on every failure.
- `ml_dataset_policy_*`
  - versioned policy configuration, stable disposition/reason enum, policy
    result, bounded audit workspace, and deterministic comparison contract.
- `ml_dataset_build_*`
  - canonical accepted-record construction and exact reconciliation.
- `ml_dataset_build_shard_plan(...)` / `ml_dataset_sample_shards(...)`
  - deterministic logical-shard identity/order and bounded-memory sampling
    with complete selected-source reauthentication.
- `ml_dataset_materialize_top_dataset(...)`
  - bounded adapter from a verified build into the existing in-memory training
    representation; exact-empty failure state or prior-valid preservation is
    specified in the header.
- CLI options distinguish legacy `--data` from manifest/build inputs and reject
  missing, duplicate, or incompatible combinations.

Test-only fault seams are declared in the owning public header, following the
existing checkpoint convention, but are explicitly not supported runtime APIs.

## Failure and ownership contracts

- All owning destinations use explicit empty/valid/free rules; free is
  idempotent.
- Caller outputs and metadata are committed only after the complete operation
  succeeds.
- Aliasing among paths, inputs, outputs, counters, and owned ranges is rejected
  before reads or writes where it could invalidate the contract.
- Every count, sum, product, offset, allocation, and narrowing conversion is
  checked before use.
- Authentication is verified before decoded state is trusted.
- Unsupported versions, noncanonical encodings/order, truncation, trailing
  data, invalid identities, non-finite values where applicable, and incomplete
  reconciliation are fatal.
- A rejected source is accounted for exactly once. An unexplained byte, token,
  record, or shard prevents publication.
- No operation silently falls back from manifest mode to raw-file mode.
- Determinism is scoped to canonical inputs, tokenizer/filter/policy versions,
  seed, build/backend, and precision assumptions.

## Deterministic fault-injection matrix

| Component | Required injected failures | Preservation evidence |
| --- | --- | --- |
| Manifest save | open/create, allocation, partial write, flush, sync, close, replace, cleanup | prior destination remains valid before replacement; no owned staging leak |
| Manifest load | open, allocation, partial read, read error, close | caller records/count remain byte-identical |
| Policy audit | workspace allocation, arithmetic boundary | result/reconciliation outputs unchanged |
| Materialization and sampling | source open/read/close, hash mismatch, plan/sampling allocation | no partial dataset/plan/window publication; prior outputs and RNG remain valid |
| Checkpoint integration | allocation, read/write/flush/sync/close/replace, incompatible identity | model, optimizer, RNG, progress, and prior checkpoint preserved as contracted |

Fault hooks are reset between cases, deterministic by operation index, and
tested for cleanup as well as returned status.

## Expected file changes

- `engine/include/ml_dataset_manifest.h`, `engine/src/ml_dataset_manifest.c`
- focused manifest test source/header
- new policy and dataset-build public headers, sources, and focused tests
- `top_dataset`, training, checkpoint, CLI, runner, and milestone-gate modules
- `CMakeLists.txt` and CI only where new real targets/configurations require it
- `README.md`, `docs/ROADMAP.md`, `docs/ARCHITECTURE.md`, and this plan

Generated corpora, manifests, shards, checkpoints, build products, credentials,
and private data must not be committed.

## Verification ledger

Each entry changes to PASS only after its focused tests and complete regression
suite pass. Hosted evidence must reference the final commit, not the baseline.

| Component | Implementation | Focused tests | Full regression | Hosted |
| --- | --- | --- | --- | --- |
| TEZK/tokenizer identity foundation | COMPLETE | PASS | PASS | final run 43680505640 PASS |
| SHA-256 and streamed file identity | COMPLETE | PASS | PASS | final run 43680505640 PASS |
| TEZR/TEZM in-memory canonical codecs | COMPLETE | PASS | PASS | final run 43680505640 PASS |
| Transactional manifest file persistence | COMPLETE | PASS | Debug and Release PASS | final run 43680505640 PASS |
| Versioned filtering/contamination policy | COMPLETE | PASS | Debug and Release PASS | final run 43680505640 PASS |
| Deterministic streamed/sharded materialization | COMPLETE - bounded adapter plus authenticated logical-source shard plan/sampler | PASS | fresh Debug and Release PASS | final run 43680505640 PASS |
| Exact reconciliation | COMPLETE - policy/source/split/reason/shard totals | PASS | fresh Debug and Release PASS | final run 43680505640 PASS |
| Training/checkpoint/CLI integration | COMPLETE - manifest load, MLP v3, transformer TEZT v5, explicit held-out test mode | PASS including real MLP/transformer runner workflow and negative cases | fresh Debug and Release PASS | final run 43680505640 PASS |
| Tokenizer comparison decision | COMPLETE - KEEP-BYTE | PASS: fixed English, multilingual UTF-8, all-byte roundtrip/count/throughput evidence | fresh Debug and Release PASS | final run 43680505640 PASS |
| TR11 aggregate gate and review closure | COMPLETE | PASS with direct-process negative coverage and required final line | fresh Debug, Release, and UBSan trap-mode 19/19 PASS | fresh repair-commit matrix pending |

Independent-review closure is locally complete: manifest audit, decode,
serialization ordering, and identity now share a checked deterministic O(n log
n) merge index; publication commit-point faults are covered before/after
replacement and at POSIX directory sync/close; aggregate and CLI child
execution use no shell. Fresh strict-warning Debug, Release, and UBSan
trap-mode suites pass 19/19. Hosted verification for the repair commit is
pending, so TR11 Verification remains IN PROGRESS until that matrix is green.

## Exit checklist

- [x] Manifest persistence is canonical, bounded, transactional, and fault-tested.
- [x] A build is reproducible from the same manifest and source bytes.
- [x] Source hashes, byte sizes, identities, authorization fields, and splits are
      reverified during materialization.
- [x] Exact and defined near-duplicate contamination cannot cross into held-out
      evaluation undetected under the documented policy.
- [x] Encoding/language/quality/unsafe-content/personal-data decisions have
      stable reason codes and documented limitations.
- [x] Stream/shard ordering and identity are deterministic for a fixed seed.
- [x] All input, accepted, rejected, split, token, reason, and shard totals
      reconcile exactly.
- [x] Legacy raw-file behavior remains compatible.
- [x] Manifest build/train/resume/test/infer CLI success and failure paths pass.
- [x] Checkpoint split and dataset identities are versioned and migration-safe.
- [x] Byte-versus-subword measurements and the KEEP-BYTE or migration decision
      are recorded with limitations.
- [x] Fresh warning-clean Debug and Release builds and complete CTest pass.
- [x] Locally available UBSan trap-mode evidence passes; ASan/LSan runtimes are
      unavailable in bundled MinGW; hosted ASan/LSan/UBSan passed.
- [x] Final hosted matrix passes every supported job at the verified implementation commit.
- [x] The real aggregate output contains `TR11 FINAL RESULT: PASS`.
- [x] ROADMAP, ARCHITECTURE, README, headers, and this ledger agree.
- [x] TR11 Implementation is COMPLETE; Approval and Release remain UNSET.
- [ ] Independent-review Verification awaits a fresh green hosted matrix for
      the repair commit; local Debug, Release, and UBSan are 19/19 PASS.

