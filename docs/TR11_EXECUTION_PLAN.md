# TR11 Execution Plan

Status date: 2026-11-14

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
- TR11: in progress; Approval and Release remain unset.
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

Load uses a bounded exact-size buffer and the existing transactional TEZM
decoder. The manifest file is metadata, not corpus storage. The file and record
limits are explicit constants, and all conversions among `uint64_t`, `size_t`,
file offsets, and allocation sizes are checked before allocation or mutation.

### Materialization and sharding

The production path streams one authenticated source at a time in canonical
manifest order. It never requires all source files in memory simultaneously.
Accepted token bytes are written to deterministic per-split shards capped by an
explicit byte limit. A shard identity is SHA-256 over a versioned canonical
header plus its exact bytes; shard ordinal and split are part of the header.
The build commits its descriptor and shards only after every source, policy
result, and reconciliation total validates. Temporary outputs are cleaned on
failure and an existing published build is preserved.

The in-memory `top_dataset` adapter remains available for bounded inputs and is
constructed transactionally from verified shards. Large consumers use the
shard reader rather than concatenating the entire corpus.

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
  - empty/init/is-valid/free lifecycle for build plans, shard metadata,
    reconciliation, streamed materialization, load, and publication.
- `top_dataset_load_manifest_build(...)`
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
| Materialization | source open/read/close, hash mismatch, shard create/write/flush/sync/close/replace/cleanup, allocation | no partial published build; prior build remains valid |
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
| TEZK/tokenizer identity foundation | COMPLETE | PASS | PASS | baseline green |
| SHA-256 and streamed file identity | COMPLETE | PASS | PASS | baseline green |
| TEZR/TEZM in-memory canonical codecs | COMPLETE | PASS | PASS | baseline green |
| Transactional manifest file persistence | COMPLETE | PASS | Debug and Release 11/11 PASS | run 43634570979: 10/10 PASS |
| Versioned filtering/contamination policy | COMPLETE | PASS | Debug and Release 12/12 PASS | run 43634570979: 10/10 PASS |
| Deterministic streamed/sharded materialization | IN PROGRESS - bounded in-memory adapter complete; production shards open | PASS | Debug and Release 12/12 PASS | NOT RUN |
| Exact reconciliation | IN PROGRESS - policy/source/split/reason totals complete; shard totals open | PASS | Debug and Release 12/12 PASS | run 43634570979: 10/10 PASS for completed scope |
| Training/checkpoint/CLI integration | NOT STARTED | NOT RUN | NOT RUN | NOT RUN |
| Tokenizer comparison decision | NOT STARTED | NOT RUN | NOT RUN | NOT RUN |
| TR11 aggregate gate | NOT STARTED | NOT RUN | NOT RUN | NOT RUN |

## Exit checklist

- [x] Manifest persistence is canonical, bounded, transactional, and fault-tested.
- [ ] A build is reproducible from the same manifest and source bytes.
- [ ] Source hashes, byte sizes, identities, authorization fields, and splits are
      reverified during materialization.
- [x] Exact and defined near-duplicate contamination cannot cross into held-out
      evaluation undetected under the documented policy.
- [x] Encoding/language/quality/unsafe-content/personal-data decisions have
      stable reason codes and documented limitations.
- [ ] Stream/shard ordering and identity are deterministic for a fixed seed.
- [ ] All input, accepted, rejected, split, token, reason, and shard totals
      reconcile exactly.
- [ ] Legacy raw-file behavior remains compatible.
- [ ] Manifest build/train/resume/test/infer CLI success and failure paths pass.
- [ ] Checkpoint split and dataset identities are versioned and migration-safe.
- [ ] Byte-versus-subword measurements and the KEEP-BYTE or migration decision
      are recorded with limitations.
- [ ] Fresh warning-clean Debug and Release builds and complete CTest pass.
- [ ] ASan, LSan, and UBSan evidence passes where locally available.
- [ ] Final hosted matrix passes every supported job at the final commit.
- [ ] The real aggregate output contains `TR11 FINAL RESULT: PASS`.
- [ ] ROADMAP, ARCHITECTURE, README, headers, and this ledger agree.
- [ ] TR11 Implementation and Verification are COMPLETE; Approval and Release
      remain UNSET.

