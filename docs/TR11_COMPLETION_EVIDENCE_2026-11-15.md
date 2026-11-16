# TR11 Completion Evidence - 2026-11-15

> Historical pre-review baseline. Independent review reopened Verification on
> 2026-11-16; `TR11_REVIEW_CLOSURE_2026-11-16.md` supersedes current status and
> approval evidence with repair commit 8b9ef257 and hosted run 43926368493.

## 1. Milestone and scope

TR11 - Tokenizer and production data pipeline is **READY FOR REVIEW**.
Implementation and Verification are COMPLETE. Approval and Release are UNSET.
This milestone covers the C11 reference engine's tokenizer identity, governed
manifest pipeline, deterministic held-out splits and shards, checkpoint-bound
dataset identity, explicit test execution, and tokenizer decision evidence. It
does not claim a production corpus, physical power-loss certification,
accelerator execution, distributed training, or SCALE-0/SC1-SC4 completion.

## 2. Files changed

- Build/user docs: `CMakeLists.txt`, `README.md`.
- Authoritative docs: `docs/ARCHITECTURE.md`, `docs/ROADMAP.md`,
  `docs/TR11_EXECUTION_PLAN.md`, and
  `docs/TR11_TOKENIZER_DECISION_2026-11-15.md`.
- Public contracts: `engine/include/ml_cli.h`,
  `engine/include/ml_dataset_manifest.h`,
  `engine/include/ml_dataset_pipeline.h`,
  `engine/include/ml_dataset_pipeline_test.h`, `engine/include/ml_train.h`,
  `engine/include/ml_transformer_checkpoint.h`,
  `engine/include/ml_transformer_train.h`, and `engine/include/top_dataset.h`.
- Implementations: `engine/src/ml_cli.c`, `ml_dataset_manifest.c`,
  `ml_dataset_pipeline.c`, `ml_train.c`, `ml_train_checkpoint.c`,
  `ml_transformer_checkpoint.c`, `ml_transformer_train.c`, `top_dataset.c`,
  and `tools/runner/main.c`.
- Focused tests: the corresponding `*_test.c` files plus
  `engine/tests/dataset_pipeline_tests.c`, `cli_manifest_workflow.c`,
  `tokenizer_decision.c`, and `tr11_gate.c`.

## 3. Bugs discovered and root causes

- Manifest persistence needed an ownership-returning load form because callers
  cannot know authenticated record count before decoding. The new API stages
  allocation and decoding and preserves exact-empty outputs on failure.
- Training accepted only legacy raw files. Both trainers now select exactly one
  raw file or manifest and use the same authenticated materialization contract.
- Validation and test could not be selected independently. Partition-specific
  loss paths now keep training validation and explicit held-out test separate.
- The first test-mode setup change over-constrained historical direct API users
  by requiring a CLI mode value. The restriction was kept at the CLI boundary
  and removed from the compatible setup API.
- The tokenizer microbenchmark initially used low-resolution C `clock()` and
  could report zero duration on Windows when rerun inside the aggregate. It now
  uses the engine's high-resolution cross-platform timer.
- Windows `cmd.exe` requires an extra outer quote pair for a quoted executable
  plus quoted path argument. The aggregate command builder handles that case
  explicitly.
- The roadmap still named retired TR9 profiling as a SCALE-0 dependency. The
  retired TR4-TR9 labels are now mapped explicitly to TR3-B through TR3-I, and
  SCALE-0 depends on verified TR11 plus explicit owner scope inputs.

## 4. Architecture decisions

- KEEP-BYTE: canonical TEZK byte v1 remains the only supported tokenizer. The
  separately versioned pair candidate is evaluation-only and cannot enter a
  manifest or checkpoint.
- TEZM is the atomic accepted-dataset descriptor. Accepted source files are
  immutable logical shards; a bounded 256 MiB adapter serves current trainers.
- Manifest identity is value-only and binds TEZM/filter versions plus canonical
  digest. Legacy raw datasets retain an explicit absent identity.
- Test is an explicit mode requiring an accepted manifest and existing matching
  checkpoint; it never accepts legacy raw data and never updates parameters.
- Inference remains corpus-independent and validates tokenizer/model identity
  from the checkpoint.

## 5. Code implemented

- Canonical transactional TEZM save/load, authenticated allocation-returning
  load, policy audit, accepted-manifest build, reconciliation, materialization,
  deterministic shard planning, and bounded authenticated sampling.
- Dataset identity and three-way split persistence in MLP v3 and TEZT v5, with
  exact resume validation and limited legacy migration.
- `--manifest` training for MLP and transformer, explicit `test` mode, and
  partition-specific validation/test evaluation.
- A derived executable aggregate that prints `TR11 FINAL RESULT: PASS` only
  after every baseline and focused component returns success.

## 6. Tests added

- Canonical codecs, corruption/truncation/trailing data, allocation and I/O
  failure preservation, atomic replacement, reconciliation, duplicate and
  contamination policy, source drift, shard ordering/sampling, checkpoint
  identity/migration, and exact resume tests.
- Real MLP and transformer manifest train/save/resume/test/infer workflows plus
  conflicting input, corrupt manifest, and mismatched-resume negatives.
- Fixed English, multilingual UTF-8, and all-byte tokenizer candidate evidence
  with exact roundtrip, token counts, and throughput.
- Real TR11 aggregate execution across the preserved baseline and every focused
  target.

## 7. Exact commands and results

```text
cmake -S . -B cmake-build-tr11-shard-debug -G Ninja -DCMAKE_BUILD_TYPE=Debug
cmake --build cmake-build-tr11-shard-debug -j 2
ctest --test-dir cmake-build-tr11-shard-debug --output-on-failure
Result: 15/15 PASS

cmake -S . -B cmake-build-tr11-shard-release -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build cmake-build-tr11-shard-release -j 2
ctest --test-dir cmake-build-tr11-shard-release --output-on-failure
Result: 15/15 PASS

ctest --test-dir cmake-build-tr11-shard-release \
  -R '^(tokenizer_decision|tr11_gate)$' --repeat until-fail:2
Result: 2/2 entries passed twice
```

The `cli_manifest_workflow` CTest is the relevant CLI train/resume/test/infer
workflow. The `engine_smoke` and `tr11_gate` entries are the preserved and TR11
aggregate smoke suites respectively.

## 8. Local compiler and sanitizer evidence

- MinGW GCC 13.1.0, strict `-Wall -Wextra -Wpedantic -Werror`: Debug and
  Release 15/15 PASS.
- Fresh UBSan trap-mode build using `-fsanitize=undefined
  -fsanitize-undefined-trap-on-error`: 15/15 PASS.
- Bundled MinGW has no ASan/LSan runtime. Hosted Linux Clang ASan+LSan+UBSan
  passed instead; this is not presented as local evidence.

## 9. Hosted CI and commit

- Verified implementation commit:
  `58b43b73ebe5adad3cad5ff412db9cd49c5a4a9b`.
- GitHub Actions run:
  <https://github.com/ER404NF/tepegoz/actions/runs/43680505640>.
- Result: 10/10 jobs PASS across Linux GCC/Clang Debug/Release, macOS Clang
  Debug/Release, Windows MSVC Debug/Release, Windows MinGW Debug/Release, and
  Linux Clang ASan+LSan+UBSan.

## 10. Compatibility and migration effects

- Legacy `train --data` remains supported with its two-way split and absent
  manifest identity.
- New manifest training uses explicit train/validation/test splits. Resume is
  rejected if manifest digest, tokenizer, filter version, split sizes, or data
  hash differs.
- MLP v1/v2 and TEZT v2-v4 training migrations remain limited to legacy
  two-way raw datasets. Model-only inference remains corpus-independent.
- Existing checkpoints are never silently reinterpreted as manifest datasets.

## 11. Remaining risks and external gates

- Policy v1 is deterministic but conservative; fixed unsafe phrases,
  email-shaped personal-data detection, and formatting-only near duplicates are
  not semantic safety, privacy, or plagiarism classifiers.
- The current trainer adapter is capped at 256 MiB. Logical-shard sampling is
  bounded in memory but O(selected-source bytes) per sample and remains a
  correctness reference rather than a throughput-optimized loader.
- Tokenizer evidence uses tiny fixed fixtures and does not measure downstream
  model quality or a representative governed corpus.
- No production corpus, physical device power-loss survival, accelerator,
  distributed recovery, production scale, or legal/data-governance approval is
  claimed.

## 12. Recommended approval statement

> I approve TR11 - Tokenizer and production data pipeline based on commit
> `58b43b73ebe5adad3cad5ff412db9cd49c5a4a9b` and GitHub Actions run
> `43680505640`. I accept the documented C11 reference scope, KEEP-BYTE
> decision, bounded 256 MiB trainer adapter, deterministic policy limitations,
> and exclusion of production-corpus, physical power-loss, accelerator, and
> distributed-scale certification. This approval does not set Release and does
> not approve SCALE-0 or SC1-SC4.

## 13. Next dependency-eligible milestone

SCALE-0 is the next roadmap gate after TR11 approval, but it requires explicit
owner scope inputs covering target model/context/token budgets, wall-clock and
reliability goals, hardware, permitted accelerator/vendor libraries, cost, and
legal authority. SCALE-0 and SC1-SC4 were not started in this work.
