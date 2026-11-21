# TEPEGOZ Development Roadmap

Status date: 2026-11-15

Review repairs verified on Windows: MLP checkpoint v2 now carries full training
state, integrity checks and bounded loading; terminal rendering and dataset
close-error handling are hardened. Container aliasing, finite ordering, extreme
lift, weighted metric complexity, and reusable attention workspaces are repaired.
Signed confusion support is preserved; nonnegative count validation is opt-in.
CTest runs the 21-group smoke suite plus dataset-close and focused review tests.
See `SECOND_REVIEW_REPAIRS_2026-09-10.md` and `DEBUG_REPORT_2026-09-10.md`.
These MLP/primitive changes do not mark transformer model milestones complete.

The owner rejected the former narrow TR3 definition on 2026-10-19. Parameter
lifecycle is the component `TR3-A`; the complete `TR3 - End-to-End Transformer
v1` CPU/reference scope was approved on 2026-10-22. Physical power-loss
certification is excluded, and Release remains unset. This approval does not
approve TR10, TR11, SCALE-0 or SC1-SC4. See section 7 and
`TR3_END_TO_END_EXECUTION_PLAN.md`.

| TR3 status dimension | State |
| --- | --- |
| Implementation | COMPLETE |
| Verification | COMPLETE |
| Approval | APPROVED |
| Release | UNSET |

Approval is based on commit
`e82c2ccf1e907594a6e9541375aeddd4db268ac9`: GitHub Actions run
<https://github.com/ER404NF/tepegoz/actions/runs/39798450271> passed all ten
Linux GCC/Clang, macOS Clang, Windows MSVC, Windows MinGW and complete
ASan+LSan+UBSan matrix jobs. Release remains separate.

This document is the authoritative implementation roadmap for TEPEGOZ. It
preserves the completed MLP engine as a working baseline and defines the
separate path toward a decoder-only transformer. Design rationale belongs in
[`ARCHITECTURE.md`](ARCHITECTURE.md); user-facing build and usage instructions
belong in [`../README.md`](../README.md).

## 1. Objective and honest scope

TEPEGOZ has two distinct objectives:

1. Maintain a correct, tested, C11-only byte-level MLP train/checkpoint/infer
   pipeline.
2. Build a decoder-only causal transformer from first principles, prove its
   correctness at small scale, and then decide explicitly whether to evolve it
   into an accelerator-backed, distributed training system.

The second objective is a new architecture track, not an extension that makes
the existing MLP a transformer. Completion of MS1-MS7 must never be presented
as transformer completion.

The current hard constraints remain in force through the correctness track:

- C11 source only
- no C++
- no Python runtime dependency
- no external machine-learning framework
- no pretrained weights
- console application
- warnings treated as errors

These constraints support a from-scratch reference implementation. They do not
by themselves provide the GPU kernels, collective communication, mixed
precision, or distributed fault tolerance required for data-center-scale
training. Crossing that boundary requires the explicit SCALE-0 decision gate
defined below.

## 2. Status model

Each milestone is reported in four independent dimensions:

| Dimension | Meaning |
| --- | --- |
| Implementation | Required source and documentation exist. |
| Verification | Required automated checks pass in the current checkout. |
| Approval | The milestone scope and residual risks have been accepted. |
| Release | The capability is enabled in the supported user-facing path. |

Allowed status values are `NOT STARTED`, `IN PROGRESS`, `READY FOR REVIEW`,
`PASS`, `BLOCKED`, and `DEFERRED`.

A milestone is complete only when every required exit criterion passes. A
successful aggregate test suite is evidence, but it does not replace a missing
milestone-specific gate. Documentation statements and historical outputs are
not current verification evidence.

## 3. Required development procedure

Transformer work follows a strict one-function-at-a-time loop:

1. State the function contract, ownership rules, shapes, numeric assumptions,
   and failure state.
2. Add the declaration and the smallest implementation needed for that one
   contract.
3. Add a known-answer or property test.
4. Add a negative test for each validation branch owned by the function.
5. For differentiable math, add a numerical gradient check where hand-derived
   expected values are not sufficiently reliable.
6. Build with `-Wall -Wextra -Wpedantic -Werror`.
7. Run the directly relevant test and then the complete `engine_smoke` suite.
8. Perform at least one targeted fault injection and prove that the intended
   test fails for the injected defect.
9. Revert the injected defect, rerun verification, update this roadmap, and
   stop before starting the next function.

No milestone may introduce several unverified model functions and defer their
tests until the end.

## 4. Preserved baseline: MLP milestones

The MLP path remains supported throughout transformer development. Its public
types, checkpoint magic/version, default CLI behavior, and tests are regression
boundaries unless a later milestone explicitly changes them.

| Milestone | Scope | Current state |
| --- | --- | --- |
| MS1 | Engine lifecycle, identity, build metadata, console and validation helpers | PASS |
| MS2 | CLI, logging, timer, deterministic RNG | PASS |
| MS3-DATA | Raw-byte loading, split, batch ownership and deterministic sampling | PASS |
| MS4 | Float tensor forward/backward operations, embedding, sampling and filtering | PASS |
| MS5 | MLP lifecycle, forward/backward, SGD, Adam and checkpoint serialization | PASS |
| MS6 | MLP training, validation reporting, checkpoint cadence and resume | PASS |
| MS7 | MLP checkpoint loading and autoregressive inference | PASS |

Last verified baseline before TR1 wiring on 2026-08-31: `engine_smoke` exited 0
with 19 startup suites passed, 0 failed, and MS1 through MS7 reporting PASS.
The TR1 wiring increases the expected startup-suite count from 19 to 20, and the
TR3 lifecycle suite increases it from 20 to 21. The current-checkout
verification history and remaining rerun gate follow.

Physical verification on 2026-09-09 compiled and ran the 20-suite executable:
19 suites passed, all MS1-MS7 gates passed, and the transformer-foundation suite
passed. The sole failure was a new weighted-Dice product-range regression whose
fixture used an already-infinite class ratio (`2 / 1e-308`). The fixture now uses
`2e-308`, expecting the finite post-division result `+/-5e307`; a confirming
CLion rerun is pending. TR1 therefore remains `IN PROGRESS`.

The same pending verification run also covers a maintenance correction to the
MLP baseline: training and validation now use independent RNG streams, with a
regression test requiring byte-identical final parameters across different
evaluation cadences. Checkpoint saving now writes, flushes, and closes a
same-directory temporary file before replacing the destination, with a
replacement regression test and temporary-file cleanup check. Checkpoint loads
are transactional as well: successful replacement frees an existing model,
while malformed input preserves it unchanged. Model initialization now rejects
`ctx*d_embed` overflow and consistently restores the empty state on every
non-NULL failure path. Activation allocation and forward/backward validation
also reject `batch*ctx` overflow before any signed multiplication. Gradient
and Adam-state allocation now follow the same exact-empty failure contract.
Adam tensor update counts use `size_t` end-to-end, and both optimizers reject
non-finite hyperparameters; Adam additionally rejects negative or exhausted
step counters before modifying state. Dataset and batch allocation/loading now
also accept fresh storage safely, leave exact-empty outputs on failure, and
reject non-finite split fractions before float-to-integer conversion. Training
context setup now provides the same fresh-or-empty failure contract and rejects
unknown optimizer enum values instead of silently treating them as SGD. It also
rejects context/config object overlap before resetting context state, preserving
the caller's full configuration on failure. CLI numeric parsing rejects
NaN/infinity and requires unsigned seeds to begin with a decimal digit,
rejecting signed or whitespace-prefixed negative forms.
The direct generation API independently rejects non-finite temperature and
negative top-k values, so programmatic callers cannot bypass the CLI boundary.
The public CLI header now describes train/infer as active MLP runner modes and
reserves transformer architecture selection for TR2, replacing its obsolete
pre-MS5 statement that model and training code were not implemented.
Batch sampling validates split metadata consistency before deriving token
indices, preventing corrupted `train_n`/`val_n` values from indexing past the
loaded dataset.
Matrix multiplication and transpose now reject destructive output/input
aliasing before writing and have a regression test requiring inputs unchanged.
Softmax prevalidates every row before mutation, accepting intentional
`-INFINITY` masks while atomically rejecting NaN, positive infinity, and rows
with no finite logit.
Legacy `top_vector` create/resize now reject `length*sizeof(double)` overflow;
create leaves an exact-empty destination and resize preserves existing storage.
`top_matrix_create` now also initializes fresh destinations before all dimension
and overflow checks, guaranteeing exact-empty state on every non-NULL failure.
Both legacy container validity predicates now reject element/byte-count
overflow, preventing corrupted shape metadata from reaching downstream loops.
Both validity predicates also reject owned-data overlap with their metadata
object, so destroying or replacing a forged container cannot pass object
storage to `free`.
Fixed-layout `TEZ1` checkpoint loading now requires exact EOF after the final
parameter buffer and rejects appended trailing data.
Checkpoint saving preflights every parameter for finiteness before creating its
temporary file, so invalid numeric state cannot replace a good checkpoint.
Top-k masking validates finite raw logits and scratch byte size before sorting
or modifying the matrix, with atomic rejection coverage for NaN input.
Uniform random tensor initialization requires finite interval bounds and rejects
invalid bounds before consuming RNG state or changing the destination.
LayerNorm forward/backward prevalidate all numeric inputs and reject non-finite
state before allocating scratch space or modifying any output.
Causal-attention forward/backward now apply the same finite-input boundary to
Q/K/V and upstream gradients, preserving outputs on rejection.
SGD and Adam preflight parameters and gradients for finiteness; Adam also
preflights every moment buffer, rejecting invalid state before incrementing its
step or changing any parameter.

Baseline regression gate for every transformer milestone:

- `engine_smoke` exits 0.
- MS1-MS7 still report PASS.
- `engine_runner train` and `engine_runner infer` retain MLP behavior when no
  architecture option is supplied.
- Existing `TEZ1` MLP checkpoints are not reinterpreted as transformer files.

## 5. Target transformer contract

The initial transformer is a decoder-only, pre-normalization, causal language
model:

```text
token embedding + learned positional embedding
    -> N x (
         LayerNorm -> Q/K/V projections -> causal self-attention
         -> output projection -> residual
         -> LayerNorm -> feedforward expansion -> activation
         -> feedforward projection -> residual
       )
    -> final LayerNorm
    -> vocabulary projection
    -> next-token logits
```

Transformer v1 deliberately starts with one attention head and a byte
vocabulary of 256. Multi-head attention, alternative positional encodings,
subword tokenization, accelerator execution, and distributed training are
later milestones. The exact v1 normalization, projection, activation, dropout,
weight-tying, and position choices are fixed in `ARCHITECTURE.md`; they must not
be silently changed or folded into the first model implementation.

## 6. Transformer milestone summary

| ID | Milestone | Depends on | Current status |
| --- | --- | --- | --- |
| TR0 | Architecture and roadmap contract | MS1-MS7 | PASS |
| TR1 | Transformer tensor primitives and formal gate | TR0 | PASS |
| TR2 | Architecture configuration and dispatch boundary | TR1 | PASS |
| TR3 | End-to-End Transformer v1 (TR3-A through TR3-I) | TR2 | PASS (owner-approved; Release unset) |
| TR3-A | Parameter lifecycle | TR2 | PASS (verified component) |
| TR3-B | Activation/workspace lifecycle | TR3-A | PASS |
| TR3-C | One complete block forward | TR3-B | PASS |
| TR3-D | Complete model forward | TR3-C | PASS |
| TR3-E | Complete backward pass | TR3-D | PASS |
| TR3-F | Optimizer and training integration | TR3-E | PASS |
| TR3-G | Checkpointing and deterministic resume | TR3-F | PASS |
| TR3-H | Autoregressive inference | TR3-G | PASS |
| TR3-I | Final end-to-end acceptance | TR3-A-TR3-H | PASS |
| TR10 | Multi-layer and multi-head capability | TR3 | PASS |
| TR11 | Tokenizer and production data pipeline | TR10 | PASS (owner-approved; Release unset) |
| SCALE-0 | Accelerator/distributed scope decision | TR11 approved plus explicit owner scope inputs | PASS (owner-approved; Release unset) |
| SC1 | Accelerator backend | SCALE-0 approved | IN PROGRESS |
| SC2 | Distributed training and recovery | SC1 | DEFERRED |
| SC3 | Controlled pretraining and scaling laws | SC2 | DEFERRED |
| SC4 | Post-training, evaluation and safety | SC3 base model | DEFERRED |

## 7. Detailed transformer milestones

### TR0 - Architecture and roadmap contract

Objective: establish one unambiguous target and prevent the MLP and transformer
paths from sharing incompatible state accidentally.

Deliverables:

- Decoder-only causal transformer topology documented.
- MLP remains the default and stays independently operational.
- New transformer files use the `ml_transformer_*` namespace.
- Transformer checkpoints use a distinct magic and version.
- Byte vocabulary, single-head v1, learned positional embeddings, pre-norm
  residual blocks, and recompute-versus-cache policy are explicit.
- Milestone status and completion rules are documented here.

Exit criteria:

- Architecture document and roadmap agree on topology and scope.
- No document claims that a transformer model currently exists.
- The project owner approves the target and the preserved MLP boundary.

Current evidence: the architecture and milestone contract are documented and
the project owner approved continuation under this roadmap on 2026-08-31.

### TR1 - Transformer tensor primitives and formal gate

Objective: complete and expose the model-independent math required by the first
transformer block.

Implemented primitives:

- `mat_softmax_rowwise_backward`
- `mat_layernorm_rowwise`
- `mat_layernorm_rowwise_backward`
- `mat_causal_self_attention`
- `mat_causal_self_attention_backward`

Embedding lookup/backward validate the complete index array before mutation and
reject destructive table/output aliasing, making invalid-index failures atomic.
Softmax backward likewise enforces its out-of-place contract and rejects
non-finite inputs before modifying its destination.
Cross-entropy loss/backward reject malformed probability values, and fused
backward prevalidates all targets so later-row errors cannot leave a partial
gradient.
ReLU backward enforces destination/input separation and rejects non-finite
inputs before writing its destination.
The common matrix-shape invariant now rejects element-count or byte-count
overflow for both allocations and caller-provided matrix views.
Matrix copy supports overlapping views without invoking undefined behavior.
Preserved double-precision matrix and vector cloning reject distinct object or
owned-data overlap before replacing destination state, preventing a forged
shared owner from freeing the source allocation; valid exact self-clone remains
supported.
Preserved matrix transpose now applies the same pre-destruction object/data
disjointness gate and rejects malformed destination ownership unchanged.
Preserved matrix-vector multiplication extends that gate across its vector
destination and both matrix/vector inputs, including cross-type metadata/data
aliases.
Preserved matrix-matrix multiplication likewise validates its destination and
all destination/input object/data range pairs before output replacement.
Preserved matrix row, column, and diagonal extraction now apply the same
validation and complete cross-type destination/source range gate before
replacing vector output.
Preserved vector outer-product construction now validates its matrix destination
and rejects all destination/input object/data range overlaps before output
replacement.
Confusion-matrix construction now validates its destination and rejects every
destination object/data overlap with scores or one-hot targets before output
replacement.
Preserved vector dot product now rejects scalar-output overlap with either
input's metadata or complete data range before accumulation.
Preserved vector summation now rejects scalar-output overlap with its input
metadata or data range and directly covers the documented empty result.
Preserved vector mean now applies the same scalar-output range exclusion and
preserves its output sentinel when rejecting an empty input. Finite inputs now
use a sign-aware online update instead of a raw sum, avoiding avoidable overflow
when the representable mean remains finite.
Preserved vector L1 norm now rejects output overlap with its input metadata or
data range while directly retaining the documented empty result.
Preserved maximum-absolute-value reduction now rejects output/input overlap and
leaves its output sentinel unchanged when rejecting an empty vector.
Preserved absolute-argmax now rejects index-output overlap with input metadata
or data and preserves the index sentinel on empty-input rejection.
Preserved vector minimum now rejects scalar-output overlap with input metadata
or data and preserves the output sentinel on empty-input rejection.
Preserved vector maximum now mirrors the minimum's output-range rejection and
empty-input preservation contract.
Preserved vector argmin now rejects index-output overlap with input metadata or
data and preserves the index sentinel on empty-input rejection.
Preserved vector argmax now mirrors argmin's output-range and empty-rejection
guarantees while retaining first-maximum tie selection.
Preserved vector range now rejects scalar-output overlap before delegated
minimum/maximum calculation and preserves its empty-input output sentinel.
Preserved population variance now rejects scalar-output overlap before its
reductions and preserves the output sentinel when rejecting an empty vector.
Finite inputs now use scaled actual-deviation accumulation, avoiding overflow
when the population variance remains representable.
Preserved population standard deviation now applies the same output-range and
empty-rejection preservation contract. Finite inputs now use a direct scaled
deviation reduction, avoiding failure when only the intermediate variance is
unrepresentable.
Population in-place standardization now divides opposite-sign values and means
before subtraction, preventing raw-deviation overflow for finite standardized
results, and rejects non-finite input before mutation.
Preserved sample variance now rejects scalar-output overlap before reduction and
preserves both input and output when rejecting a one-element sample. Finite
inputs now use scaled actual-deviation accumulation to avoid overflow before
division by `n - 1`.
Preserved sample standard deviation now applies the same output-range and short-
sample preservation contract. Finite inputs now use a direct scaled deviation
reduction instead of materializing a potentially unrepresentable variance.
Sample in-place standardization now uses sign-aware divide-before-subtract
evaluation, preventing avoidable raw-deviation overflow, and rejects non-finite
input atomically.
In-place min-max scaling now uses a maximum-magnitude path for finite cross-zero
ranges, avoiding endpoint subtraction overflow and `Inf / Inf` results, and
rejects non-finite input atomically.
Arithmetic-sum normalization now uses maximum-magnitude scaling, compensated
summation, and scaled division to handle large totals and cancellation residuals
without materializing an overflowing sum.
Sum-to-one tolerance validation now uses the same scaled compensated reduction,
preserving finite unit residuals across large cancellation.
In-place centering now rejects non-finite inputs and unrepresentable centered
components atomically before modifying vector storage.
General in-place clipping now rejects NaN lower and upper bounds before
mutation.
General matrix clipping now rejects NaN range bounds atomically as well.
Matrix row L2 norm now rejects scalar-output overlap with the matrix object or
data and uses iterative `hypot` to avoid square-first overflow.
Matrix column L2 norm now has the same output-alias protection and stable
`hypot` reduction.
Matrix sum-of-squares now enforces its documented complete scalar-output alias
exclusion and preserves matrix metadata and storage on rejection.
The Frobenius norm now directly uses iterative `hypot` and complete
scalar-output alias rejection instead of materializing a square sum.
Primitive matrix element reads now reject scalar-output overlap with matrix
metadata or complete storage and preserve both on rejection.
Matrix row summation now rejects scalar-output overlap with matrix metadata or
complete storage and preserves both on rejection.
Finite row summation now uses magnitude scaling and compensation, with a
large-value cancellation regression.
Matrix column summation now applies the same complete scalar-output exclusion
and preservation contract.
Finite column summation now uses magnitude scaling and compensation, with a
large-value cancellation regression.
Matrix-vector multiplication now recomputes a row dot product in a scaled,
compensated domain when finite operands overflow direct accumulation. A
`1e308 + 1e308 - 1e308` regression covers the representable cancellation case
without changing the established direct path for ordinary values.
Matrix-matrix multiplication now applies the same finite-overflow recovery to
each output cell, with a focused cancellation regression and no change to its
ordinary direct-accumulation results.
Whole-matrix summation now rejects scalar-output overlap before empty handling
or reduction and preserves the matrix on rejection.
Finite summation now uses magnitude scaling and compensation, with a large-value
cancellation regression covering formerly overflowing intermediates.
Matrix row maximum now rejects scalar-output overlap before empty, bounds, and
value processing while preserving the matrix on rejection.
Matrix row minimum now applies the same complete scalar-output exclusion and
preservation contract.
Matrix column maximum now rejects scalar-output overlap before empty, bounds,
and value processing while preserving the matrix on rejection.
Matrix column minimum now applies the same complete scalar-output exclusion and
preservation contract.
Matrix trace now rejects scalar-output overlap before square validation or
diagonal reduction and preserves the matrix on rejection.
Finite trace reduction now uses magnitude scaling and compensation, with a
large-value cancellation regression.
Whole-matrix mean now rejects scalar-output overlap before empty validation,
element reduction, or its final write and preserves the matrix on rejection.
Finite-input averaging now uses magnitude scaling and compensation, with a
six-entry `1e308` regression covering the formerly overflowing raw sum.
Matrix row mean now rejects scalar-output overlap before empty/bounds validation,
row reduction, or its final write and preserves the matrix on rejection. Finite
rows now use scaled compensated averaging, with a `1e308` regression.
Matrix column mean now applies the same complete scalar-output exclusion and
preservation contract. Finite columns now use scaled compensated averaging,
with a `1e308` regression covering raw-sum overflow.
Whole-matrix maximum absolute value now rejects scalar-output overlap before
empty validation or scanning and preserves the matrix on rejection.
Matrix row maximum absolute value now applies the same complete scalar-output
exclusion and preservation contract.
Matrix column maximum absolute value now mirrors the same complete scalar-output
exclusion and preservation contract.
Whole-matrix argmax now rejects both index outputs overlapping the matrix or
each other, stages the coordinate pair, and preserves all state on rejection.
Whole-matrix argmin now mirrors the same five-range rejection, staged output,
and complete preservation contract.
Matrix row argmax now rejects index-output overlap, stages its selected column,
and preserves both matrix and output state on rejection.
Matrix row argmin now mirrors the same output-range rejection, staged commit,
and preservation contract.
Matrix column argmax now rejects index-output overlap, stages its selected row,
and preserves both matrix and output state on rejection.
Matrix column argmin now mirrors the same output-range rejection, staged commit,
and preservation contract.
Matrix absolute-value summation now rejects scalar-output overlap before empty
handling or reduction and preserves the matrix on rejection.
Matrix mean absolute value now rejects scalar-output overlap before empty
validation, magnitude reduction, or its final write and preserves the matrix.
Finite magnitudes now use scaled compensated averaging, with a `1e308` regression.
Confusion-matrix accuracy now reduces trace and total in a shared scaled domain,
with a `6e307` all-cells regression covering the former `Inf / Inf` result;
confusion error rate inherits the stable accuracy path and has its own
large-count regression.
Matrix maximum absolute difference now rejects scalar-output overlap with either
input object or complete storage and preserves both inputs on rejection.
Matrix RMSE now rejects scalar-output overlap with either input and uses dynamic
error scaling to preserve representable results that naive squaring overflows.
Matrix NaN counting now rejects count-output overlap before empty handling or
scanning and preserves matrix metadata and storage on rejection.
Matrix infinity counting now applies the same complete count-output exclusion
and preservation contract.
Matrix nonfinite counting now mirrors the same complete count-output exclusion
and preserves mixed NaN and infinity storage on rejection.
Matrix row exponential summation now rejects scalar-output overlap before empty,
bounds, or exponential processing and preserves the matrix on rejection.
Matrix column exponential summation now mirrors the same complete scalar-output
exclusion and preservation contract.
Matrix row entropy now rejects scalar-output overlap before tolerance, shape,
distribution, or entropy processing and preserves the matrix on rejection.
Matrix column entropy now mirrors the same complete scalar-output exclusion and
preservation contract.
Mean row entropy now rejects scalar-output overlap before empty validation,
delegated entropy, or averaging and preserves the matrix on rejection.
Mean column entropy now mirrors the same complete scalar-output exclusion and
preservation contract.
Matrix row cross-entropy now rejects scalar-output overlap with either input
matrix and preserves both probability distributions on rejection.
Matrix column cross-entropy now mirrors the same four-way scalar-output exclusion
and two-input preservation contract.
Mean row cross-entropy now rejects scalar-output overlap with either input before
delegated reductions or averaging and preserves both matrices on rejection.
Mean column cross-entropy now mirrors the same four-way scalar-output exclusion
and two-input preservation contract.
Mean one-hot cross-entropy now rejects scalar-output overlap with either input
matrix and preserves both probability and target storage on rejection.
Mean one-hot negative log-likelihood now enforces the same four-range rejection
and preserves both log-probability and target matrices.
Matrix row KL divergence now rejects scalar-output overlap with either input and
preserves both probability matrices on rejection.
Matrix column KL divergence now mirrors the same four-range rejection and
two-input preservation contract.
Mean row KL divergence now independently rejects scalar-output overlap before
delegated reductions and preserves both matrices on rejection.
Mean column KL divergence now mirrors the same independent four-range rejection
and two-input preservation contract.
Matrix row Jensen-Shannon divergence now rejects scalar-output overlap with
either input and preserves both probability matrices on rejection.
Matrix column Jensen-Shannon divergence now mirrors the same four-range
rejection and two-input preservation contract.
Mean row Jensen-Shannon divergence now independently rejects scalar-output
overlap before delegated reductions and preserves both inputs on rejection.
Mean column Jensen-Shannon divergence now mirrors the same independent
four-range rejection and preserves both inputs on rejection.
Matrix row perplexity now rejects scalar-output overlap before delegated entropy
or exponentiation and preserves the matrix on rejection.
Matrix column perplexity now mirrors the same complete scalar-output exclusion
and preservation contract.
Mean row perplexity now rejects scalar-output overlap before delegated row
perplexities or averaging and preserves the matrix on rejection.
Mean column perplexity now mirrors the same complete scalar-output exclusion and
preservation contract.
Matrix row Gini impurity now rejects scalar-output overlap before tolerance,
distribution, or arithmetic processing and preserves the matrix on rejection.
Matrix column Gini impurity now mirrors the same complete scalar-output exclusion
and preservation contract.
Mean row Gini impurity now rejects scalar-output overlap before delegated row
impurities or averaging and preserves the matrix on rejection.
Mean column Gini impurity now mirrors the same complete scalar-output exclusion
and preservation contract.
Exact row one-hot index extraction now rejects index-output overlap before
one-hot validation or scanning and preserves the matrix on rejection.
Exact column one-hot index extraction now mirrors the same complete index-output
exclusion and preservation contract.
Correct one-hot argmax counting now rejects count-output overlap with either
input matrix and preserves scores and targets on rejection.
Incorrect one-hot argmax counting now mirrors the same four-way count-output
exclusion and two-input preservation contract.
One-hot argmax error rate now rejects scalar-output overlap with either input and
preserves scores and targets before delegated counting or division.
One-hot argmax accuracy now rejects scalar-output overlap with either input and
preserves scores and targets before classification processing.
Confusion-matrix row summation now independently rejects scalar-output overlap
and preserves matrix metadata and storage on rejection.
Confusion-matrix column summation now mirrors the same independent rejection and
matrix-preservation contract.
Confusion-matrix trace now rejects scalar-output overlap before validation or
diagonal processing and preserves the matrix on rejection.
Confusion-matrix total now rejects scalar-output overlap before validation or
full reduction and preserves the matrix on rejection.
Confusion-matrix accuracy now rejects scalar-output overlap before delegated
reductions or division and preserves the matrix on rejection.
Confusion-matrix error rate now mirrors the same complete scalar-output exclusion
and preservation contract.
Per-class confusion precision now rejects scalar-output overlap before class and
metric processing and preserves the matrix on rejection.
Its TP/predicted-count reduction is now magnitude-scaled, with a two-entry
`1e308` column regression covering the formerly overflowing finite result.
The scaled column sum now uses compensation after a cancellation audit found
`[1, 1e-20, -1]` lost its nonzero denominator. Added direct precision and markedness
connection tests plus signed-residual/exact-zero coverage. Source-reviewed;
CLion checks are pending. Next bounded audit: downstream F1 with signed cancellation.
Per-class confusion recall now rejects scalar-output overlap before class and
metric processing and preserves the matrix on rejection.
Its TP/actual-count reduction is now magnitude-scaled, with a two-entry `1e308`
row regression covering the formerly overflowing finite result.
Per-class confusion F1 now independently rejects scalar-output overlap before
delegated metrics or its final write and preserves the matrix on rejection.
Its harmonic mean now retains the smaller metric and uses a bounded metric ratio,
fixing unequal-magnitude underflow that erased representable F1 values. Added both
metric orderings (`1e-308` versus `1e20`) and signed harmonic-mean tests; retained
the `1e-300` equal-metric case. Source-reviewed, pending CLion execution.
Next bounded audit: per-class Fowlkes-Mallows's analogous metric scaling.
Per-class confusion true-positive access now independently rejects scalar-output
overlap and preserves matrix metadata and storage on rejection.
Per-class confusion false-positive count now rejects scalar-output overlap before
its direct off-diagonal reduction and preserves the matrix on rejection.
Its count now uses a scaled compensated off-diagonal column reduction; a
`1e308` TP plus two `5e307` false positives covers the former intermediate
overflow while retaining a finite `1e308` result.
Per-class confusion false-negative count now rejects scalar-output overlap before
its direct off-diagonal reduction and preserves the matrix on rejection.
Its count now uses a scaled compensated off-diagonal row reduction; a `1e308`
TP plus two `5e307` false negatives covers the former intermediate overflow
while retaining a finite `1e308` result.
Per-class confusion true-negative count now rejects scalar-output overlap before
its direct retained-submatrix reduction and preserves the matrix on rejection.
Its scaled compensated reduction has a large-count regression where total, TP,
FP, and FN arithmetic would overflow while the final TN remains finite at
`1e308`.
Per-class confusion specificity now independently rejects scalar-output overlap
before reductions and preserves the matrix on rejection.
Its TN/FP ratio now reduces entries with shared scaling and compensation rather
than calling raw-count APIs, which rejected unrepresentable counts before scaling.
Added all-`1e308` coverage (specificity `2/3`) for all three classes, unused-row
scale isolation, and signed zero-denominator cancellation; retained the existing
denominator-overflow and weighted-specificity regressions. Source review only:
CLion compile/runtime verification is pending. A follow-up macro audit found
combining rounded TN/FP could erase a denominator residual. Specificity now reduces
TN+FP directly, with direct/macro and signed-residual tests. Next bounded audit:
NPV's analogous denominator combination; macro averaging remains a later check.
TR1/TR2 gates remain unchanged.
Per-class confusion negative predictive value now independently rejects
scalar-output overlap before reductions and preserves the matrix on rejection.
TN/FN now use shared entry scaling and compensated sums without raw-count API
calls. Added all-`1e308` coverage (NPV `2/3`) for each class and macro/weighted
callers, unused-column scale isolation, and signed zero-denominator cancellation.
Existing denominator-overflow and weighted regressions remain. Source-reviewed;
CLion compile/runtime checks are pending. Micro NPV's separate entry-scaled
multiplicity reduction is tracked below; per-class false discovery rate follows.
Follow-up cancellation review found rounded TN/FN could erase a nonzero denominator.
NPV now reduces TN+FN directly, with direct/macro and signed-residual regressions.
Next bounded audit: FPR's analogous denominator combination.
Per-class confusion false discovery rate now independently rejects scalar-output
overlap before reductions and preserves the matrix on rejection.
The selected column is now scaled before compensated FP reduction, removing
raw-count API calls. Added all-`1e308` coverage (FDR `2/3`) for every class and
macro/weighted callers, unused-column scale isolation, a `1e-20` rate, and zero
denominators. Existing large-count coverage remains. Source review only; CLion
compile/runtime verification is pending. Next bounded audit: false negative rate.
Follow-up cancellation review replaced TP plus rounded FP with an independently
compensated full-column denominator. Added direct/macro and signed-residual tests.
Macro specificity's averaging follow-up is source-wired below; CLion checks remain pending.
Per-class confusion false negative rate now independently rejects scalar-output
overlap before reductions and preserves the matrix on rejection.
The selected row is now scaled before compensated FN reduction, without calling
raw-count APIs. Added all-`1e308` coverage (FNR `2/3`) for every class and
macro/weighted callers, unused-row scale isolation, a `1e-20` rate, and zero
denominators. Existing large-count coverage remains. Source review only; CLion
compile/runtime verification is pending. Next bounded audit: false positive rate;
micro FNR's independent entry-scaled reduction is tracked below.
Follow-up cancellation audit found TP plus rounded FN could erase a nonzero row
sum. FNR now independently compensates the full-row denominator, with direct/macro
and signed-residual/exact-zero regressions. Next bounded audit: per-class FDR.
Per-class confusion false positive rate now independently rejects scalar-output
overlap before reductions and preserves the matrix on rejection.
FP/TN now use shared entry scaling and separate compensated reductions without
raw-count API calls. Added all-`1e308` coverage (FPR `1/3`) for all classes and
macro/weighted callers, unused-row scale isolation, a `1e-20` rate, and zero
denominators, retaining existing large-count coverage. Source review only;
CLion verification is pending. Next bounded audit: per-class Matthews correlation;
micro FPR's independent entry-scaled reduction is tracked below.
Follow-up cancellation review changed the denominator to a direct compensated
FP+TN reduction. Added direct/macro, signed-residual, and exact-zero coverage;
CLion execution remains pending. Next bounded audit: FNR/FDR denominator residuals.
Per-class confusion balanced accuracy now independently rejects scalar-output
overlap before delegated metrics and preserves the matrix on rejection.
Follow-up: its two-rate average now handles finite-rate sum overflow by halving
before addition, while retaining sum-first behavior for subnormal/nonfinite rates.
Added positive/negative `1e308` mean and equal-minimum-subnormal regressions.
Source-reviewed only; CLion compilation/runtime checks remain pending.
Macro balanced accuracy's accumulation follow-up is source-wired below.
Its averaging audit found an earlier recall cancellation bug: a scaled row
`[1, 1e-20, -1]` incorrectly selected the zero-denominator branch. Recall now
uses compensated accumulation. Added direct and balanced-accuracy connection
tests plus negative-residual/exact-zero coverage. Source-reviewed; CLion checks
are pending. Next bounded audit: precision's analogous column reduction.
Macro confusion precision now rejects scalar-output overlap before per-class
reductions and preserves the matrix on rejection.
Its finite metrics now use scaled, compensated averaging to avoid overflowing
the sum before division and losing signed cancellation residuals. Added regressions
for `[1e308, 1e308, 0]` and `[1e20, 1, -1e20]` class precisions.
Source-reviewed; CLion execution is pending. Next bounded audit: macro recall.
Macro confusion recall now rejects scalar-output overlap before per-class
reductions and preserves the matrix on rejection.
Its finite class metrics now use scaled, compensated averaging, with regressions
for `[1e308, 1e308, 0]` and `[1e20, 1, -1e20]` recalls. Source-reviewed;
CLion checks remain pending. Next bounded audit: macro F1's accumulation.
Macro confusion F1 now rejects scalar-output overlap before per-class reductions
and preserves the matrix on rejection.
Its finite scores now use scaled, compensated averaging. Added a four-class
`[1e308, 1e308, 0, 0]` regression and a seven-class cancellation regression with
opposing `1e20` scores and a unit residual. Source-reviewed; CLion checks pending.
Next bounded audit: macro specificity's accumulation and reachable signed ranges.
Micro confusion precision now rejects scalar-output overlap before aggregate
count reductions and preserves the matrix on rejection.
It now reduces diagonal/total entries directly with shared scaling and compensation,
without raw-count APIs. Added dense all-`1e308` coverage (`1/3`), zero-denominator
and signed-total regressions, retaining the prior diagonal test. Source-reviewed;
CLion checks remain pending. Next bounded audit: micro recall's count path.
Micro confusion recall now rejects scalar-output overlap before aggregate count
reductions and preserves the matrix on rejection.
It delegates to micro precision's diagonal/total reduction after confirming the
full-matrix formula and validation contracts match, avoiding raw FN overflow.
Added dense count-overflow, asymmetric aggregation, zero-denominator, and signed
total cases; retained diagonal-overflow and alias tests. Source-reviewed, pending
CLion execution. Next bounded audit: micro F1 and its downstream connections.
Micro confusion F1 now directly delegates to the equivalent micro-precision
diagonal/total reduction, including validation and output-alias rejection.
Removed duplicate scans and harmonic-mean arithmetic; retained the `1e-300`
regression and added dense overflow, asymmetric aggregation, zero denominators,
and a negative ratio. Source-reviewed; CLion execution remains pending.
Next bounded audit: micro negative predictive value's raw-count aggregation.
Macro confusion specificity now rejects scalar-output overlap before per-class
reductions and preserves the matrix on rejection.
Its finite class scores now use scaled, compensated averaging. Added four-class
regressions for an overflowing raw sum with finite mean (`5e307`) and signed
cancellation retaining a small score (mean `0.25`). Nonfinite-score propagation
is unchanged. Source-reviewed only; CLion compile/runtime verification is pending.
Macro negative predictive value's averaging follow-up is source-wired below.
Macro confusion balanced accuracy now rejects scalar-output overlap before
per-class reductions and preserves the matrix on rejection.
Finite scores now use scaled, compensated averaging. Added positive/negative
overflowing-sum regressions with finite means of `+/-(2/3)*1e308`, connecting
the corrected per-class average, and an all-zero-scale regression. Nonfinite
propagation is unchanged. Source review only; CLion execution remains pending.
Macro Jaccard's accumulation follow-up is source-wired below.
Weighted confusion precision now rejects scalar-output overlap before support and
metric reductions and preserves the matrix on rejection.
Follow-up adds independent support-total and finite weighted-term compensation.
Added a diagonal signed-cancellation regression retaining a positive support
residual and negative/zero-support rejection with unchanged output. Source
review only; CLion checks remain pending.
Product-overflow follow-up adds exponent-aligned compensated recomputation when
finite metrics produce a nonfinite numerator. Division precedes exponent restoration;
nonfinite class metrics retain ordinary propagation. Added positive/negative
overflowing-product regressions with finite quotients of approximately +/-1e308.
Fallback follow-up adds seven-class regressions for cancelling overflowing
products, a retained unit numerator (quotient `0.2`), zero products, and genuinely
nonfinite class metrics. Source-traced only; execution remains pending in CLion.
Underflow follow-up extends that fallback to nonzero products rounded to zero.
Added positive/negative regressions with representable quotients near +/-1e-200.
Nonfinite class-metric propagation is unchanged; CLion execution remains pending.
Subnormal follow-up also selects the fallback for nonzero subnormal products,
with positive/negative quotient-precision regressions near +/-2e-162. Source
review only; CLion execution remains pending.
Weighted F1's support/numerator accumulation follow-up is source-wired below.
Its supports are now formed in a shared entry-scaled domain before weighted
accumulation, with `1e308` diagonal and overflowing-row regressions covering
both raw total-support and individual-support failures.
Weighted confusion F1 now rejects scalar-output overlap before support and metric
reductions and preserves the matrix on rejection.
Follow-up adds independent support-total and finite weighted-term compensation.
Added a signed diagonal regression retaining a positive support residual and
negative/zero-support rejection with unchanged output. Source-reviewed only;
CLion checks remain pending.
Product-range follow-up adds exponent-aligned compensated recomputation for
nonfinite numerator sums or nonzero products rounded to zero, provided class
metrics are finite. Added positive/negative underflowing-product regressions
with representable quotients near +/-2e-200. Nonfinite class metrics propagate.
Weighted precision's product-underflow follow-up is source-wired above.
Weighted precision's subnormal-product follow-up is source-wired above.
Weighted F1's subnormal follow-up also selects the fallback for nonzero subnormal
products. Added positive/negative quotient-precision regressions near +/-4e-162.
Source-reviewed only; CLion compilation/runtime checks remain pending.
Weighted recall's conditional reduction-identity follow-up is source-wired below.
Its supports are now formed in a shared entry-scaled domain, with `1e308`
diagonal and overflowing-row regressions covering both support failure modes.
Weighted confusion recall now rejects scalar-output overlap before support and
metric reductions and preserves the matrix on rejection.
Nonzero row support now cancels recall's denominator before division, contributing
the scaled diagonal directly; zero-support rows retain zero contribution. Both
sums are compensated. Added cancellation-residual and overflowing-recall/zero-row
regressions. Source-reviewed only; CLion compilation/runtime checks remain pending.
Boundary follow-up adds regressions for negative row support with positive total,
a negative weighted result, and unchanged output on all-zero, negative-residual,
and exact-zero total rejection. Source-traced only; CLion execution remains pending.
Weighted specificity's cancellation follow-up is source-wired below.
Its supports are now formed in a shared entry-scaled domain, with `1e308`
diagonal and overflowing-row regressions covering both support failure modes.
Weighted confusion specificity now rejects scalar-output overlap before support
and metric reductions and preserves the matrix on rejection.
Both support and finite weighted-term sums now have independent compensation.
Added positive-support residual/zero-class coverage and unchanged-output
nonpositive-support rejection. Source-reviewed only; CLion checks remain pending.
Product-range follow-up reuses exponent-aligned compensated recomputation for
finite metrics producing nonfinite sums or subnormal/zero-rounded products.
Added positive/negative overflowing-product regressions with finite quotients
near +/-1e308. Nonfinite class metrics retain propagation; CLion checks are pending.
Numerator follow-up adds a four-class regression retaining two tiny weighted
terms between opposite unit terms, plus genuinely nonfinite class propagation.
Source-traced only; CLion execution remains pending.
Underflow follow-up adds positive/negative minimum-subnormal result regressions
and genuine final-underflow-to-zero cases, with zero-product classes present.
Source-traced only; CLion compilation/runtime checks remain pending.
Weighted balanced accuracy's cancellation follow-up is source-wired below.
Its supports are now formed in a shared entry-scaled domain, with large-diagonal
and overflowing-row regressions covering both support failure modes.
Weighted confusion balanced accuracy now rejects scalar-output overlap before
support/metric reductions and preserves the matrix on rejection.
Independent support and finite weighted-term compensation now retains a positive
support residual and the half-sized numerator residual (result `0.5`). Added
unchanged-output negative/zero-support rejection tests. Source-reviewed only;
CLion compilation/runtime checks remain pending.
Product-range follow-up reuses exponent-aligned compensated recomputation for
finite metrics producing nonfinite sums or subnormal/zero-rounded products.
Added four-class positive/negative overflowing-product regressions with finite
quotients near +/-5e307. Nonfinite class metrics retain propagation; CLion checks
remain pending. Weighted NPV's cancellation follow-up is source-wired below.
Its supports are now formed in a shared entry-scaled domain, with large-diagonal
and overflowing-row regressions covering both support failure modes.
Macro confusion negative predictive value now rejects scalar-output overlap
before per-class reductions and preserves the matrix on rejection.
Finite scores now use scaled, compensated averaging with legacy nonfinite-score
propagation preserved. Added transposed specificity regressions for a finite
`5e307` mean despite raw-sum overflow and a `0.25` signed-cancellation mean.
Source review only; compilation and runtime verification remain pending in CLion.
Macro false positive rate's accumulation follow-up is source-wired below.
Macro confusion false positive rate now rejects scalar-output overlap before
per-class reductions and preserves the matrix on rejection.
Finite class rates now use scaled, compensated averaging, preserving legacy
nonfinite propagation. Added four-class regressions for a finite `-5e307` mean
despite raw-sum overflow and a `0.25` mean retaining a signed-cancellation residual.
Source-reviewed only; CLion compilation and runtime checks remain pending.
Macro false negative rate's accumulation follow-up is source-wired below.
Weighted confusion negative predictive value now rejects scalar-output overlap
before support/metric reductions and preserves the matrix on rejection.
Independent support and finite weighted-term compensation now retains positive
support residuals. Added zero-class/residual acceptance and unchanged-output
negative/zero-support rejection regressions. Source-reviewed only; CLion checks
remain pending. Product-range follow-up adds exponent-aligned compensated
recomputation for finite metrics producing nonfinite sums or subnormal/zero-rounded
products. Added positive/negative overflowing-product regressions with finite
quotients near +/-1e308. Nonfinite class metrics retain propagation.
Added source-traced regressions for genuinely infinite class NPV propagation
and simultaneous numerator/support cancellation residuals (weighted value one).
These new regressions have not been compiled or run.
Underflow coverage now includes positive/negative quotient recovery from
zero-rounded products (a=1e-200, b=+/-1e-200) and nonzero subnormal products
(a=2e-162, b=+/-2e-162), with only class zero having nonzero row support.
Source review requires no further NPV algorithm change for these fixtures;
compilation and execution remain pending in CLion.
Next required gate: project-owner CLion compilation and direct `engine_smoke`
execution for the current source, followed by the documented TR1 fault injection.
Its supports are now formed in a shared entry-scaled domain, with large-diagonal
and overflowing-row regressions covering both support failure modes.
Weighted confusion false positive rate now rejects scalar-output overlap before
support/metric reductions and preserves the matrix on rejection.
Support and finite weighted-term sums now use independent compensation. Fixed
source-confirmed rejection of positive support residuals between cancelling
unit supports. Added positive-residual acceptance and unchanged-output
negative/zero-support rejection regressions. Product-range follow-up adds
exponent-aligned compensated recomputation when finite metrics produce
nonfinite sums or subnormal/zero-rounded products. Added positive/negative
overflowing-product finite-quotient cases and genuinely infinite class FPR
propagation coverage. Source-reviewed only; CLion compilation/tests are pending.
Added signed underflow boundary fixtures with one contributing class: a=|b|=
2e-162 yields the smallest subnormal magnitude; a=|b|=1e-200 genuinely rounds
the final quotient to zero. No further algorithm change for these source-traced
cases; execution remains pending.
Added positive/negative numerator-cancellation regressions with supports
[1, epsilon, -1, 2] and rounded class rates [1, 1, 1, 0]. Expected aggregation
is +/-5e-21 for epsilon=+/-1e-20; these tests do not claim exact real-valued
class-rate recovery. Source-traced only; CLion checks remain pending.
Its supports are now formed in a shared entry-scaled domain, with nonzero-rate
and overflowing-row regressions covering both support failure modes.
Weighted confusion false negative rate now rejects scalar-output overlap before
support/metric reductions and preserves the matrix on rejection.
Direct compensated reduction cancels nonzero row support against each FNR
denominator, accumulating scaled off-diagonal entries and excluding exactly
zero-support rows. Support totals are independently compensated. Added residual
support acceptance/rejection, overflowing-class finite-aggregate, zero-row,
and tiny-error regressions. This intentionally avoids propagating intermediate
class FNR overflow when the direct weighted result is finite. Source-reviewed
only; compilation and execution remain pending in CLion.
Added signed numerator-cancellation regressions retaining +/-1e-20 between
opposite unit contributions, plus negative nonzero row-support inclusion cases.
Expected quotients are +/-1e-20/3 and +/-1e-20 respectively; source-traced only.
Its supports are now formed in a shared entry-scaled domain, with nonzero-rate
and overflowing-row regressions covering both support failure modes.
Macro confusion false negative rate now rejects scalar-output overlap before
per-class reductions and preserves the matrix on rejection.
Finite rates now use scaled, compensated averaging; nonfinite propagation is
unchanged. Added three-class regressions for a finite `-(2/3)*1e308` mean despite
raw-sum overflow and a `1/3` mean retaining a signed-cancellation residual.
Source-reviewed only; compilation and execution remain pending in CLion.
Macro false discovery rate's accumulation follow-up is source-wired below.
Macro confusion false discovery rate now rejects scalar-output overlap before
per-class reductions and preserves the matrix on rejection.
Finite rates now use scaled, compensated averaging with legacy nonfinite
propagation preserved. Added column-based regressions for a finite
`-(2/3)*1e308` mean despite raw-sum overflow and a `1/3` cancellation-residual mean.
Source-reviewed only; compilation and runtime verification remain pending in CLion.
Per-class balanced accuracy's two-rate average follow-up is source-wired above.
Weighted confusion false discovery rate now rejects scalar-output overlap before
support/metric reductions and preserves the matrix on rejection.
Added independent compensation and exponent-aligned recomputation for finite
metrics with nonfinite sums or subnormal/zero-rounded products. Nonfinite class
metrics retain propagation. Regressions cover support-residual acceptance,
unchanged output on nonpositive support, positive/negative overflowing-product
finite quotients, and infinite class propagation. Source-reviewed only;
compilation and execution remain pending in CLion.
Added signed underflow-recovery cases with supports [a, 0, 0] and class-zero
FDR b/(1+b): a=|b|=1e-200 exercises zero-rounded products, while a=|b|=2e-162
exercises nonzero subnormal products. Both must retain a quotient near b.
No additional algorithm change is required by source review of these fixtures;
compilation and runtime results remain pending.
Added signed numerator-cancellation cases with exact class rates [1, 1, 1, 0]
and supports [1, epsilon, -1, 2], expecting +/-5e-21 for epsilon=+/-1e-20.
These isolate weighted compensation from per-class rounding; source-reviewed
only, with CLion compilation/execution still pending.
Its supports are now formed in a shared entry-scaled domain, with nonzero-rate
and overflowing-row regressions covering both support failure modes.
Micro confusion negative predictive value now rejects scalar-output overlap
before aggregate reductions and preserves the matrix on rejection.
It now reduces entry-scaled TN multiplicities and total directly with compensation,
avoiding per-class count overflow. Added dense all-`1e308` (`2/3`), zero-total,
binary-multiplicity, and one-class tests; retained large-diagonal coverage.
Source review only; CLion execution is pending. Next bounded audit: micro specificity.
Micro confusion specificity now rejects scalar-output overlap before aggregate
reductions and preserves the matrix on rejection.
It delegates to micro NPV after verifying summed FP equals summed FN and the API
contracts match. This removes its raw-count aggregation. Added dense-overflow,
zero-total, asymmetric binary, and single-class connection tests; retained prior
large-diagonal and alias coverage. Source-reviewed, pending CLion verification.
Next bounded audit: micro false positive rate's raw-count path.
Micro confusion false positive rate now rejects scalar-output overlap before
aggregate reductions and preserves the matrix on rejection.
It now reduces scaled off-diagonal/total entries without raw-count APIs, using
(n-1) times total as denominator. Added dense count-overflow, tiny-rate, zero-total,
binary-multiplicity, and single-class tests; retained previous large-count coverage.
Source-reviewed; CLion checks remain pending. Next bounded audit: micro FNR/FDR.
Micro confusion balanced accuracy now independently rejects scalar-output
overlap before delegated metrics and preserves the matrix on rejection.
Its average now handles overflowing finite sums without prematurely halving
subnormal operands. Added dense-count connection, positive/negative average
overflow, and subnormal tests. Source-reviewed, pending CLion execution.
Next bounded audit: per-class balanced accuracy's analogous averaging expression.
Micro confusion false negative rate now rejects scalar-output overlap before
aggregate reductions and preserves the matrix on rejection.
It now directly reduces scaled off-diagonal/total entries with compensation,
avoiding raw FN overflow and subtraction from recall. Added dense overflow,
tiny-rate, zero/signed-total, and single-class tests; retained large-count coverage.
Source-reviewed, pending CLion execution. Next bounded connection: micro FDR.
Micro confusion false discovery rate now rejects scalar-output overlap before
aggregate reductions and preserves the matrix on rejection.
It now delegates to the equivalent micro-FNR reduction after verifying the full
matrix formula and matching contracts. Added dense-overflow, tiny-rate,
asymmetric-aggregation, and zero/signed-total tests; retained large-count and
alias coverage. Source-reviewed; CLion execution remains pending.
Next bounded audit: micro Jaccard's remaining raw-count aggregation.
Per-class confusion MCC now rejects scalar-output overlap before count reductions
and preserves the matrix on rejection. Its numerator and denominator products now
retain independent binary exponents. Counts are formed in four compensated, independently entry-scaled
buckets without raw-count API calls. Added overflowing-count independence (all
classes plus macro/weighted callers), perfect-correlation, and anticorrelation
regressions; retained existing scaled-arithmetic coverage. Source review only,
CLion verification pending. MCC products now use separate binary exponents for
the determinant and square-root denominator, retaining representable ratios when
intermediate products underflow. Added denominator-underflow and both signs of
numerator-underflow regressions. Independent count scales and exponent-aligned
marginals now avoid erasing tiny counts beside unrelated huge counts; new
`1e-308`/`1e308` perfect-correlation and anticorrelation cases are source-wired.
CLion checks remain pending. Next bounded audit: Jaccard's raw-count path, then
Dice. Arbitrary signed cancellation within a bucket is not exact arithmetic.
Per-class confusion informedness now independently rejects scalar-output overlap
before delegated metrics and preserves the matrix on rejection.
Per-class confusion markedness now independently rejects scalar-output overlap
before delegated metrics and preserves the matrix on rejection.
Macro confusion MCC now rejects scalar-output overlap before per-class reductions
and preserves the matrix on rejection.
Finite scores now use scaled, compensated averaging. Added a nonnegative
four-class regression retaining a small score between cancelling rounded scores,
plus zero-scale coverage. This improves aggregation, not the precision already
lost within individual class scores. Nonfinite propagation is unchanged.
Source-reviewed only; CLion compilation/runtime checks remain pending.
Weighted precision's accumulation audit exposed cancellation loss, tracked above.
Weighted confusion MCC now rejects scalar-output overlap before support/metric
reductions. Independent support and finite weighted-term compensation fixes
positive support residuals lost between cancelling unit supports. Added signed
diagonal acceptance and unchanged-output negative/zero-support rejection cases.
Added a nonnegative four-class numerator-cancellation fixture expecting
-1e-40/9 from the rounded class metrics/supports. This is an aggregation
regression, not an exact real-arithmetic MCC guarantee; execution is pending.
Added subnormal aggregate coverage at epsilon=2^-530 (one minimum-subnormal
unit tolerance) and true final underflow at epsilon=1e-200. Follow-up now detects
subnormal or zero-rounded finite products and recomputes them in an exponent-
aligned compensated domain; these existing fixtures exercise the new branch.
A candidate signed product-overflow case was rejected as evidence because
per-class bucket rounding triggers the zero-denominator convention first.
Added a finite signed-input fixture with positive total support, checking
per-class NaN and weighted NaN propagation. MCC product-overflow reachability
remains an open fixture-design item; the generic finite-overflow recovery branch
is now present, but current boundary cases do not prove complete numerical-range
safety.
Nonfinite derived terms retain propagation. Source-reviewed only; CLion
compilation and execution remain pending. Its overlap guard precedes these
reductions and preserves the matrix on rejection.
Its supports are now formed in a shared entry-scaled domain, with large-diagonal
and overflowing-row regressions covering both support failure modes.
Macro confusion informedness now rejects scalar-output overlap before per-class
reductions and preserves the matrix on rejection.
Finite scores now use scaled, compensated averaging. Added positive/negative
overflowing-sum regressions with finite means of `+/-(2/3)*1e308` and the zero
matrix's existing `-1` convention. Nonfinite propagation is unchanged.
Source-reviewed only; CLion compilation/runtime checks remain pending.
Macro markedness accumulation follow-up is source-wired below.
Weighted confusion informedness now rejects scalar-output overlap before
its reductions. Independent support and finite weighted-term compensation
fixes rejection of positive support residuals between cancelling unit supports.
Added signed diagonal acceptance and unchanged-output nonpositive-support
regressions. Product-range follow-up adds exponent-aligned compensated
recomputation for finite metrics with nonfinite sums or subnormal/zero-rounded
products, preserving nonfinite class propagation. Added signed overflowing
products with finite quotients near +/-1e308 and a positive-infinity class
propagation case. Source-reviewed only; CLion compilation and execution remain
pending. Added a four-class diagonal cancellation fixture with all class scores
equal to one: both numerator/support retain 2e-20 and the weighted result is one.
No further algorithm change is required by source review of this case.
The analogous markedness path is now also fixed with compensated three-term
evaluation. Regressions cover precision/NPV in either ordering at +/-1e-200
and the smallest positive subnormal. Source-reviewed only; CLion checks pending.
Added large-rate cancellation (-1), opposite-infinity propagation (NaN), and
same-sign finite-rate sum overflow (+infinity) regressions. Cancellation and
NaN cases include weighted integration; these remain source-traced expectations.
The subsequent underflow audit found earlier loss in per-class informedness:
tiny recall + 1 - 1 (or the swapped rates) rounded to zero before weighting.
Added compensated three-term evaluation, with both class-rate orderings and
weighted integration covered at 1e-200 and the smallest positive subnormal.
Added signed follow-up coverage: negative tiny rates in either ordering,
opposite finite rates near +/-1e308 retaining the final -1, and opposite
infinities preserving NaN propagation, including weighted integration.
Product-underflow fixtures now isolate one contribution a*b with total support
rounding to one: signed a=|b|=2e-162 cases yield minimum-subnormal magnitudes,
while a=|b|=1e-200 genuinely rounds the final result to zero. They exercise the
per-class cancellation fix together with weighted product-range handling.
Source-reviewed only; compilation and execution remain pending in CLion.
The guard precedes
support/metric reductions and preserves the matrix on rejection.
Its supports are now formed in a shared entry-scaled domain, with large-diagonal
and overflowing-row regressions covering both support failure modes.
Macro confusion markedness now rejects scalar-output overlap before per-class
reductions and preserves the matrix on rejection.
Finite scores now use scaled, compensated averaging. Added transposed
informedness regressions with finite means of `+/-(2/3)*1e308` despite raw-sum
overflow and the zero matrix's `-1` convention. Nonfinite propagation is unchanged.
Source-reviewed only; CLion compilation/runtime checks remain pending.
Remaining-macro audit exposed an earlier prevalence reduction bug, tracked below.
Weighted confusion markedness now rejects scalar-output overlap before
its reductions. Independent support and finite weighted-term compensation
fixes rejection of positive support residuals. Added signed diagonal acceptance
and unchanged-output negative/zero-support rejection cases. Product-range
follow-up adds exponent-aligned compensated recomputation for finite metrics
with nonfinite sums or subnormal/zero-rounded products. Nonfinite class metrics
retain propagation. Added signed overflowing-product finite-quotient cases
near +/-1e308 and negative-infinity class propagation coverage. Source-reviewed
only; CLion compilation and execution remain pending.
The guard precedes
support/metric reductions and preserves the matrix on rejection.
Weighted markedness follow-up adds signed zero-rounded/subnormal product
recovery at 1e-200 and 2e-162. Positive supports are [a, a, 0]; negative
supports are [2a, -a, 0], with the corresponding rounded score patterns, plus
simultaneous numerator/support residual retention in a four-class diagonal
fixture. These check rounded-score aggregation; no further algorithm change
is required by source review. Debug/code review caught and corrected an earlier
invalid version of the underflow fixture whose false-positive term changed
precision and therefore did not produce the claimed markedness. The corrected
fixture now matches the documented supports and score derivation. CLion
execution remains pending.
Its supports are now formed in a shared entry-scaled domain, with large-diagonal
and overflowing-row regressions covering both support failure modes.
Micro confusion informedness now independently rejects scalar-output overlap
before delegated metrics and preserves the matrix on rejection.
Micro confusion markedness now independently rejects scalar-output overlap before
delegated metrics and preserves the matrix on rejection.
Confusion expected accuracy now rejects scalar-output overlap and multiplies
normalized marginals, with `1e200` scale-invariance and `6e307` raw-total
overflow regressions.
Cohen's kappa now independently rejects scalar-output overlap before delegated
accuracy metrics and preserves the matrix on rejection. A `6e307` all-cells
regression verifies the stable observed/expected accuracy connection.
Per-class confusion Jaccard now rejects scalar-output overlap and uses scaled
entry-level union reduction without raw-count API calls. Added all-`1e308`
coverage (Jaccard `0.2`) for every class and macro/weighted callers, unused-region
scale isolation, and zero denominators; retained the earlier denominator-overflow
case. Source review only; CLion checks remain pending. Next bounded audit: Dice's
raw-count path. Micro Jaccard's entry-scaled reduction is tracked below.
Macro confusion Jaccard now rejects scalar-output overlap before per-class
reductions and preserves the matrix on rejection.
Finite scores now use scaled, compensated averaging with legacy nonfinite
propagation preserved. Added five-class regressions for a finite `4e307` mean
despite raw-sum overflow and a `0.2` mean retaining an isolated class score.
Source-reviewed only; compilation and runtime checks remain pending in CLion.
Macro Dice's accumulation follow-up is source-wired below.
Weighted confusion Jaccard now rejects scalar-output overlap before support and
metric reductions. Independent support and finite weighted-term compensation
fixes positive support residual loss. Exponent-aligned recomputation now handles
finite metrics with nonfinite sums or subnormal/zero-rounded products; nonfinite
class metrics retain propagation. Added signed diagonal residual acceptance and
unchanged-output nonpositive-support rejection cases. Source-reviewed only;
CLion compilation/execution remain pending. Added nine-class signed fixtures
whose independently controlled support, union residual, and total support
exercise positive/negative overflowing products with finite quotients near
+/-1e308 and genuinely infinite class propagation. The guard precedes
metric reductions and preserves the matrix on rejection.
Added signed smallest-subnormal and true-final-underflow cases using support a
and class-zero Jaccard b/(1+a), with a=|b| at 2e-162 and 1e-200 respectively.
The existing diagonal score-one fixture already verifies simultaneous numerator
and support residual retention. Source-reviewed only; CLion checks are pending.
Its supports are now formed in a shared entry-scaled domain, with `1e308`
diagonal and overflowing-row regressions covering both support failure modes.
Per-class confusion Fowlkes-Mallows now independently rejects scalar-output
overlap before delegated metrics and preserves the matrix on rejection.
Its geometric mean now keeps binary exponents separate through the square root,
fixing unequal-magnitude underflow. Added both metric orderings and signed-product
tests; retained the `1e-300` equal-metric regression. Source-reviewed; CLion checks
remain pending. Next bounded audit: micro Fowlkes-Mallows's redundant metric scaling.
Macro confusion Fowlkes-Mallows now rejects scalar-output overlap before
per-class reductions and preserves the matrix on rejection.
Finite scores now use scaled, compensated averaging; nonfinite propagation is
unchanged. Added a four-class finite `5e307` mean despite raw-sum overflow,
all-zero scores, and undefined-class propagation regressions. Source-reviewed
only; CLion compilation/runtime checks remain pending.
Macro informedness accumulation follow-up is source-wired above.
Weighted confusion Fowlkes-Mallows now rejects scalar-output overlap, preserves
the matrix on rejection, and forms supports in a shared entry-scaled domain.
Independent support and finite weighted-term compensation fixes positive
support residual loss; nonfinite terms retain propagation. Added signed
diagonal residual acceptance and unchanged-output negative/zero-support cases.
Product-range review found reachable underflow rather than a supported overflow
case. Exponent-aligned recomputation now recovers finite FM after subnormal or
zero-rounded weighted products. Added a=2e-216 and minimum-subnormal support
fixtures with expected sqrt(a/(1+a)) quotients. Overflow reachability remains
source-reasoned rather than exhaustively proven; no overflow regression was
invented. Nonfinite class propagation remains unchanged.
Source-reviewed only; CLion compilation/execution remain pending. Existing
`1e308` diagonal and overflowing-row regressions cover both support failures.
Micro confusion Jaccard now rejects scalar-output overlap, preserves the matrix
on rejection, and reduces scaled entries directly with compensated sums. Each
off-diagonal entry contributes twice to the denominator, removing raw-count API
calls. Added dense overflow, asymmetric multiplicity, tiny-ratio, and zero-total
tests; retained the large-diagonal test. Source-reviewed, pending CLion execution.
Next bounded audit: micro Dice's remaining raw-count path.
Micro confusion Fowlkes-Mallows now independently rejects scalar-output overlap,
preserves the matrix on rejection, and computes the absolute micro-precision
ratio (equal micro precision/recall) without duplicate reductions or products.
Added dense-overflow, asymmetric, and signed/zero/large-ratio tests; retained
`1e308` and `1e-300` coverage. Source-reviewed; CLion checks remain pending.
Next bounded audit: macro precision's final accumulation for large signed metrics.
Per-class confusion Dice now rejects scalar-output overlap, preserves the matrix
on rejection, and scales relevant entries before compensated denominator
reduction without raw-count API calls. Added all-`1e308` coverage (Dice `1/3`)
for all classes and macro/weighted callers, unused-region scale isolation, and
zero denominators; retained the doubled-numerator regression. Source-reviewed,
pending CLion execution. Next bounded audit: micro precision's raw-count path,
followed by the other micro metrics, including micro Dice.
Macro confusion Dice now rejects scalar-output overlap before per-class
reductions and preserves the matrix on rejection.
Finite scores now use scaled, compensated averaging with legacy nonfinite
propagation preserved. Added five-class regressions for a finite `4e307` mean
despite raw-sum overflow and a `0.2` mean retaining an isolated class score.
Source-reviewed only; compilation and runtime checks remain pending in CLion.
Macro Fowlkes-Mallows accumulation follow-up is source-wired above.
Weighted confusion Dice now rejects scalar-output overlap, preserves the matrix
on rejection, and forms supports in a shared entry-scaled domain. Independent
support and finite weighted-term compensation fixes cancellation residual loss;
finite metrics with nonfinite sums or subnormal/zero-rounded products use
exponent-aligned recomputation, while nonfinite classes retain propagation.
Added simultaneous numerator/support residual and unchanged-output nonpositive-
support regressions. Source-reviewed only; CLion checks remain pending. `1e308`
diagonal and overflowing-row regressions cover both support failures.
Added nine-class signed product-overflow fixtures with finite quotients near
+/-5e307 and nonfinite class propagation. Added three-class signed recovery
from subnormal weighted products at 2e-162 and zero-rounded products at 1e-200.
Source-reviewed only; CLion compilation/execution remain pending.
Micro confusion Dice now rejects scalar-output overlap, preserves the matrix on
rejection, and delegates to the equivalent micro-precision reduction after formula
and contract review. Added dense-overflow, asymmetric-aggregation, tiny-ratio, and
zero/signed-ratio tests, retaining the large-diagonal test. Source-reviewed;
CLion execution is pending. Source search found no remaining direct raw per-class
count calls in metric implementations. This is not runtime evidence. Next bounded
audit: micro balanced accuracy's final averaging arithmetic for signed inputs.
Per-class confusion prevalence now rejects scalar-output overlap, preserves the
matrix on rejection, and uses a shared scaled row/total reduction; a `1e308`
diagonal regression covers the formerly overflowing finite result.
Follow-up: row and total now use independent compensated sums. Added positive
total residual/macro-connection coverage, a small numerator residual, and
nonpositive-total rejection with unchanged output. Source-reviewed only;
CLion compilation/runtime checks remain pending.
Detection rate's total-reduction follow-up is source-wired below.
Per-class confusion detection rate now rejects scalar-output overlap, preserves
the matrix on rejection, and uses a shared scaled TP/total reduction; a `1e308`
diagonal regression covers the formerly overflowing finite result.
Its total now uses compensated summation. Added positive-residual direct/macro
regressions and negative/zero-total rejection with unchanged output. Source
review only; CLion compilation and runtime checks remain pending.
Detection prevalence's cancellation follow-up is source-wired below.
Per-class confusion detection prevalence now rejects scalar-output overlap,
preserves the matrix on rejection, and uses a shared scaled column/total
reduction; a `1e308` diagonal regression covers the formerly overflowing result.
Column and total now use independent compensated sums. Added positive residual
and macro-connection tests, small numerator coverage, and nonpositive-total
rejection with unchanged output. Source-reviewed only; CLion checks remain pending.
Macro prevalence's averaging follow-up is source-wired below.
Per-class confusion lift now independently rejects scalar-output overlap before
delegated metrics and preserves the matrix on rejection.
Macro confusion prevalence now rejects scalar-output overlap, preserves the
matrix on rejection, and has a `1e308` regression for its scaled per-class path.
Follow-up replaces per-class division/averaging with the row-partition identity
`1 / class_count` after scaled, compensated positive-total validation. Added
cancellation and overflowing-class-ratio regressions plus unchanged-output
rejection for negative, zero, and all-zero totals. Previously nonfinite
intermediate ratios no longer poison this finite aggregate. Source review only;
CLion checks remain pending. Macro detection prevalence's column-partition
follow-up is source-wired below.
Macro confusion detection rate now rejects scalar-output overlap, preserves the
matrix on rejection, and has a `1e308` regression for its scaled per-class path.
Follow-up replaces per-class ratios with direct compensated scaled trace/total
reductions and exponent-aware division by total and class_count. Added finite
aggregate range, cancelling overflowing ratios, and unchanged-output rejection
regressions. Source-reviewed only; CLion compilation/runtime checks remain pending.
Macro MCC's accumulation follow-up is source-wired above.
Macro confusion detection prevalence now rejects scalar-output overlap,
preserves the matrix on rejection, and has a `1e308` regression for its scaled
per-class path.
Follow-up delegates to macro prevalence's validated `1 / class_count` identity,
avoiding repeated reductions and intermediate ratio overflow. Dedicated source
regressions cover cancellation, overflowing ratios, and unchanged-output
nonpositive-total rejection. CLion compilation/runtime checks remain pending.
Macro detection rate's aggregate-division follow-up is source-wired above.
Weighted confusion detection rate now rejects scalar-output overlap, preserves
the matrix on rejection, and forms supports in a shared entry-scaled domain;
`1e308` diagonal and overflowing-row regressions cover both support failures.
Follow-up adds independent compensated support/weighted sums and exponent-
aligned reconstruction for overflowing, subnormal, and zero-rounded finite
products while retaining nonfinite propagation. Added four-class signed finite-
quotient fixtures near +/-1e308 plus three-class signed subnormal-boundary and
true-final-underflow coverage. Source-reviewed only; CLion compilation and
execution remain pending.
Weighted confusion detection prevalence now rejects scalar-output overlap,
preserves the matrix on rejection, and forms supports in a shared entry-scaled
domain; `1e308` diagonal and overflowing-row regressions cover both failures.
Follow-up adds independent support/weighted compensation and exponent-aligned
finite-product recovery. Added a signed cancellation residual at `1e-20`,
positive/negative subnormal product boundaries at `2e-162`, and true final
underflow at `1e-200`. Source-reviewed only; CLion compilation and execution
remain pending.
Weighted confusion prevalence now rejects scalar-output overlap, preserves the
matrix on rejection, and forms supports in a shared entry-scaled domain;
`1e308` diagonal and overflowing-row regressions cover both support failures.
Follow-up adds independent support/weighted compensation and exponent-aligned
finite-product reconstruction. Added signed diagonal coverage for a `1e-20`
positive-support residual, unchanged-output nonpositive-support rejection, and
minimum-subnormal nonfinite propagation. Source-reviewed only; CLion compilation
and execution remain pending.
Micro confusion prevalence now rejects scalar-output overlap, preserves the
matrix on rejection, uses shared scaled aggregates, and avoids class-count
denominator multiplication; a `1e308` diagonal regression covers both fixes.
Micro confusion detection rate now rejects scalar-output overlap, preserves the
matrix on rejection, uses shared scaled trace/total reductions, and avoids
class-count denominator multiplication; a `1e308` regression covers both fixes.
Micro confusion detection prevalence now rejects scalar-output overlap,
preserves the matrix on rejection, uses shared scaled predicted/total reductions,
and avoids class-count denominator multiplication; a `1e308` regression covers it.
Frobenius normalization now uses maximum-magnitude scaling and scaled division,
so finite matrices remain normalizable when their raw norm is unrepresentable.
Matrix row-sum normalization now uses scaled compensated row reductions and
scaled division while retaining whole-matrix preflight atomicity, including
rejection of unrepresentable normalized outputs.
Matrix column-sum normalization now mirrors the same scaled compensated,
finite-output, and whole-matrix atomic contract.
Preserved vector nonzero counting now rejects count-output overlap before its
scan while retaining successful zero output for an empty vector.
Preserved vector zero counting now applies the same complete output-range gate
before scanning while retaining successful zero output for an empty vector.
Preserved vector sparsity now rejects scalar-output overlap before counting and
preserves its output sentinel when rejecting an empty vector.
Preserved vector density now rejects scalar-output overlap before counting and
preserves its output sentinel when rejecting an empty vector.
Preserved vector positive counting now rejects count-output overlap with vector
metadata or complete data storage before scanning.
Preserved vector negative counting now applies the same complete output-range
gate before scanning, including for successful empty-vector calls.
Preserved cosine similarity now rejects scalar-output overlap with either input
object or complete data range before its delegated reductions.
Preserved cosine distance now applies the same two-input output-range gate
before delegated similarity and its final scalar write.
Preserved vector MAE now rejects scalar-output overlap with either input object
or complete data range before its absolute-error reduction. Its reduction now
uses per-difference scaled accumulation to avoid opposite-sign subtraction and
raw-sum overflow when the representable mean remains finite.
Preserved vector MSE now applies the same two-input scalar-output range gate
before finite validation and squared-error reduction. Its per-difference scaled
accumulation avoids overflow without erasing errors beside large equal values.
Preserved vector RMSE now applies its own two-input output-range gate before
its direct scaled root-mean-square reduction and final scalar write.
Preserved one-hot class-index extraction now rejects index-output overlap with
the vector object or complete data storage before semantic validation.
Preserved strict-above counting now rejects count-output overlap with vector
metadata or complete data storage before threshold scanning.
Preserved strict-below counting now applies the same complete count-output
range gate before threshold scanning and successful-empty output.
Preserved strict-above fraction now rejects scalar-output overlap before its
empty gate, delegated count, and final ratio write.
Preserved strict-below fraction now applies the same scalar-output range gate
before its empty check, delegated count, and final ratio write.
Preserved tolerance-based equality counting now rejects overlapping count
outputs and NaN tolerance while preserving output on validation failure.
Preserved vector tolerance equality now rejects NaN tolerance through an
ordered nonnegative check before comparing vector elements.
Preserved sum-to-one tolerance validation now rejects NaN before finite-vector
validation and delegated summation.
Preserved probability-distribution validation now rejects NaN tolerance before
its nonempty, finite, nonnegative, and sum-to-one checks.
Preserved tolerance containment now rejects NaN tolerance before target/vector
finiteness validation and element scanning.
Preserved exact first-index lookup now rejects index-output overlap before its
empty gate and scan, preserving output on missing and empty rejection.
Preserved tolerant first-index lookup now rejects index-output overlap and NaN
tolerance while preserving output on all rejection paths.
Preserved exact-value counting now rejects count-output overlap with vector
metadata or complete data storage before scanning.
Preserved exact last-index lookup now rejects index-output overlap before its
empty gate and reverse scan, preserving output on missing and empty rejection.
Preserved tolerant last-index lookup now rejects index-output overlap and NaN
tolerance while preserving output on all rejection paths.
Preserved NaN counting now rejects count-output overlap with vector metadata or
complete data storage while retaining successful empty counting.
Preserved infinity counting now applies the same complete count-output range
gate while retaining classification of both infinity signs.
Preserved nonfinite counting now rejects count-output overlap while retaining
mixed NaN/infinity classification and successful-empty behavior.
Preserved squared L2 norm now rejects scalar-output overlap before accumulation
and has direct normal, overlap, and successful-empty contract coverage.
Preserved L2 norm now applies its own scalar-output range gate before delegated
squared norm and has direct normal, overlap, and empty coverage.
Preserved squared L2 distance now rejects scalar-output overlap with either
input and has direct normal, four-range, and successful-empty coverage.
Preserved L2 distance now applies its own two-input output-range gate before
delegated squared distance and has direct complete contract coverage.
Preserved vector element reads now reject scalar-output overlap with metadata
or complete data storage and preserve output on out-of-range rejection.
L2 norm now uses iterative `hypot` accumulation to avoid intermediate square
overflow when the representable mathematical norm is finite.
In-place L2 normalization now uses maximum-magnitude scaling so finite vectors
remain normalizable when their raw norm would overflow, while zero and
non-finite rejection still occurs before mutation.
Cosine similarity now scales both finite inputs before dot/norm accumulation,
avoiding `Inf / Inf` and tiny-value underflow artifacts.
L2 distance now uses iterative `hypot` over component differences, avoiding
intermediate square overflow when the representable distance is finite.
RMSE now uses per-difference scaled square accumulation, avoiding subtraction
and square-sum overflow without erasing small errors beside equal large values.
Out-of-place tensor primitives detect full byte-range overlap, including
shifted caller-provided views rather than only identical base pointers.
LayerNorm applies full-range overlap checks across tensor views and all raw
feature-vector buffers in both forward and backward paths.
LayerNorm forward also rejects non-finite intermediate statistics and affine
results outside finite `f32` range before modifying its destination.
LayerNorm backward preflights its row intermediates and all `dx`, `dgamma`, and
`dbeta` results, preserving all three destinations on numeric failure.
Model forward/backward now enforce the zero-copy `x_concat == embed_out.data`
activation invariant instead of accepting unrelated shape-compatible storage.
Model backward now stages logits, loss, and all five gradient groups, committing
them together only after the complete backward calculation succeeds.
Causal attention validates every unmasked scaled score before converting it to
`f32`, so numeric overflow cannot masquerade as an intentional softmax mask.
Attention backward stages all three gradients privately and commits them only
after every operation succeeds, preserving caller outputs on late failure.
Softmax backward validates finite `[0,1]` probabilities and normalized rows,
then preflights all gradient results before modifying `dx`.
Bias addition/reduction reject overlapping tensor/vector storage and non-finite
inputs before modifying their destinations. Bias addition preflights every
proposed result, and bias reduction rejects any column sum outside finite `f32`
range, before writing any destination element.
AXPY and scale reject non-finite operands before mutation; AXPY also rejects
destructive partial overlap while retaining exact self-alias support.
Multinomial sampling validates distributions before consuming RNG state and
cannot select a zero-mass trailing class through its rounding fallback.
Unit-interval RNG output now excludes 1.0 exactly, preserving the high-exclusive
contract used by initialization and multinomial sampling.
Uniform `f32` initialization preserves that high-exclusive contract after
float conversion, including extreme finite bounds whose top sample rounds up,
and rejects destination/RNG overlap before the first draw.
Malformed RNG objects, including the absorbing zero state, are rejected without
modifying RNG consumers' output buffers.
Initial-seed retrieval rejects an output pointer into the RNG object, preserving
live sequence state on invalid aliasing.
Raw `u32` generation rejects RNG/output overlap before advancing the sequence,
preserving both current state and deterministic seed metadata.
Unit-interval `f64` generation performs the same preflight before its raw draw,
so an invalid wider output alias consumes no RNG state.
Bulk `u32` generation rejects output-size overflow and any output/RNG overlap
before consuming state or modifying caller storage.
Embedding gather/scatter reject non-finite tables or gradients before any
destination write or accumulation. Scatter-add also aggregates repeated-index
updates in double precision and rejects an out-of-range final table value
before committing any update.
Embedding gather rejects full output/index byte-range overlap, including
shifted aliases that could corrupt later lookup indices.
Embedding scatter rejects gradient-table/index overlap before preflight while
retaining safe overlap between read-only incoming gradients and indices.
Matrix multiplication rejects non-finite operands and out-of-range dot products
before modifying its output.
Dataset batch sampling uses rejection sampling rather than biased raw modulo,
with a deterministic test that exercises the rejected remainder region.
Dataset sampling rejects size overflow and overlapping token/context/target
storage before consuming RNG state or writing a batch. Its range gate also
covers dataset metadata, RNG state, and batch metadata pairwise.
Dataset loading rejects destination-metadata/path-string overlap before its
empty-state write, leaving both ranges unchanged on invalid aliasing.
Dataset split selection accepts only canonical train/validation flags (`1` or
`0`) and rejects corrupted values before RNG consumption.
SGD is transactional across every parameter group and rejects finite-input
updates whose results would overflow `f32`; AXPY and scale do the same locally.
Adam preflights all prospective moments and parameter values, preserving its
step, optimizer state, and model atomically on numeric overflow.
Optimizer updates reject any overlap among model, gradient, and Adam moment
buffers before numeric preflight or mutation.
Model backward validates pairwise-disjoint parameter, activation, gradient,
and loss storage before staging work, preserving its atomic multi-output
commit when callers present forged shape-valid aliases.
Model forward stages and atomically commits all activation buffers, with
pairwise range validation across parameters, context, and activation storage.
Model initialization rejects destination-model/RNG object overlap before either
object is modified.
Activation, gradient, and Adam-state allocation reject
destination/source-model object overlap before emptying the destination,
preserving the valid source model on failure.
Cross-entropy loss and fused backward reject output overlap with their
probability and target inputs, including shifted raw-buffer aliases.
Both operations require every probability row to sum to one within the same
`1e-4` tolerance used by sampling and generic softmax backward.
Multinomial sampling rejects overlap among probability storage, RNG state,
and its output index before validation or RNG consumption.

Implemented closure work awaiting runtime verification:

- Add a transformer-foundation test entry that reports its own real status.
- Add a `TR1 COMPLETION GATE` derived from that status; do not print decorative
  unconditional PASS lines.
- Record memory-allocation failure behavior for the attention scratch buffers.

Required verification:

- LayerNorm known-answer and constant-row finite-output tests.
- LayerNorm forward/backward invalid-argument coverage.
- LayerNorm numerical gradient checks for input, gamma, and beta.
- Softmax-Jacobian-vector known-answer and shape-rejection tests.
- Attention known-answer and strict future-token isolation tests.
- Attention forward/backward invalid-shape coverage.
- Numerical gradient checks for Q, K, and V.
- Fault injections for the causal boundary, softmax correction term,
  LayerNorm correction terms, and the transpose in `dK`.
- Full baseline regression gate.

Exit criteria:

- Every listed primitive has its required direct evidence.
- `TR1 FINAL RESULT: PASS` is printed from real test status.
- No `ml_transformer` model code has been started inside this milestone.

Current state: TR1 is complete and verified. Implementation (primitives,
dedicated suite wiring, finite-epsilon and alias validation hardening for
LayerNorm and causal attention, double-precision LayerNorm gradient
reductions, dependency-aware failure reporting, and the formal TR1 gate) and
verification are both done:

- Implementation: present in source, as above.
- Verification: a fresh clean-room CMake+Ninja configure/build (separate
  build directory, zero warnings under `-Wall -Wextra -Wpedantic -Werror`
  across all 43 build targets) produced `engine_smoke`, which was run to
  confirm 20/20 startup suites passed, 0 failed, `MS1`-`MS7 FINAL RESULT:
  PASS`, and `TR1 FINAL RESULT: PASS` (exit code 0). `dataset_close_failure`
  and `review_regressions` were also run directly and both passed. One
  targeted causal-mask fault injection (relaxing
  `compute_causal_attention_weights`'s mask condition from `j > i` to
  `j > i + 1`) was then performed: the rebuilt `engine_smoke` exited nonzero
  with `TR1 FINAL RESULT: FAIL` and `Startup tests failed: 1`, confirming
  the gate actually detects a broken causal boundary rather than passing
  vacuously. The fault was reverted and a second clean-room configure/build/
  run confirmed the passing state above was restored byte-for-byte (same
  zero-warning build, same 20/20 and `TR1 FINAL RESULT: PASS`).
- Approval/release: implementation and verification evidence is recorded
  here per section 10's separation of implementation, verification,
  approval, and release reporting; TR0 is already PASS (see table above), so
  TR2 may now begin.

### TR2 - Architecture configuration and dispatch boundary

Objective: introduce architecture selection without changing existing default
behavior.

Deliverables, implemented and verified one at a time:

1. `ml_cli_arch` enum with `ML_CLI_ARCH_MLP` and
   `ML_CLI_ARCH_TRANSFORMER`.
2. `arch` field in `ml_cli_config`, defaulting to MLP.
3. `--arch mlp|transformer` parsing in train and infer modes.
4. Transformer shape fields with explicit names and bounds: initial proposal
   `n_layers`, `d_model`, `d_ff`, and `max_seq_len`; `n_heads` remains fixed at
   1 until TR10.
5. Dispatch boundary in the runner that calls MLP or transformer orchestration
   without casting one model type to the other.

Required verification:

- Omitted `--arch` is byte-for-byte equivalent to the current MLP default.
- Unknown architecture and invalid/overflowing dimensions exit nonzero.
- Transformer selection before its train/infer implementation returns a clear
  nonzero `NOT IMPLEMENTED` result rather than falling through to MLP.
- Help and printed configuration accurately expose applicable options.
- Full baseline regression gate.

Exit criterion: architecture selection is explicit and safe, but no transformer
model allocation is required yet.

Current state: TR2 is complete and verified.

- Implementation: all five deliverables landed in source --
  `ml_cli_arch` (`ML_CLI_ARCH_MLP`/`ML_CLI_ARCH_TRANSFORMER`, `ml_cli.h`);
  `arch` field on `ml_cli_config`, defaulting to MLP; `--arch mlp|transformer`
  parsed as a genuinely common option (both train and infer, ahead of the
  train-only gate in `ml_cli_parse_common_option`); `n_layers`/`d_model`/
  `d_ff`/`max_seq_len` fields with `--n_layers`/`--d_model`/`--d_ff`/
  `--max_seq_len` flags (train-only, minimum 1, same validation convention as
  `--ctx`/`--d_embed`/`--h_dim`; `n_heads` is not CLI-exposed, fixed at 1
  until TR10 per the roadmap); and a dispatch boundary in
  `tools/runner/main.c` (`report_transformer_not_implemented`, called from
  `run_train_mode`/`run_infer_mode` before any MLP-specific work when
  `cfg->arch == ML_CLI_ARCH_TRANSFORMER`) that returns a dedicated
  `NOT IMPLEMENTED` result (exit code 1) instead of casting or falling
  through to the MLP pipeline. `ml_cli_print_usage` and `ml_cli_print_config`
  were updated to expose the new options/fields.
- Verification: five new `ml_cli` tests (`arch default is mlp`,
  `arch parses transformer in train and infer`, `arch rejects unknown value`,
  `transformer shape fields reject invalid`, `arch to string`) plus manual
  end-to-end CLI verification (`--help` output, `train --arch transformer`,
  `infer --arch transformer`, `train --arch bogus`) confirming the exact
  behaviors above. A fresh clean-room CMake+Ninja configure/build (separate
  build directory, zero warnings across all 43 targets) produced
  `engine_smoke`/`engine_runner`; `engine_smoke` confirmed 20/20 startup
  suites passed, 0 failed, `MS1`-`MS7`/`TR1 FINAL RESULT: PASS` (exit 0);
  `dataset_close_failure` and `review_regressions` both passed; the manual
  `engine_runner` checks above were repeated against that same clean build
  and matched. One targeted fault injection (the unknown-`--arch` branch in
  `ml_cli_parse_common_option` silently defaulted to MLP instead of
  rejecting) was performed against `engine_smoke`: it exited nonzero with
  `ml_cli arch rejects unknown value summary: FAIL` and
  `Startup tests failed: 1`, confirming the new test actually detects a
  broken rejection rather than passing vacuously. The fault was reverted and
  the full suite confirmed passing again before the clean-room rebuild above.
- Approval/release: implementation and verification evidence recorded here;
  TR3 (transformer parameter lifecycle) may now begin.

### TR3-A - Transformer parameter lifecycle (verified component)

Objective: define, allocate, initialize, validate, and free transformer
parameters without performing a forward pass.

Required parameter groups:

- token embedding: `(256, d_model)`
- learned positional embedding: `(max_seq_len, d_model)`
- per-block LayerNorm gamma/beta pairs
- per-block bias-free Q, K, V, and attention-output projections
- per-block feedforward input/output matrices and biases
- final LayerNorm gamma/beta
- untied vocabulary output projection and bias

Deliverables, one function at a time:

1. `ml_transformer_set_empty`
2. overflow-safe parameter-count and byte-size calculation
3. `ml_transformer_init`
4. `ml_transformer_is_valid`
5. `ml_transformer_free`

Contracts:

- Partial allocation failure releases everything and returns the valid empty
  state.
- Free is idempotent.
- Initialization is deterministic for a fixed seed and configuration.
- All size products are checked before multiplication or allocation.
- Initialization scales are documented per parameter class.

Exit criteria:

- Exact-shape tests cover every parameter group.
- Deterministic initialization and non-degenerate-weight tests pass.
- Invalid dimensions, overflow, NULL arguments, partial allocation, validity
  corruption, and double-free tests pass.
- Parameter count and expected memory footprint are printed or queryable.
- Full baseline regression gate and `TR3 FINAL RESULT: PASS`.

Historical TR3-A closure state: TR3-A was a verified component and did not by
itself constitute overall TR3 completion. The expanded TR3 subsequently reached
`READY FOR REVIEW` and was owner-approved on 2026-10-22 for the documented
CPU/reference scope; Release remains unset.

- Implementation: `engine/include/ml_transformer.h` and
  `engine/src/ml_transformer.c` (added to `tepegoz_engine`) provide, in the
  required order, `ml_transformer_set_empty`; the overflow-safe
  `ml_transformer_config_param_count`/`_param_bytes` and the model-level
  `ml_transformer_param_count`/`_param_bytes`; `ml_transformer_init` (with
  `ml_transformer_init_with_allocator`, an allocation-hook entry point used for
  failure injection); `ml_transformer_is_valid`; and `ml_transformer_free`. The
  four attention matrices are bias-free (the struct has no field for a bias).
  Per-class initialization scales, RNG draw order, the ownership rule and the
  failure contract are recorded in `ARCHITECTURE.md`. Nothing is wired into the
  At this TR3-A-only checkpoint, `--arch transformer` still reported
  `NOT IMPLEMENTED` and exited 1. One
  ordering note: `ml_transformer_free` had to exist for init's failure path, so
  its code landed during function 3; its dedicated tests and fault injection
  were still done as function 5.
- Verification (clean scratch build, `C:\tepegoz-build\tr3-final2`): zero
  warnings across all 45 build steps under `-Wall -Wextra -Wpedantic -Werror`;
  `engine_smoke` exit 0 with 21 startup suites run, 21 passed, 0 failed;
  `MS1`-`MS7` and `TR1 FINAL RESULT: PASS` unchanged; `TR3 FINAL RESULT: PASS`
  printed by the gate from the real suite status (it printed `FAIL` in every
  fault-injection run that ran to completion; one run crashed the process
  first); `ctest` 3/3 (TR3 runs inside `engine_smoke`, so no
  new ctest entry). The suite `engine/src/ml_transformer_test.c` has 27 cases
  (24 from the implementation, 2 added by the independent review and 1 added by
  the closure run, both below):
  exact shape of every group for all six configurations (group element counts
  sum to the exact count, so no hidden bias can exist), parameter count against
  both hand-computed values and the closed formula for the six configurations
  (792, 1358, 2800, 7016, 15424 and 69056 parameters; 4 bytes each), bitwise
  determinism by `memcmp` and seed sensitivity, non-degeneracy, invalid
  dimension, overflow (count and byte size), NULL and allocator rejection with
  zero allocation attempts, injected allocation failure at every allocation
  index of two configurations, 32 single-fault validity corruptions (wrong
  count, shape, NULL, aliasing, NaN/Inf), and idempotent free. Eleven
  fault injections, at least one per function, each failed the intended test
  and was reverted; see `TR3_EXECUTION_PLAN.md` for the defect, failing test and
  revert evidence of each. `engine_runner train` and `infer` without `--arch`
  produce stdout and a checkpoint byte-identical to the pre-TR3 runner.
- Independent review (2026-10-06, not an approval): 32 mutants were run against
  the suite; the survivors (swapped draw order, an init scale 30% too small, and
  an `is_valid` check ordering that is only observable as an out-of-bounds read)
  led to two added tests, `init-matches-documented-draw-order` and
  `is-valid-does-not-read-past-blocks-array` (the latter is Windows-only; other
  platforms compile a stub). Cross-process and Debug-versus-Release determinism
  were confirmed. The full review record is `TR3_REVIEW_REPORT.md`; the plan's
  "Independent review" and "Closure" sections summarize it.
- Closure of the review's open items (2026-10-06, not an approval): a UBSan
  trap-mode build of all targets (`-fsanitize=undefined
  -fsanitize-undefined-trap-on-error`) first trapped (SIGILL) at a real signed
  overflow in `ml_timer_test.c:12`, in test code and not in TR3; it was fixed
  test-only and the rebuilt suite runs to exit 0 under UBSan (21/21, TR1 and TR3
  PASS). The review's two survivors M20/M21 were wrongly described as
  unreachable; the closure added the test
  `count-and-bytes-at-exact-size-boundaries`, which kills both (M19 stays
  alive, equivalent). The report also records that five mutants (M22, M24, M28,
  M29, M30) have no saved log.
- Not verified: AddressSanitizer (the CLion MinGW toolchain has no ASan runtime,
  and the non-trap UBSan mode cannot link: `-lubsan` is missing, so UBSan
  evidence is trap-mode only and covers only executed paths); MSVC
  (`cl.exe` from Visual Studio 18 BuildTools starts, but the Windows SDK headers
  are missing, so nothing compiles); Linux, macOS and clang (no WSL installed);
  the Windows-only guard-page test has no non-Windows equivalent (a stub runs
  there); `size_t` narrower than 64 bits (two overflow sub-cases and the new
  boundary test are compiled out there); configurations large enough to
  exhaust memory (they fail with `ML_STATUS_ERROR` from the allocator but were
  not exercised); multithreaded use.
- Approval/release at that historical checkpoint: not set. The former TR4-TR9
  sequence has since been absorbed into expanded TR3-A through TR3-I.

The retired labels have no independent status, approval, or dependency role.
Their exact ownership mapping is:

| Retired label | Scope now owned by |
| --- | --- |
| TR4 - transformer workspace/block/model forward | TR3-B, TR3-C, TR3-D |
| TR5 - complete backward propagation | TR3-E |
| TR6 - optimizer and training integration | TR3-F |
| TR7 - checkpoint and deterministic resume | TR3-G |
| TR8 - autoregressive inference | TR3-H |
| TR9 - end-to-end acceptance and evidence | TR3-I |

Accordingly, SCALE-0 no longer depends on a nonexistent future "TR9
profiling" milestone. Its live dependency is verified TR11 plus the explicit
product/hardware/cost inputs listed in SCALE-0.

### TR3-B/TR3-C - Workspace lifecycle and one transformer block forward

Objective: prove the smallest complete pre-norm residual block before stacking
layers or adding end-to-end language-model output.

Implementation order:

1. activation/workspace empty state
2. workspace size calculation
3. workspace allocation/free/validity
4. Q projection
5. K projection
6. V projection
7. single-sequence causal attention call
8. attention output projection
9. first residual addition
10. feedforward expansion, activation, and projection
11. second residual addition
12. `ml_transformer_block_forward`

Required verification:

- Each intermediate tensor has an asserted shape.
- Batch handling loops over independent sequences without cross-batch leakage.
- Position `i` is invariant to changes at positions greater than `i`.
- Zeroed sublayer projections reduce the block to the identity through the
  residual path.
- Reusing a workspace does not retain stale activations.
- Known-answer tiny block and invalid-shape tests pass.
- Full baseline regression gate and `TR3-B/TR3-C COMPONENT RESULT: PASS`.

Out of scope: backward propagation, multiple heads, and multiple blocks.

### TR3-D - Complete transformer forward pass

Objective: turn token sequences into next-token logits with one or more
single-head blocks.

Implementation order:

1. token embedding lookup
2. position embedding addition
3. block iteration
4. final LayerNorm
5. vocabulary projection
6. batch forward API

Required verification:

- Input shape is `(batch, seq_len)` with `1 <= seq_len <= max_seq_len`.
- Output shape is `(batch * seq_len, 256)` or an equivalently explicit shape
  contract; no caller must infer the layout.
- Identical tokens at different positions can produce different states because
  positional embeddings are active.
- Causal invariance holds at the complete-model output.
- Fixed seed, parameters, and input produce identical logits.
- All logits are finite for valid bounded test inputs.
- Full baseline regression gate and `TR3-D COMPONENT RESULT: PASS`.

### TR3-E - Transformer backward pass

Objective: compute fresh gradients for every transformer parameter and prove
their correctness.

Implementation order mirrors the reverse forward graph and must proceed one
function at a time: output projection, final LayerNorm, each block's second
residual/feedforward path, first residual/attention path, positional embedding,
and token embedding scatter-add.

Required verification:

- Gradient container lifecycle mirrors the model lifecycle.
- Every backward call produces fresh gradients unless accumulation is
  explicitly named in its contract.
- Central finite-difference checks cover representative entries from every
  parameter group and the input path where applicable.
- Repeated byte tokens accumulate embedding gradients correctly.
- Residual branches contribute both gradient paths.
- Causal masking also holds in gradients: forbidden future connections receive
  no contribution.
- Intentional removal of each major gradient branch is detected.
- Full baseline regression gate and `TR3-E COMPONENT RESULT: PASS`.

### TR3-F - Optimizer and training integration

Objective: train the transformer through the real runner while leaving the MLP
training path unchanged.

Deliverables:

- Transformer training context with independently owned train and evaluation
  RNG streams.
- SGD support for correctness comparison.
- Adam or AdamW state covering every transformer parameter.
- Gradient clipping by global norm with finite-value rejection.
- Learning-rate warmup and decay policy with a deterministic step definition.
- Validation loss that never updates model or optimizer state.
- Periodic reporting and checkpoint requests through architecture-specific
  dispatch.

Required verification:

- One batch can be intentionally overfit to near-zero loss.
- A repeating-pattern corpus shows measurable loss reduction.
- Changing evaluation cadence does not change final parameters.
- Evaluation leaves optimizer moments, RNG ownership, and parameters unchanged.
- Skipping an update, clipping the wrong quantity, or selecting the wrong
  optimizer branch is detected by fault injection.
- CLI failures exit nonzero and identify the failing stage.
- Full baseline regression gate and `TR3-F COMPONENT RESULT: PASS`.

### TR3-G - Transformer checkpoint and deterministic resume

Objective: serialize enough state to reproduce continued training, not merely
reload weights for inference.

Checkpoint requirements:

- Transformer-specific magic and version, distinct from `TEZ1`.
- Architecture and every shape field stored explicitly.
- Parameter count/section lengths validated before allocation.
- Model parameters, optimizer type and state, completed training step, and all
  RNG streams required for deterministic continuation.
- Temporary-file write, flush/close checks, and atomic destination replacement.
- Truncation, trailing-data policy, non-finite values, wrong architecture,
  unsupported version, and checksum/integrity failure are rejected.

Required verification:

- Save/load round trip is exact.
- Interrupted run plus resume produces the same parameters and optimizer state
  as an uninterrupted run over the same batches.
- Failed save preserves the previous valid checkpoint.
- MLP and transformer loaders reject each other's files clearly.
- Full baseline regression gate and `TR3-G COMPONENT RESULT: PASS`.

### TR3-H - Transformer inference

Objective: expose deterministic and stochastic autoregressive generation from
a transformer checkpoint.

Deliverables:

- Prompt encoding under the active tokenizer contract.
- Prefill forward pass.
- Autoregressive decode loop.
- Temperature and top-k support with finite/range validation.
- Caller-owned output buffer and unambiguous produced-length contract.
- Initial correctness implementation may recompute the full window; KV caching
  is required before performance completion.
- KV cache with explicit layer/head/position shapes and reset semantics.

Required verification:

- `topk=1` matches greedy argmax behavior.
- Fixed checkpoint, prompt, seed, and sampling configuration are deterministic.
- Cached and uncached decoding produce equivalent logits within a stated
  tolerance and identical greedy tokens.
- Context limit, empty prompt policy, missing/corrupt checkpoint, invalid
  sampling values, and output-capacity failures exit nonzero.
- A transformer trained on a structured tiny corpus generates a statistically
  meaningful continuation rather than merely echoing the prompt.
- Full baseline regression gate and `TR3-H COMPONENT RESULT: PASS`.

### TR10 - Multi-layer and multi-head capability

Objective: move from the correctness reference model to a practically scalable
transformer topology.

Current status: **PASS**. The owner approved TR10 on 2026-11-13 based on commit
`c1b0d8b5483d346c0e2b92881e659959a7310bcd` and GitHub Actions run
<https://github.com/ER404NF/tepegoz/actions/runs/43278232056>, which passed all
ten supported jobs. Implementation and verification were completed at commit
`a9627c5791e327de1db743d58dd7de14b105a538`: GitHub Actions run
<https://github.com/ER404NF/tepegoz/actions/runs/43273565727> (attempt 2) passed all ten
Linux GCC/Clang, macOS Clang, Windows MSVC, Windows MinGW and complete
ASan+LSan+UBSan matrix jobs. Fresh local strict-warning Debug and Release builds
and their complete CTest suites also pass; the aggregate smoke gate reports
`TR10 FINAL RESULT: PASS`. See `TR10_APPROVAL_EVIDENCE_2026-11-13.md`.

| TR10 status dimension | State |
| --- | --- |
| Implementation | COMPLETE |
| Verification | COMPLETE |
| Approval | APPROVED |
| Release | UNSET |

`n_heads` is CLI-configurable, requires exact `d_model % n_heads == 0`, and has
a failure-preserving `d_head` query. Q/K/V/O storage remains packed
`d_model x d_model`, so changing the number of heads does not change parameter
count and each head owns a disjoint output-column slice. Split/merge,
forward/backward, optimizer traversal, checkpoint v3, authenticated v2 one-head
migration, exact resume, and incremental KV-cache execution are implemented and
covered by focused local tests. The cache uses learned absolute positions;
rollover therefore invalidates and prefills rather than retaining position-stale
K/V. The same audit also fixed workspace shapes whose
`batch_size * sequence_length` exceeded the `int` row range; those shapes are
now rejected before allocation or signed multiplication.

Deliverables:

- Configurable `n_layers` and `n_heads` with `d_model % n_heads == 0`.
- Head split/merge operations with exact layout contracts.
- Per-head causal attention and output projection.
- Per-layer KV-cache state with an explicit invalidation/ownership contract;
  cached one-token decoding must match full-context TR3-H logits within the
  approved tolerance before it may replace the reference path.
- Deliberate position strategy decision: retain learned positions or migrate to
  RoPE with versioned-checkpoint incompatibility handled explicitly.
- Configurable activation choice only if justified by measured evidence.

Exit criteria:

- One-head configuration reproduces the TR3-H reference path.
- Multiple heads are causally isolated and numerically gradient-checked.
- Increasing layer count changes parameter count and memory estimates exactly as
  predicted.
- Deep tiny models can overfit a controlled dataset without NaN/Inf.
- `TR10 FINAL RESULT: PASS`.

### TR11 - Tokenizer and production data pipeline

Objective: replace ad hoc raw-file training with a reproducible, measurable data
contract suitable for larger experiments.

Current status: **PASS**. Independent-review closure is complete at
commit `8b9ef257bae02dfc5a5e6537d107ef4f900bd044`; hosted run
<https://github.com/ER404NF/tepegoz/actions/runs/43926368493> passed all ten
supported jobs. The owner approved the documented TR11 reference scope on
2026-11-18 based on current verified commit
`53b0cffef62c11ae757f5a6339e7f4ca73a0e876` and hosted run
<https://github.com/ER404NF/tepegoz/actions/runs/43927558610>. Release remains
unset. No production corpus,
physical power-loss certification, accelerator, distributed, or scale claim is
included. See `TR11_COMPLETION_EVIDENCE_2026-11-15.md` and
`TR11_REVIEW_CLOSURE_2026-11-16.md`.

| TR11 status dimension | State |
| --- | --- |
| Implementation | COMPLETE |
| Verification | COMPLETE |
| Approval | APPROVED |
| Release | UNSET |

First verified bounded step: `ml_tokenizer` defines a canonical allocation-free
byte-tokenizer descriptor (`token_id == byte`, vocabulary 256, no reserved
special/unknown token), deterministic arbitrary-byte encode/decode, and a
fixed-size canonical `TEZK` v1 little-endian descriptor encoding protected by
CRC32C. The focused tokenizer test includes all 256 byte values, malformed
UTF-8 byte sequences, exact known-answer serialization, corruption/truncation/
trailing-data rejection, alias rejection, and failure preservation. Fresh
strict-warning Debug and Release suites pass 9/9. At this first-step boundary,
the descriptor was not yet wired into datasets, checkpoints, or the CLI.

Second verified bounded step: every successfully loaded `top_dataset` now
carries the canonical tokenizer descriptor; the exact-empty dataset carries an
exact-empty descriptor. `top_dataset_is_valid` centralizes split and tokenizer
identity invariants, sampling rejects corrupted identity before RNG/output
mutation, and MLP/transformer checkpoint entry points reject an invalid dataset
identity. At this second-step boundary, checkpoint formats did not yet serialize
the descriptor, so cross-checkpoint identity and migration remained open.

Third verified bounded step: canonical transformer checkpoints are now TEZT v4
and include the exact `TEZK` descriptor under both descriptor and complete-
payload CRC32C integrity checks. Resume compares tokenizer identity before
state replacement. Authenticated v2 migrates to one head plus byte tokenizer;
v3 preserves its head count and migrates to byte tokenizer. Focused tests cover
v4 roundtrip/exact resume, both migrations, malformed descriptors with valid
inner and outer checksums, transactional rejection, and I/O fault injection.
At this third-step boundary, MLP checkpoint tokenizer identity remained open.

Fourth verified bounded step: MLP full-state extension v2 serializes the same
canonical tokenizer descriptor under the outer model-checkpoint CRC. Extension
v1 migrates as byte tokenizer. Restore now validates the full extension and all
Adam values before any state mutation; focused corruption tests prove model-
adjacent optimizer buffers, RNG streams, and progress remain unchanged when a
late non-finite moment or malformed tokenizer is rejected. Manifest and CLI
tokenizer selection remain open.

Fifth verified bounded step: the manifest identity primitive is a strict,
allocation-free streaming SHA-256 implementation, not a checkpoint CRC reused
outside its threat model. Standard known-answer vectors (including one million
`a` bytes), arbitrary chunking equivalence, non-mutating finalization, alias and
length-overflow rejection, and output/context failure preservation are covered.
At this fifth-step boundary, file hashing, manifest serialization, split
assignment, and policy enforcement remained open.

Sixth verified bounded step: binary file hashing streams in fixed memory and
publishes its SHA-256 plus exact byte count only after open, complete read, EOF,
digest finalization, and close succeed. Missing/invalid inputs preserve both
outputs. At this sixth-step boundary, manifest record construction and policy
enforcement remained open.

Seventh verified bounded step: canonical manifest records now bind source,
authorization/license evidence, SHA-256, exact byte count, tokenizer identity,
filter version, and train/validation/test assignment. The audit rejects empty-
byte partitions, duplicate source identifiers, exact duplicates (including
cross-split contamination), and mixed tokenizer/filter identities. Constructors
and structural-audit failures preserve outputs. Serialization, near-duplicate
detection, content-policy filters, token reconciliation, and streaming remain
open.

Eighth verified bounded step: `top_dataset` now represents unsplit, legacy
train/validation, and exact train/validation/test layouts. Three-way
materialization accepts positive integer weights, rejects an overflowing weight
sum, computes floor allocations without `n * weight` overflow or floating-point
rounding, and assigns the exact remainder to test. Partition-selective sampling
cannot cross split boundaries and rejects invalid metadata before RNG/output
mutation; the existing boolean train/validation sampler remains compatible.
Existing MLP and transformer training checkpoints intentionally reject a
three-way context until their persisted split contract is versioned, so no
checkpoint silently reinterprets test bytes as validation. Deterministic
manifest-driven source materialization, serialization, and CLI connection
remain open.

Ninth verified bounded step: every manifest record has a fixed 1388-byte `TEZR`
v1 little-endian encoding. It persists explicit string lengths, SHA-256 and byte
count, the exact `TEZK` tokenizer descriptor, filter/split identity, canonical
zero-padded strings, and a CRC32C over the preceding bytes. Encoding and exact-
length decoding reject aliases and preserve destinations on failure. A whole-
manifest container, canonical record ordering, atomic file publication, and CLI
connection remain open.

Tenth verified bounded step: the `TEZM` v1 whole-manifest container canonicalizes
record order by source identifier, records its count and record-codec size, and
binds the header plus every `TEZR` record with a SHA-256 footer. Serialization is
identical for input permutations that describe the same accepted records.
Decoding verifies exact size, container identity, strict canonical ordering,
every record checksum, consistent tokenizer/filter identity, nonempty three-way
coverage, and absence of exact duplicates before modifying caller storage.
Transactional file publication, manifest-driven materialization, and CLI
connection remain open.

Eleventh verified bounded step: canonical TEZM files now have bounded,
transactional save/load APIs. Saves validate the complete accepted manifest and
checked encoded size before allocation or filesystem mutation, use exclusive
same-directory staging, flush and platform-sync complete bytes, close, then
atomically replace. Pre-replacement open/allocation/partial-write/flush/sync/
close/replace/cleanup failures preserve the prior destination and remove the
owned staging file. Loads enforce the 256 MiB limit and checked file offsets,
read and close before decode, and preserve caller records/count on allocation,
I/O, capacity, corruption, truncation, trailing-data, or noncanonical-order
failure. Fresh strict-warning Debug and Release suites pass 11/11. Physical
power-loss behavior remains uncertified. Manifest-driven materialization and
CLI connection remain open.

Twelfth verified bounded step: a versioned candidate-source policy now streams
and reauthenticates source bytes before publishing any result. Stable reason
codes cover accepted, empty, duplicate source, exact duplicate, formatting-only
near duplicate, held-out contamination, invalid UTF-8, undetermined language,
low quality, fixed unsafe phrases, and email-shaped personal data. Sorting makes
duplicate resolution O(n log n), independent of caller order, with test then
validation then train precedence. Exact reconciliation accounts for every input,
accepted/rejected byte, split token, and reason; allocation and identity-drift
failures preserve all outputs. The conservative v1 filters and normalized-hash
near-duplicate rule have documented false-positive/false-negative limitations.
Fresh strict-warning Debug and Release suites pass 12/12. Shard materialization,
shard reconciliation, checkpoint identity, and CLI connection remain open.

Thirteenth verified bounded step: candidate policy output now builds a
permutation-independent accepted record set that passes the canonical TEZM
manifest gate. A 256 MiB compatibility adapter reauthenticates and streams those
sources into the existing contiguous `top_dataset` layout in train, validation,
test order, with canonical source order inside each split. Complete SHA-256,
byte-count, allocation-failure, identity-drift, and prior-valid output-
preservation tests pass in strict Debug and Release suites (12/12). This bounded
adapter enables current CPU trainers but is explicitly not the outstanding
large-corpus sharded path; deterministic shard publication and shard totals
remain open.

Fourteenth verified bounded step: every accepted source is now one immutable
logical shard, avoiding a second corpus-sized copy while retaining the TEZM as
the transactionally published descriptor. A nonzero seed deterministically
orders shards independently inside train, validation, and test and binds the
seed, split, ordinal, and complete TEZR record into each shard identity. The
reference sampler is uniform over valid within-source next-token windows,
stages RNG/output, streams and reauthenticates the entire selected source, and
never crosses a source boundary. Focused tests cover repeatability, seed
separation, split totals, boundary isolation, plan corruption, source drift,
and every allocation point. The path is bounded in memory but intentionally
O(selected-source bytes) per sample. Training/checkpoint/CLI dataset identity
and the tokenizer comparison remain open.

Fifteenth verified bounded step: `top_dataset` now carries an optional
value-only dataset identity. Legacy raw-file datasets retain an exact-zero
identity. Manifest materialization installs identity v1 containing the TEZM
format version, filter version, and canonical TEZM footer SHA-256 in the same
transaction as tokens, three-way split sizes, and tokenizer. The digest is
computed in bounded memory from the canonical header plus source-sorted TEZR
records and matches serialized TEZM output for input permutations. Focused
tests cover exact digest equivalence, invalid-manifest output preservation,
materialized identity, and prior-dataset preservation. Checkpoint persistence
and resume enforcement remain open.

Sixteenth verified bounded step: the platform-native MLP full-state extension
is now v3. New saves persist the tokenizer, exact validation/test sizes, and
the complete optional dataset identity before optimizer state. Resume compares
those fields before any optimizer, RNG, or progress mutation. Legacy v1/v2
extensions migrate only for two-way raw datasets with absent identity; they do
not silently acquire manifest or test-split semantics. Focused coverage proves
three-way save/restore, identity and split mismatch preservation, exact RNG/
progress restoration, both legacy migrations, malformed tokenizer rejection,
and late-Adam corruption preservation. Transformer checkpoint migration and
CLI manifest selection remain open.

Seventeenth verified bounded step: canonical transformer checkpoints are now
TEZT v5. The authenticated little-endian metadata retains the v4 tokenizer and
adds exact total/train/validation/test sizes plus the complete dataset identity.
Resume compares those fields and the dataset content hash before replacing
model, optimizer, RNG, or progress state. Authenticated v2-v4 training
migrations are limited to the legacy two-way raw dataset with absent identity;
model-only inference remains corpus-independent. Focused tests cover v5
three-way roundtrip, identity and split mismatch preservation, malformed
identity and unreconciled split counts under recomputed CRCs, exact resume,
v2/v3/v4 migration, model-only migration, and I/O fault injection. CLI
manifest selection remains open.

Eighteenth verified bounded step: the real runner now accepts exactly one of
legacy `--data` or canonical `--manifest` for training. Manifest mode loads and
reauthenticates TEZM sources into the explicit three-way dataset used by both
MLP and transformer training; checkpoint resume enforces the persisted dataset
identity. A separate `test --manifest ... --ckpt ...` mode refuses raw data and
missing checkpoints and computes loss only from the TEST partition. Training
evaluation remains VALIDATION-only and inference remains corpus-independent.
The registered cross-platform workflow exercises manifest construction,
train/save/resume/test/infer for both architectures, plus conflicting input,
corrupt manifest, and mismatched-resume rejection. Fresh strict-warning Debug
and Release suites pass all 13 registered tests at this boundary. The tokenizer
comparison and final TR11 aggregate gate remain open.

Nineteenth verified bounded step: the tokenizer decision gate compared byte v1
with evaluation-only `TEZC-pair-v1`, a separately versioned 304-token candidate
with complete byte fallback. Fixed English, multilingual UTF-8, and all-byte
fixtures roundtrip exactly. The candidate reduced token counts by 27.91%,
10.34%, and 1.17% respectively, while its reference encoder was substantially
slower. The bounded fixtures do not establish model-quality or production-
corpus gains sufficient to justify vocabulary governance, normalization,
serialization, and checkpoint migration. The recorded decision is KEEP-BYTE;
the aggregate TR11 gate and final platform verification remain open.

Twentieth verified bounded step: `tr11_gate` executes the preserved TR0-TR10
aggregate plus the focused tokenizer, tokenizer-decision, SHA-256, manifest,
policy/reconciliation/sharding, and real CLI workflow executables. Every line
is derived from the child process result; the gate cannot print
`TR11 FINAL RESULT: PASS` after any component failure. Fresh strict-warning
Debug and Release suites pass 15/15 locally, and a fresh MinGW UBSan trap-mode
suite also passes 15/15. Local ASan/LSan runtimes are unavailable; hosted Linux
sanitizer evidence remains required before verification is complete.

Independent-review closure replaces every manifest pairwise duplicate scan and
canonical-selection scan with a shared deterministic O(n log n) merge index,
including a near-limit 193,397-record structural complexity test. Atomic
replacement is now the documented publication commit point: all pre-commit
failures preserve the previous destination, while post-commit directory
durability uncertainty returns publication success and never implies rollback.
The aggregate gate and CLI workflow no longer use `system()`; direct process
execution covers paths with spaces/metacharacters, nonzero exits, signal
termination, and startup failure. Fresh strict-warning MinGW Debug, Release,
and UBSan trap-mode suites pass 19/19 locally. Hosted run 43926368493 passes all
ten supported jobs, including ASan, LSan, and UBSan.

Decision gate:

- Compare byte-level tokens with a versioned subword tokenizer using compression
  ratio, sequence length, throughput, multilingual coverage, and reversibility.
- Byte-level operation remains supported until evidence justifies migration.

Decision outcome: KEEP-BYTE. See `TR11_TOKENIZER_DECISION_2026-11-15.md` for
the candidate, exact fixtures, measurements, limitations, and reconsideration
criteria.

Pipeline requirements:

- Deterministic train/validation/test partitioning before sampling.
- Dataset manifest with source, license/authorization, hash, size, tokenizer
  version, filtering version, and split assignment.
- Exact duplicate and near-duplicate controls.
- Quality, language, encoding, unsafe-content, and personal-data policies.
- Held-out evaluation contamination checks.
- Streaming/sharding design with deterministic sample order for a fixed seed.

Exit criteria:

- A dataset build is reproducible from its manifest.
- No test/evaluation example appears in training under the defined detection
  policy.
- Token counts and dropped-data reasons reconcile exactly.
- `TR11 FINAL RESULT: PASS`.

## 8. Scale decision and data-center track

### SCALE-0 - Explicit scale architecture decision

This is a mandatory approval gate, not an automatic continuation.

Current status: **PASS (owner-approved; Release unset)**. CPU profiling,
checked memory accounting, retention analysis, architecture options, and the
owner decision request are complete at evidence commit
`35214cae8af93173a0c6c0375a826ebfb6b668fb` and hosted run 44313420561. On
2026-11-18 the owner accepted the bounded CUDA-first ADR and authorized SC1
single-device engineering on the existing RTX 4060 Laptop GPU at USD 0
additional spend. SC1 is IN PROGRESS; SC2-SC4 remain deferred.

| SCALE-0 status dimension | State |
| --- | --- |
| Evidence implementation | COMPLETE |
| Local verification | COMPLETE |
| Architecture decision | ACCEPTED |
| Approval | APPROVED |
| Release | UNSET |

Evidence and decision documents:

- `SCALE0_EXECUTION_PLAN.md`
- `SCALE0_PROFILING_REPORT.md`
- `SCALE0_ARCHITECTURE_OPTIONS.md`
- `SCALE0_OWNER_DECISION_REQUEST.md`

Required inputs:

- TR3-H profiler results broken down by matmul, attention, normalization,
  activation, optimizer, data loading, checkpointing, and sampling.
- Peak memory and bytes-per-parameter accounting for training and inference.
- Target model sizes, context lengths, token budgets, wall-clock budgets,
  reliability target, hardware target, and cost envelope.
- Measured estimate showing which current C11 CPU components can be retained.
- Decision on permitted accelerator APIs, vendor libraries, custom kernels,
  distributed communication library, mixed-precision formats, and build targets.

Exit criterion: satisfied by the recorded owner answers and accepted
architecture decision. This authorizes SC1 engineering only; it does not prove
accelerator execution, approve SC1, set Release, authorize spending or toolkit
installation, or authorize SC2-SC4.

### SC1 - Accelerator backend

Current status: **IN PROGRESS**. Work remains limited to a CPU-build-safe C
ABI, mock/fault-injection coverage, and bounded physical single-device CUDA
bring-up. No silent CPU fallback is permitted.

First verified bounded step: the CPU-only-default `ml_backend` C ABI now
provides explicit CPU/CUDA/mock enumeration and selection, identity and FP32/
FP16/BF16 capability queries, overflow-checked buffer sizing, owned allocation/
free, bounds-checked H2D/D2H copies, explicit synchronization, status mapping,
and deterministic allocation/copy/synchronization faults. Failed CUDA requests
and failed D2H operations preserve outputs; CUDA never falls back to CPU.
Fresh strict-warning local CPU-only Debug and Release suites pass 24/24.

The next bounded step repaired Visual Studio Build Tools 2026, installed the
Windows 11 10.0.26100 SDK and a minimal verified CUDA 13.4.3 development
toolchain, and added the isolated optional CUDA adapter plus row-major FP32
GEMM. On the RTX 4060 Laptop GPU, physical Debug and Release suites pass 24/24,
including capability 8.9 identity, an exact 257-byte device-copy roundtrip,
impossible-allocation cleanup, and a cuBLASLt 2x3 by 3x2 known answer matching
the CPU oracle under absolute/relative `1e-5` bounds. CUDA is still opt-in and
the CPU-only build has no Toolkit dependency. Compute Sanitizer reported zero
leaked bytes but its WDDM debugger interface was not enabled, so clean memcheck
evidence remains open. This evidence does not complete or approve SC1. See
`SC1_EXECUTION_PLAN.md`, `SC1_ENVIRONMENT_REPORT.md`, and
`SC1_BACKEND_ABI.md`.

Phase 4 is now **IN PROGRESS**. Its verified bounded slices provide
backend-neutral byte embedding gather/scatter-add, row-wise FP32 LayerNorm,
head-major multi-head causal attention forward/backward, and checked residual
addition for forward and backward accumulation, plus ReLU forward/backward.
CPU/mock known answers and adverse ownership/shape/complete-and-partial-alias/
numeric/fault cases pass,
and physical CUDA results match the CPU oracle within absolute `2e-5` plus
relative `2e-5`. Multi-output backward operations use packed transactional
buffers; attention tests prove per-head causal isolation and exact masked
gradient behavior. Residual tests prove input-input alias support, output
overlap rejection, finite-sum enforcement, tail preservation, late-allocation
cleanup, injected execution failure, and immediate reuse. Fresh MSVC and local
GCC CPU-only Debug/Release suites pass 24/24; physical CUDA Debug/Release suites
pass 26/26. ReLU coverage includes signed zero, the zero-derivative convention,
input-input aliasing in backward, complete and partial output-overlap rejection,
non-finite inputs, late allocation failure, output/tail preservation, and reuse.
CUDA-enabled CTest scopes its runtime DLL path so clean-shell execution needs
no manual Toolkit `PATH` edit. Compute Sanitizer still cannot
instrument because the required WDDM debugger-interface registry key is absent;
zero reported allocations are not clean memcheck evidence. These slices do not
complete Phase 4 or SC1: MLP forward/backward composition, optimizer
conformance, and complete FP32 model integration remain, followed by mixed
precision and end-to-end evidence.

The MLP dependency audit also repaired an inherited GEMM contract defect before
composition: CPU GEMM previously wrote directly to the destination, and CPU/
CUDA did not reject non-finite inputs or results. Both paths now stage output,
enforce finite FP32 boundaries, preserve oversized tails on every tested
failure, clean late CUDA allocation/library state, and support immediate reuse.
Checked row-wise bias addition is also verified on CPU/mock and physical CUDA
as the next MLP prerequisite, including broadcast known answers, finite-result
enforcement, overlap rejection, fault preservation, and immediate reuse.

- Device abstraction does not leak into model correctness APIs.
- CPU reference path remains the numerical oracle.
- Accelerated matmul, attention, normalization, optimizer and embedding kernels.
- Mixed-precision policy with FP32 accumulation where required.
- CPU-versus-device conformance tolerances and deterministic test mode.
- Throughput, latency, utilization and peak-memory benchmarks.

### SC2 - Distributed training and recovery

- Chosen data/tensor/pipeline parallel strategy justified by model and hardware.
- Collective operations and gradient synchronization validated numerically.
- Distributed sampler guarantees global non-duplication and deterministic epoch
  semantics where promised.
- Sharded checkpoints, manifest integrity, atomic publication and restart after
  worker loss.
- Multi-node soak tests and failure injection for worker, storage and network
  interruption.

### SC3 - Controlled pretraining and scaling laws

- Begin with small pilot sizes; do not jump directly to the largest affordable
  run.
- Pre-register token budget, model size, optimizer schedule and stop conditions.
- Track training/validation loss, gradient/activation norms, throughput,
  hardware failures and data-quality events.
- Use multiple scales to estimate compute/data balance before the production
  run.
- Preserve immutable configs, code/build identity, dataset manifest and
  checkpoints for every accepted experiment.

### SC4 - Post-training, evaluation and safety

- Instruction-tuning data contract and held-out evaluation sets.
- Capability evaluations across language, knowledge, code, reasoning, long
  context and robustness.
- Safety evaluations, adversarial testing, privacy/memorization checks and
  misuse analysis.
- Preference/post-training method chosen from measured requirements, not assumed
  to emerge from pretraining.
- Model card, limitations, release criteria and rollback path.

Passing SC4 would demonstrate a controlled language-model program. It would not
by itself justify a claim of equivalence to Claude, GPT, or another proprietary
frontier model; such a claim requires direct, current, independently credible
comparative evidence.

## 9. Cross-cutting acceptance requirements

These requirements apply to every new milestone:

### Correctness and numeric safety

- Validate NULL arguments, dimensions, shape relationships, finite inputs where
  required, and every multiplication used for sizes.
- Define whether outputs are overwritten, accumulated, or unchanged on failure.
- No NaN/Inf may be silently accepted into parameters or checkpoints.
- Numerical tolerances must be named and justified by precision and operation.

### Ownership and failure state

- Every owning struct has empty/init/is-valid/free contracts.
- Free is idempotent.
- Partial failures restore the documented empty or unchanged state.
- Aliased tensor views state which object owns the underlying allocation.

### Determinism

- Initialization, training sampling, evaluation sampling, and inference sampling
  use deliberately owned RNG streams.
- A deterministic promise includes config, seed, dataset identity, checkpoint
  version, build/backend, and precision assumptions.

### Verification

- Strict compilation is mandatory.
- Direct suites must run; `ctest -N` or build success alone is insufficient.
- Positive tests, validation-branch tests, behavioral/property tests, and fault
  injection are recorded separately.
- Physical accelerator or multi-node claims require execution on that hardware;
  CPU simulation is not equivalent evidence.

### Documentation

- `ROADMAP.md` owns status and ordering.
- `ARCHITECTURE.md` owns design decisions and trade-offs.
- `README.md` describes only currently supported user-facing behavior.
- Headers own precise API contracts.
- Status updates distinguish implementation, verification, approval, and
  release.

## 10. Immediate next work

TR0, TR1 and TR2 are PASS. TR3-A through TR3-I pass, and the owner approved the
documented TR3 CPU/reference scope on 2026-10-22. TR10 is PASS: the owner
approved it on 2026-11-13 based on commit
`c1b0d8b5483d346c0e2b92881e659959a7310bcd` and hosted run
<https://github.com/ER404NF/tepegoz/actions/runs/43278232056>. TR10 Release
remains unset. TR11 independent-review Implementation and Verification are
COMPLETE, and the owner approved the documented reference scope on 2026-11-18
based on commit `53b0cffef62c11ae757f5a6339e7f4ca73a0e876` and hosted run
<https://github.com/ER404NF/tepegoz/actions/runs/43927558610>. TR11 Release
remains unset. SCALE-0 evidence and verification are COMPLETE, and the owner
approved the bounded CUDA-first direction on 2026-11-18 based on commit
`35214cae8af93173a0c6c0375a826ebfb6b668fb` and hosted run
<https://github.com/ER404NF/tepegoz/actions/runs/44313420561>. SCALE-0 Release
remains unset. SC1 is IN PROGRESS under the recorded zero-spend, existing-
hardware, single-device scope; SC1 Approval and Release remain unset. SC2-SC4
remain deferred and unapproved.
