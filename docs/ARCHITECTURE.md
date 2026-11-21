# Architecture Notes

## Numeric ownership and transformer scratch storage (2026-09-10)

Signed confusion metrics remain supported by explicit user choice. Applications
working with ordinary counts can call `top_matrix_confusion_counts_are_valid`
first to require a nonempty square matrix of finite nonnegative entries. Lift
keeps separate mantissas/exponents for TP, total, row support and column support;
a prevalence too small to represent no longer forces lift to zero. The three
weighted detection/prevalence routines cache a normalized total and calculate
class marginals in O(C) each, giving O(C^2) total work with compensated sums.

Copy operations use memmove for shifted data overlap. In-place binary arithmetic
permits exact data aliasing and rejects shifted overlap. Distinct owning containers
must have disjoint buffers to swap; metadata/data cross-overlap is rejected.
Borrowed views must never be independently destroyed. Vector order predicates,
sorts, and duplicate predicates require finite input. Sorting uses in-place
O(n log n) heapsort; duplicate detection sorts an O(n) scratch copy. Both duplicate
and unique predicates return false on allocation/validation failure.

LayerNorm forward/backward stage outputs and calculate statistics/gradients once,
then commit all outputs after successful numeric validation. This trades output
scratch memory for removal of duplicated computation. Attention's reusable
workspace owns three N*N buffers, two N*d_head buffers, and one N*d_v buffer;
backward uses transposed indexing instead of allocating three transposes. The
workspace compute APIs allocate nothing. Cached backward can reuse forward
probabilities when the caller keeps Q/K unchanged; changing them requires a new
forward or recomputation. Workspaces are caller-owned and not thread-safe.
The original convenience APIs remain: one-shot forward allocates one score
matrix, and one-shot backward allocates/frees a workspace. Future model layers
should allocate workspaces once and call the reusable APIs.

## Checkpoint v2 and complete training resume (2026-09-10)

This section supersedes earlier model-only resume and persistence limitations.
New checkpoints retain the native 20-byte model header, version 2, followed by
parameters, a uint64 extension length, extension bytes, and a CRC-32 of every
preceding byte. Model saves have an empty extension; training saves include
Adam moments/step, both RNG states, global completed steps, settings, and a
fingerprint of dataset content/split. Resume rejects incompatible settings or
data. `--steps` requests additional work; evaluation and saving use global steps.
Both SGD and Adam resumed runs are tested against uninterrupted runs by comparing
the complete final checkpoint byte for byte. Inference accepts either file kind.

V1 files remain readable as model-only warm starts; they cannot supply missing
training state or detect historical finite-value corruption. CRC detects accidental
corruption, not malicious modification. The format remains platform-native.
Complete files are capped at 256 MiB and their calculated size is checked before
allocating model storage. Windows flushes payloads with FlushFileBuffers before
write-through replacement; POSIX uses fsync on file and parent directory. A
parent-directory sync failure is reported even if replacement already occurred.
Physical power-loss survival depends on filesystem/device guarantees and has not
been experimentally certified here.

Runner output escapes generated and prompt bytes outside printable ASCII, and
escapes literal backslashes. Raw bytes remain available through the inference API.
Dataset close errors return IO_ERROR and release the loaded allocation.

## Review follow-up: input and diagnostic contracts (2026-09-10)

Training setup starts fresh only when the checkpoint path is absent (ENOENT),
or no path is supplied. Other checkpoint-open errors and close errors abort setup.
Seeds are restricted to 1..UINT32_MAX at CLI, training setup, and inference
boundaries. Inference rejects training-only flags, including `--ctx`; its context
comes from the checkpoint. Top-k accepts 0..256 only (0 and 256 are unrestricted).
`ml_generate_bytes` accepts an explicit prompt length and preserves zero bytes;
`ml_generate` remains the text wrapper. CLI prompts remain text.

Evaluation failures emit step/status warnings and remain nonfatal. The toolchain
line reports build/execution evidence without claiming a dedicated passing test.
CTest discovers the smoke suite and focused regression executables. Full-state
resume and persistence hardening are described above. Verification is recorded
in `DEBUG_REPORT_2026-09-10.md` and `SECOND_REVIEW_REPAIRS_2026-09-10.md`.

## Training validation and persistence reporting (2026-09-09)

CLI parsing and both training entry points validate optimizer settings in float
execution precision before work. Learning rate and Adam epsilon must remain
finite and positive; Adam beta values must remain strictly between zero and one.
Training/evaluation loss outputs and configuration storage must be disjoint from
each other, the context, and its owned buffers. Overlap rejection precedes RNG
advancement, parameter updates, and reporting-counter reset.

Scheduled checkpoint errors remain nonfatal to the training loop, but each emits
a warning. The context records successful and failed saves for the current run.
The runner prints persistence separately from training and exits nonzero if any
scheduled save failed. Runs that never reach their save cadence explicitly report
`NOT SAVED`. This reporting supersedes earlier descriptions of silent save errors.

## Numeric layers: top_matrix vs top_tensor

The engine currently has two numeric container layers. Their scope is
intentionally different and should stay that way:

- **top_matrix** (`double`-precision, `engine/include/top_matrix.h`) is a
  general-purpose linear algebra / statistics utility layer (matmul, norms,
  softmax, cross-entropy, KL/JS divergence, entropy, Gini impurity, and
  related row/col reductions). It is **not** on the model's forward/backward
  path. Treat it as a standalone, independently-tested utility library. New
  model-facing operations should not be added here.

- **top_tensor** (`float`-precision, `engine/include/top_tensor.h`) is the
  numeric layer the trainable model (MS4 onward) is built on. It stays
  intentionally minimal: only the ops the model's forward/backward pass
  actually needs. As of MS4 that covers a full forward *and* backward pass
  through a matmul/bias/ReLU/softmax/cross-entropy MLP layer, plus parameter
  updates:
  - Forward: `mat_alloc`, `mat_matmul`, `mat_add_bias_rowwise`,
    `mat_relu_inplace`, `mat_transpose`, `mat_softmax_rowwise_inplace`,
    `mat_cross_entropy_loss_from_probs`
  - Backward: `mat_softmax_cross_entropy_backward`, `mat_relu_backward`,
    `mat_bias_grad_rowwise` (matmul's own backward is composed from
    `mat_matmul` + `mat_transpose` directly, no dedicated op needed)
  - Update: `mat_axpy_inplace` (`y += alpha * x`, used both to accumulate
    gradients and to apply `param -= lr * grad`)
  - Scale: `mat_scale_inplace` (`m *= factor`), a generic scaling primitive.
    Inference uses centered double-precision temperature division instead
    of materializing a float reciprocal, which can overflow or round to zero.
  - Sample: `mat_sample_row_multinomial` draws one class index from a
    probability row via `ml_rng`, matching `mat_fill_uniform_random`'s
    existing precedent of "generic tensor op + `ml_rng`" rather than
    living in the model/train layer. Cumulative-sum walk with a
    float-rounding fallback to the last column. Verified with a 20000-draw
    statistical frequency check, not just deterministic/edge cases --
    fault injection here caught two different bug classes: an
    independent-per-entry comparison (instead of walking the cumulative
    sum) was rejected by the compiler itself (`-Werror=unused-but-set-variable`,
    since the bug stopped referencing the cumsum accumulator -- a case
    where the strict warning flags did the catching before any test ran),
    and a frozen random draw (ignoring the real RNG output) was caught by
    the statistical test collapsing to a single class.
    Probability, RNG-state, and output-index byte ranges are required to be
    pairwise disjoint so state mutation cannot corrupt an unread distribution.
  - Filter: `mat_topk_mask_inplace` masks non-top-k entries per row to
    `-INFINITY` on raw logits, deliberately *before* softmax rather than
    zeroing probabilities after -- `mat_softmax_rowwise_inplace` already
    treats `-INFINITY` inputs correctly (`exp(-inf - max) == 0` exactly),
    so masked entries land at exactly zero probability without a separate
    renormalization step. Verified this composition directly: a test runs
    mask-then-softmax and checks the row still sums to 1 with exactly k
    nonzero probabilities.
  - Init: `mat_fill_uniform_random` (draws from the existing `ml_rng`,
    needed since MS5's model struct has no other way to produce a
    non-degenerate initial weight matrix)
  - Embedding: `mat_embedding_lookup` (gather rows from a vocab x d_embed
    table by `uint8_t` index) and `mat_embedding_backward` (scatter-add the
    gradient back into the rows that were read, accumulating on repeated
    indices within one call -- the caller must zero the gradient table
    first for a fresh-per-step gradient, same accumulation-policy pattern
    as `mat_axpy_inplace`). Initially filed as "model-specific, belongs in
    MS5" and deferred; on reconsideration it's indexed by a parameter table
    the same way `mat_matmul` is, so it moved back into MS4.

  The loss/gradient functions operate on integer class targets (`uint8_t`,
  one per row) to match `top_dataset`'s byte-level batch format directly.
  Embedding lookup and its gradient remain in this tensor layer as generic
  indexed-table operations; the model layer owns the embedding parameter and
  decides when its gradient buffer must be zeroed before scatter-add. Embedding
  gather/scatter primitives are out-of-place with respect to their table
  buffers and prevalidate every index before writing or accumulating.

  Every function above has both a known-answer positive test and a
  negative test for each of its own validation branches (invalid shape,
  mismatched dimensions, NULL args, out-of-range targets, etc.) in
  `top_tensor_test.c`, including `stats_f32`/`all_finite_f32`'s NULL/`n==0`
  edge cases (a gap flagged early in the project's history and closed
  later) -- `all_finite_f32` treats an empty array as *not* all-finite
  (returns 0, not vacuously-true 1), a real, non-obvious convention
  confirmed against the actual implementation before writing the test
  rather than assumed. An earlier pass only added positive tests for new
  functions and left several validation branches unexercised; that gap was
  closed by auditing every function against its own `if`-guards rather than
  assuming a passing known-answer test implies the guards work too.
  Reduction operations that sum over a caller-controlled dimension
  (`mat_matmul`, `mat_cross_entropy_loss_from_probs`, `mat_bias_grad_rowwise`)
  all accumulate in `double` before casting down to `f32`, consistently.
  Cross-entropy loss/backward reject non-finite, out-of-range, or non-normalized
  probability rows, and the backward pass prevalidates every target and probability
  before modifying its gradient destination. Their scalar/gradient outputs
  also reject full byte-range overlap with probability or target inputs,
  preventing output writes from corrupting caller-owned read-only data.
  ReLU backward also enforces its out-of-place contract and prevalidates its
  activation and upstream-gradient inputs as finite.
  The shared matrix-shape validator proves both element-count and byte-count
  multiplication safe, so all tensor routines reject unrepresentable views
  before pointer arithmetic, copy, or zeroing.
  `mat_copy` uses overlap-safe move semantics because `mat_t` may represent a
  caller-provided view rather than a distinct allocation.
  Operations documented as out-of-place compare complete matrix byte ranges,
  not only base pointers, so shifted overlapping views are also rejected.
  LayerNorm extends that same rule across its raw gamma/beta/dgamma/dbeta
  feature-vector buffers, preventing tensor/vector overlap from corrupting
  parameters, inputs, or any of its three backward outputs.
  Row-wise bias addition and bias-gradient reduction also reject tensor/vector
  overlap and prevalidate finite inputs. Bias addition preflights every result,
  while bias-gradient preflights every double-precision column sum, for finite
  `f32` representability; late overflow cannot leave partial output.
  AXPY permits only its mathematically safe exact self-alias case, rejecting
  shifted overlap and non-finite operands; in-place scale likewise validates
  its matrix and factor before mutation.
  Multinomial sampling validates the entire selected distribution before
  consuming RNG state and uses the last positive-mass class for its rounding
  fallback, never a zero-probability tail column.
  Unit-interval RNG conversion divides by 2^32, not UINT32_MAX, so its stated
  `[0,1)` contract is true even for the maximum 32-bit generator output.
  Uniform `f32` filling also corrects upper-endpoint rounding with
  `nextafterf(high, low)`, preserving `[low, high)` for extreme finite bounds,
  and rejects matrix/RNG overlap before consuming state.
  RNG operations require canonical seeded state (`is_seeded == 1`, nonzero
  current and initial states), rejecting the xorshift all-zero absorbing state
  without consuming or modifying caller outputs.
  Initial-seed retrieval also rejects output overlap with the RNG object, so a
  query cannot silently reset or corrupt live generator state.
  Raw `u32` generation applies the same rule before advancing state, preventing
  an output write from corrupting the remembered seed or seeded flag.
  Unit-interval `f64` generation rejects its wider output range against the
  complete RNG object before requesting the underlying raw draw.
  Bulk `u32` generation validates output byte-count multiplication and rejects
  overlap with RNG storage before producing the first value.
  Embedding gather/scatter prevalidate table and gradient finiteness as well as
  indices and overlap. Gather also rejects output/index byte-range overlap,
  preventing output writes from changing later lookup addresses.
  Scatter rejects destination-table/index overlap while permitting overlap
  between its two read-only inputs, preserving index stability during commit.
  Matrix multiplication prevalidates both complete operands as finite before
  writing any output cell, covering the core MLP and transformer linear path.
  Dataset window selection uses bounded rejection sampling instead of raw
  modulo, avoiding systematic start-position bias for counts that do not divide
  the RNG's 32-bit or 64-bit range.
  Dataset sampling validates batch-size multiplication and rejects overlap
  across dataset metadata, RNG state, batch metadata, input tokens, contexts,
  and targets before consuming RNG state, preventing sampling from corrupting
  its own control state or source data.
  Dataset loading likewise rejects overlap between destination metadata and
  the complete path string before clearing the destination, preserving path
  bytes and avoiding self-corruption before file open.
  SGD preflights the proposed value of every parameter in double precision and
  commits only when every update fits finite `f32`; generic AXPY/scale enforce
  the same per-operation representability rule.
  Adam likewise precomputes every prospective first moment, second moment,
  bias-corrected update, and parameter value before incrementing its step or
  mutating any group, making numeric overflow failure fully transactional.
  Both optimizers require pairwise-disjoint byte ranges across model,
  gradients, and (for Adam) moment buffers, preventing forged shape-valid
  aliases from invalidating the preflight/commit boundary. Range validation
  precedes every finiteness scan, so malformed aliases are rejected without
  dereferencing a claimed larger view.
  Tensor matrix multiplication preflights every double-precision dot product
  for finite `f32` representability, preserving the entire destination when a
  later output cell would overflow.
  Embedding backward aggregates repeated-index updates in bounded
  double-precision row accumulators and preflights every final table value,
  keeping the complete gradient table unchanged on overflow.
  LayerNorm forward preflights its row statistics and every affine result for
  finite `f32` representability before committing any output element.
  LayerNorm backward performs the same preflight across row intermediates and
  all three outputs before committing `dx`, `dgamma`, or `dbeta`.
  Causal attention rejects unmasked scaled scores outside finite `f32` range
  before softmax, preventing numeric underflow from being misread as an
  intentional `-INFINITY` causal mask.
  Attention backward computes `dq`, `dk`, and `dv` in private matrices and
  commits them together only after the complete chain succeeds, so a late
  gradient overflow cannot expose partial results.
  Softmax backward validates that its declared forward output is a row-wise
  probability distribution and preflights every gradient result before writing
  `dx`, preventing malformed later rows from exposing partial gradients.
  Model backward rejects overlap among model parameters, activation storage,
  gradient storage, and the scalar loss destination (apart from the intentional
  `x_concat`/`embed_out` view), so its staged commit cannot corrupt another
  successful output or a read-only input.
  Model forward likewise computes all activations in private storage and
  commits them together only after the full pass succeeds; it rejects overlap
  among model, context, and activation storage before reading or writing.

Rationale: `top_matrix` grew into a broad statistics toolkit without a
milestone bounding its scope. Rather than delete tested, working code, its
scope is fixed here explicitly so future milestones don't keep extending it
believing it's the model's numeric layer. All new model-path math goes into
`top_tensor`.

## MS5: model struct (ml_model.h / ml_model.c)

Model initialization rejects overlap between the destination model object and
its RNG object before the model's empty-state write, preserving generator state
and avoiding self-corruption through forged cross-type aliases.
Activation, gradient, and Adam-state allocation apply the same pre-write
object-range gate between their destination and source model, so resetting
fresh derived storage cannot destroy the model metadata needed to validate
shapes or allocate buffers.

Model forward and backward validate that `x_concat` remains the exact
shape-only view of `embed_out` created by activation allocation. Shape-correct
rebinding to unrelated storage is rejected before any model-path mutation.
Backward stages probabilities, loss, and every parameter gradient privately;
caller-owned logits, gradients, and loss are committed only after the complete
derivative chain succeeds.

Single-hidden-layer MLP over concatenated context-byte embeddings:
`embedding lookup -> concat -> W1/b1 -> ReLU -> W2/b2 -> logits`.
Parameter shapes are driven directly by the CLI config fields `ctx`,
`d_embed`, `h_dim` that already existed from MS2:

- `embedding`: `(256 x d_embed)`, initialized uniformly in `[-0.1, 0.1)`
- `w1`: `((ctx * d_embed) x h_dim)`, `b1`: length `h_dim`
- `w2`: `(h_dim x 256)`, `b2`: length `256`
- `w1`/`w2` initialized uniformly in `[-1/sqrt(fan_in), 1/sqrt(fan_in))`;
  biases start at zero

Initialization rejects non-positive dimensions and any `ctx*d_embed` product
that cannot be represented by the matrix shape's `int` fields. Its destination
must own no allocations; every non-NULL failure path restores the exact empty
state. Activation allocation similarly rejects `batch*ctx` overflow before
forming the embedding-row shape; forward and backward recheck the bound before
using activation metadata. Gradient and Adam-state allocation have the same
no-owned-allocation precondition and exact-empty failure guarantee. Optimizer
updates require finite hyperparameters; Adam uses `size_t` tensor counts and
rejects negative or `LONG_MAX` step values before mutating parameters or state.
Dataset loading and batch allocation use the same fresh-or-empty destination
contract, and dataset splitting rejects non-finite fractions. Training setup
also starts from fresh-or-empty storage and accepts only the declared SGD and
Adam optimizer values. It rejects training-context/configuration object overlap
before clearing the context, preserving the complete configuration on invalid
aliasing. CLI floating-point options must be finite, and unsigned seed parsing
rejects an explicit negative sign.
Generation repeats the finite-positive temperature and non-negative top-k
validation at its own API boundary.
Dataset sampling requires either an unsplit `(0,0)` state or a split whose
train and validation sizes sum exactly to the loaded token count.
The tensor matmul and transpose primitives are explicitly out-of-place and
reject exact output/input buffer aliases before mutation.
Row-wise softmax permits `-INFINITY` masking only when each row retains a
finite logit and rejects all invalid rows before modifying the matrix.
The preserved double-precision vector container checks byte-size overflow on
creation and transactional resize before calling the allocator.
The preserved double-precision matrix container accepts only fresh-or-empty
creation destinations and leaves them exactly empty on all validation failures.
Both preserved-container validity checks include their allocation byte bounds
and reject a claimed owned-data range that overlaps their own metadata object,
preventing later destruction from freeing object storage.
Matrix and vector cloning additionally require a valid destination and reject
overlap between distinct source/destination objects or their claimed owned data
before destroying prior destination state; exact valid self-clone remains a
no-op.
Preserved matrix transpose applies the same destination-validity and disjoint
ownership rules, while continuing to reject exact in-place use in favor of the
separate square-only in-place API.
Preserved matrix-vector multiplication validates its destination before
replacement and rejects every overlap between destination object/data ranges
and either input's object/data ranges, preventing cross-type shared ownership
from freeing or overwriting live inputs.
Preserved matrix-matrix multiplication applies the same complete destination
versus-input range gate across both matrix operands before replacing output
state.
Preserved row, column, and diagonal extraction also validate their vector
destinations and reject all cross-type overlap with the source matrix object or
owned data before replacement, preventing destination destruction from
invalidating the matrix.
Preserved outer-product construction validates its matrix destination and
rejects every destination object/data overlap with either vector input before
replacing output ownership.
Confusion-matrix construction applies the same complete destination/input range
gate across its score and one-hot-target matrices before replacing output.
Preserved vector dot product rejects scalar-output overlap with either input's
object or owned-data range before reduction, so a result cannot corrupt its
read-only operands.
Preserved vector summation applies the same scalar-output exclusion to its
single input while retaining the empty-vector result of zero.
Preserved vector mean also excludes its scalar output from the input object and
data range before reduction, including atomic empty-input rejection. Finite
inputs use a sign-aware online update that avoids raw-sum and opposite-sign
subtraction overflow; non-finite inputs retain sum-and-divide behavior.
Preserved vector L1 norm applies the same output-range exclusion while retaining
an empty-vector norm of zero.
Preserved maximum-absolute-value reduction rejects scalar-output overlap before
reading its non-empty input and preserves output on empty-input rejection.
Preserved absolute-argmax rejects its `size_t` output across the input object's
and data buffer's byte ranges before scanning, preserving index output on
rejection.
Preserved vector minimum rejects scalar-output overlap before scanning and
leaves its output unchanged when the input is empty.
Preserved vector maximum mirrors the minimum's output-range and empty-rejection
preservation guarantees.
Preserved vector argmin rejects its index output across the input object's and
data buffer's byte ranges and preserves the output on empty-input rejection.
Preserved vector argmax mirrors argmin's index-output range and failure
preservation guarantees while retaining first-maximum tie behavior.
Preserved vector range rejects scalar-output overlap before its delegated
minimum/maximum reductions and preserves output on empty-input rejection.
Preserved population variance rejects scalar-output overlap before its mean and
squared-deviation reductions and preserves output on empty-input rejection.
Finite inputs use scaled actual deviations, avoiding square-sum overflow when
the population variance remains representable.
Preserved population standard deviation applies the same output-range gate
before reduction. Finite inputs directly reduce scaled deviations, so a
representable standard deviation does not fail when its variance exceeds the
scalar range.
Population standardization forms opposite-sign standardized deviations by
dividing the value and mean before subtraction, avoiding an unrepresentable raw
deviation when the final standardized value is finite. Non-finite input is
rejected before statistics or mutation.
Preserved sample variance rejects scalar-output overlap before its length gate,
mean, and squared-deviation reductions, preserving one-element rejection.
Finite inputs use scaled actual deviations so division by `n - 1` occurs before
the final rescaling and avoidable intermediate overflow is eliminated.
Preserved sample standard deviation applies the same output-range gate before
reduction. Finite inputs directly reduce scaled deviations, preserving a
representable standard deviation even when sample variance exceeds the scalar
range.
Sample standardization also divides opposite-sign values and means by the
sample deviation before subtraction, preventing finite standardized values from
being replaced by infinities. Non-finite samples are rejected before mutation.
Min-max scaling normalizes finite cross-zero endpoints by their maximum
magnitude before subtracting them, so a representable `[0, 1]` result does not
depend on an unrepresentable raw range. Non-finite input is rejected before
endpoint reduction or mutation.
Arithmetic-sum normalization scales inputs by their maximum magnitude and uses
compensated summation in that bounded domain. Division also remains scaled, so
large totals and finite cancellation residuals need not be materialized.
Sum-to-one tolerance checks use the same scaled compensated reduction before
comparing against one, preventing large cancellation from hiding a finite unit
residual.
In-place centering requires finite input and preflights every mean subtraction;
an unrepresentable centered component rejects the operation before any element
is modified.
General vector clipping validates bounds with an ordered comparison, so a NaN
lower or upper bound is rejected before scanning or mutation.
General matrix clipping uses the same ordered-interval validation and rejects
NaN bounds without modifying matrix storage.
Matrix row L2 norms reject scalar-output overlap with metadata or complete data
storage and use iterative `hypot`, avoiding corruption and square-first overflow.
Matrix column L2 norms apply the same complete scalar-output exclusion and
iterative `hypot` accumulation along the column axis.
Matrix sum-of-squares rejects scalar-output overlap with matrix metadata or
complete storage before successful-empty handling or accumulation.
The whole-matrix Frobenius norm directly uses iterative `hypot` and rejects
scalar-output overlap with matrix metadata or complete storage.
Primitive matrix element reads reject scalar-output overlap with the matrix
object or its complete data range before bounds resolution and output writes.
Matrix row summation rejects scalar-output overlap with the matrix object or
its complete data range before bounds resolution and reduction.
Finite row elements use maximum-magnitude scaling and compensated summation,
preserving representable results after large intermediate overflow.
Matrix column summation applies the same complete scalar-output exclusion before
bounds resolution and reduction.
Finite column elements use maximum-magnitude scaling and compensated summation,
preserving representable results after large intermediate overflow.
Matrix-vector multiplication retains direct accumulation when representable to
preserve established rounding. If finite operands overflow a row's product or
partial sum, it recomputes that dot product with separate operand scaling,
compensated normalized accumulation, and exponent-based reconstruction so
later cancellation can still yield a representable result.
Matrix-matrix multiplication applies the same conditional scaled-dot-product
fallback to each output cell, retaining the ordinary direct path and its
established rounding whenever accumulation remains representable.
Whole-matrix summation rejects scalar-output overlap before its successful-empty
case or element reduction.
Finite elements are reduced in a maximum-magnitude-scaled domain with
compensation, preserving finite cancellation results after large intermediates.
Matrix row maximum rejects scalar-output overlap with metadata or complete data
storage before empty and bounds validation.
Matrix row minimum applies the same complete scalar-output exclusion before
empty and bounds validation.
Matrix column maximum rejects scalar-output overlap with metadata or complete
data storage before empty and bounds validation.
Matrix column minimum applies the same complete scalar-output exclusion before
empty and bounds validation.
Matrix trace rejects scalar-output overlap before square validation or diagonal
reduction, including its successful-empty case.
Finite diagonal elements use maximum-magnitude scaling and compensated
summation, preserving representable traces after large intermediate overflow.
Whole-matrix mean rejects scalar-output overlap before empty validation,
element reduction, or its final division write.
For finite inputs it uses maximum-magnitude scaling and compensated summation,
so a representable mean does not inherit overflow from an unrepresentable sum.
Matrix row mean rejects scalar-output overlap before empty/bounds validation,
row reduction, or its final division write. Finite rows use maximum-magnitude
scaling and compensated summation so representable means survive raw-sum overflow.
Matrix column mean applies the same complete scalar-output exclusion before
empty/bounds validation, column reduction, or its final division write. Finite
columns use scaled compensated averaging to preserve representable means.
Whole-matrix maximum absolute value rejects scalar-output overlap before empty
validation or element scanning.
Matrix row maximum absolute value applies the same complete scalar-output
exclusion before empty, bounds, or value processing.
Matrix column maximum absolute value mirrors the same complete scalar-output
exclusion and rejection ordering.
Whole-matrix argmax rejects either index output overlapping matrix metadata,
complete storage, or the other output, and stages the coordinate pair locally
so failure cannot expose a partial result.
Whole-matrix argmin mirrors the same five-range exclusion and staged coordinate
commit while retaining row-major first-minimum tie behavior.
Matrix row argmax rejects index-output overlap with matrix metadata or complete
storage and stages the selected column until the scan succeeds.
Matrix row argmin mirrors the same complete output-range exclusion and staged
column commit while retaining first-minimum tie behavior.
Matrix column argmax rejects index-output overlap with matrix metadata or
complete storage and stages the selected row until the scan succeeds.
Matrix column argmin mirrors the same complete output-range exclusion and staged
row commit while retaining first-minimum tie behavior.
Matrix absolute-value summation rejects scalar-output overlap before its
successful-empty case or element reduction.
Matrix mean absolute value rejects scalar-output overlap before empty validation,
magnitude reduction, or its final division write. Finite magnitudes use scaled
compensated averaging so representable means survive raw absolute-sum overflow.
Confusion-matrix accuracy accumulates its trace and total in one
maximum-magnitude-scaled domain with separate compensation, so large finite
counts cannot turn a bounded ratio into `Inf / Inf`.
Matrix maximum absolute difference rejects scalar-output overlap with either
input's metadata or complete data range before finiteness validation and
reduction.
Matrix RMSE rejects scalar-output overlap with either input and uses dynamic
error scaling, avoiding square-first overflow when the final RMSE is finite.
Matrix NaN counting rejects count-output overlap with matrix metadata or
complete storage before its successful-empty case or scan.
Matrix infinity counting applies the same complete count-output exclusion before
its successful-empty case or scan.
Matrix nonfinite counting mirrors the same complete count-output exclusion and
preserves mixed NaN and infinity inputs on rejection.
Matrix row exponential summation rejects scalar-output overlap before empty,
bounds, or exponential processing.
Matrix column exponential summation mirrors the same complete scalar-output
exclusion and rejection ordering.
Matrix row entropy rejects scalar-output overlap before tolerance, shape,
probability-distribution, or entropy processing.
Matrix column entropy mirrors the same complete scalar-output exclusion and
rejection ordering.
Mean row entropy rejects scalar-output overlap before empty validation,
delegated row entropy, or its final averaging write.
Mean column entropy mirrors the same complete scalar-output exclusion and
rejection ordering.
Matrix row cross-entropy rejects scalar-output overlap with either probability
matrix before tolerance, distribution, or logarithmic processing.
Matrix column cross-entropy mirrors the same four-way scalar-output exclusion
and rejection ordering.
Mean row cross-entropy rejects scalar-output overlap with either input before
tolerance validation, delegated row reductions, or its final averaging write.
Mean column cross-entropy mirrors the same four-way scalar-output exclusion and
rejection ordering.
Mean one-hot cross-entropy rejects scalar-output overlap with either probability
or target matrix metadata and complete storage before shape or loss processing.
Mean one-hot negative log-likelihood independently rejects scalar-output overlap
with either log-probability or target matrix before validation or reduction.
Matrix row KL divergence rejects scalar-output overlap with either input matrix
before shape, tolerance, distribution, or logarithmic processing.
Matrix column KL divergence mirrors the same four-range scalar-output exclusion
and rejection ordering along the column axis.
Mean row KL divergence independently rejects scalar-output overlap with either
input before delegated row reductions or its final averaging write.
Mean column KL divergence mirrors the same independent four-range exclusion
before delegated column reductions or its final averaging write.
Matrix row Jensen-Shannon divergence rejects scalar-output overlap with either
input before shape, tolerance, distribution, or logarithmic processing.
Matrix column Jensen-Shannon divergence mirrors the same four-range exclusion
and rejection ordering along the column axis.
Mean row Jensen-Shannon divergence independently rejects scalar-output overlap
before delegated row reductions or its final averaging write.
Mean column Jensen-Shannon divergence mirrors the same independent four-range
exclusion before delegated column reductions or its final averaging write.
Matrix row perplexity rejects scalar-output overlap before delegated entropy or
its final exponential write.
Matrix column perplexity mirrors the same complete scalar-output exclusion and
rejection ordering.
Mean row perplexity rejects scalar-output overlap before tolerance validation,
delegated row perplexities, or its final averaging write.
Mean column perplexity mirrors the same complete scalar-output exclusion and
rejection ordering.
Matrix row Gini impurity rejects scalar-output overlap before tolerance,
distribution, or sum-of-squares processing.
Matrix column Gini impurity mirrors the same complete scalar-output exclusion
and rejection ordering.
Mean row Gini impurity rejects scalar-output overlap before tolerance validation,
delegated row impurities, or its final averaging write.
Mean column Gini impurity mirrors the same complete scalar-output exclusion and
rejection ordering.
Exact row one-hot index extraction rejects index-output overlap with matrix
metadata or complete storage before one-hot validation or scanning.
Exact column one-hot index extraction mirrors the same complete index-output
exclusion and rejection ordering.
Correct one-hot argmax counting rejects count-output overlap with either scores
or targets before finiteness, one-hot, or classification processing.
Incorrect one-hot argmax counting mirrors the same four-way count-output
exclusion before delegated correct-count processing or its final write.
One-hot argmax error rate rejects scalar-output overlap with either input before
delegated incorrect-count processing or its final division write.
One-hot argmax accuracy rejects scalar-output overlap with either input before
finiteness, one-hot, or classification processing.
Confusion-matrix row summation independently rejects scalar-output overlap
before square, finiteness, bounds, or delegated reduction processing.
Confusion-matrix column summation mirrors the same independent scalar-output
exclusion and rejection ordering along the column axis.
Confusion-matrix trace rejects scalar-output overlap before finiteness, square,
empty, or diagonal processing.
Confusion-matrix total rejects scalar-output overlap before finiteness, empty,
or full-matrix reduction processing.
Confusion-matrix accuracy rejects scalar-output overlap before delegated trace
and total reductions or its final division write.
Confusion-matrix error rate mirrors the same complete scalar-output exclusion
before delegated accuracy or its final subtraction write.
Per-class confusion precision rejects scalar-output overlap before finiteness,
class, zero-denominator, or division processing.
It evaluates TP and the predicted-column count in one maximum-magnitude-scaled
domain, preserving finite scale-invariant precision when the raw column sum
would overflow. The scaled column reduction now uses compensation to retain
residuals such as `[1, 1e-20, -1]` instead of falsely choosing the zero-denominator
branch. Direct, markedness-connection, signed-residual, and exact-zero regressions
await CLion execution; this is not exact arithmetic for arbitrary dynamic ranges.
Per-class confusion recall rejects scalar-output overlap before finiteness,
class, zero-denominator, or division processing.
It evaluates TP and the actual-row count in one maximum-magnitude-scaled domain,
preserving finite scale-invariant recall when the raw row sum would overflow.
Per-class confusion F1 independently rejects scalar-output overlap before its
delegated precision and recall reductions or final zero/division branch.
It computes the harmonic mean as `smaller / (0.5 + 0.5 * smaller/larger)`,
ordering by magnitude. Keeping the smaller metric unscaled prevents loss when
the metric ratio underflows but the final F1 is representable. Source regressions
cover both metric orderings (`1e-308` versus `1e20`), signed cancellation, and
negative metrics; the existing equal-tiny-metric test remains. CLion checks pending.
Per-class confusion true-positive access independently rejects scalar-output
overlap before square, finiteness, class, or delegated element-read processing.
Per-class confusion false-positive count independently rejects scalar-output
overlap before square, finiteness, class, or off-diagonal reduction processing.
It now reduces only the off-diagonal predicted column with maximum-magnitude
scaling and compensation, avoiding overflow from materializing `TP + FP` when
the final FP remains finite.
Per-class confusion false-negative count independently rejects scalar-output
overlap before square, finiteness, class, or off-diagonal reduction processing.
It reduces only the off-diagonal true-class row with maximum-magnitude scaling
and compensation, avoiding overflow from materializing `TP + FN` when the final
FN remains finite.
Per-class confusion true-negative count independently rejects scalar-output
overlap before square, finiteness, class, or retained-submatrix processing.
It directly reduces entries outside the selected class row and column with
maximum-magnitude scaling and compensation, avoiding overflowing full totals
and `Inf - Inf` cancellation when the final TN remains finite.
Per-class confusion specificity independently rejects scalar-output overlap
before reductions or its final zero/division branch.
It directly reduces TN and the TN+FP denominator with shared entry scaling and
separate compensated sums, without combining rounded counts. The selected actual-class row is
excluded from the scale as well as the sums. This preserves specificity when
the raw counts themselves overflow, including the weighted-specificity path.
Source regressions cover overflowing counts for every class, unused-row scale
isolation, signed zero-denominator cancellation, and nonzero denominator residuals
(including the macro-specificity connection). CLion execution is pending;
other ratio denominators still require cancellation review.
Per-class confusion negative predictive value independently rejects
scalar-output overlap before reductions or its final zero/division branch.
It reduces TN and the TN+FN denominator directly with shared entry scaling and
separate compensated sums, without combining rounded counts. The selected predicted-class
column is excluded from the scale and sums. Macro and weighted NPV delegate to
this path; micro NPV uses a separate entry-scaled multiplicity reduction below.
Regressions cover every class with overflowing counts, macro/weighted callers,
unused-column scale isolation, signed zero denominators, and nonzero residuals
(including the macro-NPV connection). Runtime verification remains pending in CLion.
Per-class confusion false discovery rate independently rejects scalar-output
overlap before reductions or its final zero/division branch.
It scales the selected predicted-class column before compensated FP reduction,
avoiding raw-count overflow; unrelated columns do not influence the scale.
The full-column denominator is independently compensated, retaining residuals
that would be lost by adding TP to a separately rounded FP count.
FP is divided directly by scaled TP + FP, rather than subtracting precision
from one, preserving tiny rates and the existing zero-denominator convention.
Macro and weighted FDR delegate to this path. Added overflow, scale-isolation,
small-rate, and zero-denominator regressions; CLion execution remains pending.
Direct/macro and signed-residual regressions additionally cover cancellation.
Per-class confusion false negative rate independently rejects scalar-output
overlap before reductions or its final zero/division branch.
It scales the selected actual-class row before compensated FN reduction, avoiding
raw-count overflow and excluding irrelevant rows from the scale. The full row
is separately compensated for TP+FN, retaining residuals lost by rounded counts. Direct FN
division retains tiny rates and the zero-denominator convention; macro and
weighted FNR delegate to this path. Source regressions cover overflowing counts,
both callers, unused-row scale isolation, tiny rates, and zero denominators.
Direct/macro and signed-residual tests cover denominator cancellation as well.
CLion compile/runtime verification is pending; micro FNR's separate reduction is described below.
Per-class confusion false positive rate independently rejects scalar-output
overlap before reductions or its final zero/division branch.
It directly reduces FP and the FP+TN denominator with shared entry scaling and
separate compensated sums; the unused actual-class row affects neither scale nor sums. No raw count
is materialized. Direct FP division retains tiny rates and zero-denominator
behavior. Macro and weighted FPR delegate to this path; micro FPR uses its own
entry-scaled reduction below. Overflow, caller, scale-isolation, small-rate, and
zero-denominator regressions are source-wired, pending CLion execution.
Additional direct/macro and signed-residual tests cover cancellation that would
otherwise be erased by combining separately rounded FP and TN counts.
Per-class confusion balanced accuracy independently rejects scalar-output
overlap before delegated recall/specificity or its final averaging write.
Its two-rate average now halves operands separately only when two finite rates
overflow their sum. Otherwise it sums first, retaining equal subnormal rates
and legacy nonfinite propagation. Positive/negative overflow and minimum-positive
double regressions are source-wired; CLion verification remains pending.
Its call-path audit exposed cancellation loss in recall's scaled row reduction.
Recall now compensates that sum, retaining the residual in `[1, 1e-20, -1]`.
Direct recall, balanced-accuracy connection, negative-residual, and exact-zero
regressions are source-wired; CLion execution is pending. This is not an exact
summation guarantee for arbitrary dynamic ranges.
Macro confusion precision rejects scalar-output overlap before square/finite
validation, per-class reductions, or its final averaging write.
Finite per-class metrics are averaged using maximum-magnitude scaling and
compensated accumulation, dividing before rescaling. A second metric pass avoids
extra allocations; nonfinite derived metrics retain legacy propagation. Added
finite-average overflow and signed-cancellation regressions, pending CLion checks.
Macro confusion recall rejects scalar-output overlap before square/finite
validation, per-class reductions, or its final averaging write.
Finite recall values use a second, maximum-magnitude-scaled compensated pass,
dividing by class count before rescaling. Nonfinite derived metrics retain legacy
propagation. Added finite-average overflow and metric-cancellation regressions;
CLion verification remains pending.
Macro confusion F1 rejects scalar-output overlap before square/finite validation,
per-class reductions, or its final averaging write.
Finite class scores use two-pass scaled, compensated averaging, with division
before magnitude restoration and legacy propagation for nonfinite derived scores.
Symmetric-matrix regressions cover overflowing finite sums and signed cancellation
across classes. Source review only; CLion execution remains pending.
Micro confusion precision rejects scalar-output overlap before square/finite
validation, aggregate count reductions, or either final output branch.
It directly reduces scaled diagonal and total entries with compensation, avoiding
both per-class FP overflow and aggregate overflow. Unlike accuracy, it retains
the micro metric's zero-denominator and signed-total behavior. Regressions cover
dense overflowing counts, zero denominators, and signed totals; CLion execution
is pending.
Micro confusion recall rejects scalar-output overlap before square/finite
validation, aggregate count reductions, or either final output branch.
It delegates to micro precision's scaled, compensated diagonal/total reduction:
over all classes, summed FN and summed FP each count every off-diagonal entry
once. Both APIs have identical validation and zero-denominator conventions.
This avoids per-class raw FN overflow without duplicating arithmetic. New source
regressions cover dense overflow, asymmetric aggregation, zero denominators, and
signed totals; existing alias-rejection tests remain. CLion execution is pending.
Micro confusion F1 delegates directly to micro precision's validation and scaled,
compensated diagonal/total reduction. Full-matrix micro precision equals recall,
so their harmonic mean is the same ratio. This eliminates duplicate reductions
and unnecessary product arithmetic while preserving alias rejection, zero
denominators, and signed ratios. Dense-overflow and asymmetric-aggregation tests
were added alongside the existing tiny-metric regression. CLion checks are pending.
Macro confusion specificity rejects scalar-output overlap before square/finite
validation, per-class reductions, or its final averaging write.
Finite class scores now use maximum-magnitude scaling and compensated averaging,
with division before rescaling. Nonfinite derived scores retain legacy propagation.
Regressions cover a finite mean despite an overflowing raw sum and a retained
small score between cancelling signed scores. This adds a second per-class pass
without allocation; compilation and runtime checks remain pending in CLion.
Macro confusion balanced accuracy rejects scalar-output overlap before
square/finite validation, per-class reductions, or its final averaging write.
Finite scores now use two-pass scaled, compensated averaging with division
before rescaling; nonfinite-score propagation remains unchanged. Source tests
connect the corrected per-class average to positive/negative overflowing macro
sums with finite means, plus the all-zero branch. CLion checks remain pending.
Weighted confusion precision rejects scalar-output overlap before square/finite
validation, support/metric reductions, or its final division write.
Support totals and finite weighted-term sums now use independent compensation,
retaining cancellation residuals. When finite metrics produce a nonfinite numerator
or a nonzero product rounded to zero or a subnormal value,
an exponent-aligned compensated second pass recomputes products and divides before
restoring magnitude. Nonfinite class metrics retain ordinary propagation. Source regressions cover
positive residual acceptance and unchanged-output nonpositive-support rejection.
Positive/negative overflowing products with finite quotients are also covered.
Positive/negative underflowing products with representable quotients near +/-1e-200
are covered by separate source regressions.
Nonzero subnormal-product regressions also check relative precision of quotients
near +/-2e-162; the fallback is selected before that product rounding is reused.
Seven-class fallback regressions cover opposite overflowing products cancelling
to zero, a unit term surviving between them (quotient `0.2`), zero-support and
zero-precision classes, and genuinely nonfinite class-metric propagation.
The fallback does not recover values already lost when forming supports or metrics.
CLion verification remains pending.
It forms supports from compensated row reductions in a shared maximum-entry
domain before numerator and denominator accumulation, preserving finite
scale-invariant weighted precision even when a raw row sum overflows.
Weighted confusion F1 rejects scalar-output overlap before square/finite
validation, support/metric reductions, or its final division write.
Support totals and finite weighted-term sums now use independent compensation,
retaining cancellation residuals. Finite metrics with nonfinite numerator sums
or nonzero products rounded to zero or subnormal values trigger exponent-aligned compensated
recomputation, dividing before exponent restoration. Nonfinite class metrics
retain ordinary propagation. Positive/negative underflowing-product regressions
have representable final quotients near +/-2e-200. Source regressions
also cover nonzero subnormal products with accurate quotients near +/-4e-162 and
cover positive residual acceptance and unchanged-output nonpositive-support
rejection. CLion verification remains pending.
It forms supports in a shared maximum-entry domain before numerator and
denominator accumulation, preserving finite scale-invariant weighted F1 even
when a raw row sum overflows.
Weighted confusion recall rejects scalar-output overlap before square/finite
validation, support/metric reductions, or its final division write.
For nonzero normalized row support, the weighted contribution is now the scaled
diagonal count directly; zero-support rows contribute zero. Independent compensated
numerator/support sums avoid cancellation loss without forming overflowing recall
ratios. Source regressions cover both behaviors; CLion verification remains pending.
Boundary regressions additionally cover negative support with positive total,
negative weighted results, and unchanged output when all-zero, negative-residual,
or exactly cancelling total support is rejected. These are source-traced, not run.
It forms supports in a shared maximum-entry domain before numerator and
denominator accumulation, preserving finite scale-invariant weighted recall
even when a raw row sum overflows.
Weighted confusion specificity rejects scalar-output overlap before square/finite
validation, support/metric reductions, or its final division write.
Support totals and finite weighted-term sums now use independent compensation.
Source regressions cover positive support residuals with a zero-denominator
class and unchanged-output rejection of nonpositive support. Nonfinite terms
from nonfinite class metrics retain ordinary propagation. Finite metrics with
nonfinite sums or subnormal/zero-rounded products use exponent-aligned compensated
recomputation, dividing before exponent restoration. Positive/negative overflowing
products with finite quotients near +/-1e308 have source regressions.
Additional regressions distinguish genuinely nonfinite class propagation from
finite-product overflow and retain a numerator residual from two tiny diagonal
rows between opposite unit rows. These tests are source-traced, not executed.
Underflow-boundary regressions cover positive/negative minimum-subnormal final
results and genuine final underflow to zero, with zero-product classes present.
CLion verification remains pending.
It forms supports in a shared maximum-entry domain before numerator and
denominator accumulation, preserving finite scale-invariant weighted
specificity even when a raw row sum overflows.
Weighted confusion balanced accuracy rejects scalar-output overlap before
square/finite validation, support/metric reductions, or its final division write.
Support totals and finite weighted-term sums now use independent compensation.
Source regressions retain a half-support numerator residual and verify unchanged
output when negative/zero support is rejected. Nonfinite class metrics retain
ordinary propagation. Finite metrics producing nonfinite sums or subnormal/zero-rounded
products use exponent-aligned compensated recomputation before final division.
Four-class regressions cover overflowing products with finite positive/negative
quotients near +/-5e307. CLion checks are pending.
It forms supports in a shared maximum-entry domain before numerator and
denominator accumulation, preserving finite weighted balanced accuracy even
when a raw row sum overflows.
Macro confusion negative predictive value rejects scalar-output overlap before
square/finite validation, per-class reductions, or its final averaging write.
Finite scores now use two-pass maximum-magnitude scaling and compensated
averaging, dividing before rescaling; nonfinite scores retain legacy propagation.
Four-class regressions cover overflowing raw sums and signed cancellation of
large scores around a small score. No allocation is added; CLion checks are pending.
Macro confusion false positive rate rejects scalar-output overlap before
square/finite validation, per-class reductions, or its final averaging write.
Finite class rates now use two-pass scaled, compensated averaging, dividing
before rescaling. Legacy nonfinite-rate propagation is preserved. Regressions
cover a finite negative mean despite raw-sum overflow and signed cancellation
around a small rate. No allocation is added; CLion verification remains pending.
Weighted confusion negative predictive value rejects scalar-output overlap
before square/finite validation, support/metric reductions, or its final write.
Support and finite weighted-term sums now use independent compensation. Source
regressions cover positive support residuals with a zero-denominator class and
unchanged output on negative/zero-support rejection. Nonfinite class metrics
propagate. Finite metrics producing nonfinite sums or subnormal/zero-rounded
products use exponent-aligned compensated recomputation before final division.
Positive/negative overflowing-product regressions have finite quotients near
+/-1e308. Additional source-traced regressions cover genuinely infinite class
NPV propagation and simultaneous numerator/support cancellation residuals with
an expected weighted value of one. Underflow regressions use row supports
[a, 0, 0, 0] and class-zero NPV b/(1+a+b), checking recovery of positive and
negative representable quotients from zero-rounded and nonzero subnormal
products. These are source-traced expectations; CLion verification is pending.
It forms supports in a shared maximum-entry domain before numerator and
denominator accumulation, preserving finite scale-invariant weighted NPV even
when a raw row sum overflows.
Weighted confusion false positive rate rejects scalar-output overlap before
square/finite validation, support/metric reductions, or its final write.
Independent compensation for support and finite weighted-term sums retains
cancellation residuals. Finite metrics with nonfinite sums or subnormal/zero-rounded
products use exponent-aligned compensated recomputation before division.
Nonfinite class metrics preserve ordinary propagation. Added positive/negative
overflowing-product regressions with finite quotients near +/-1e308, plus
genuinely infinite class FPR propagation coverage.
Underflow boundary regressions isolate one contributing class and distinguish
positive/negative smallest-subnormal quotients from true final underflow to zero.
The source-traced quotient is a*b/((1+b)*(1+a+b)); these cases do not require
another algorithm change, but have not been compiled or run.
Signed numerator-residual fixtures use supports [1, epsilon, -1, 2] and
rounded class rates [1, 1, 1, 0], expecting +/-5e-21 for epsilon=+/-1e-20.
This verifies aggregation of rounded class scores, not recovery of precision
already lost inside those scores. Execution remains pending in CLion.
Positive-residual acceptance and unchanged-output negative/zero-support
regressions are source-reviewed; compilation and execution remain pending.
It forms supports in a shared maximum-entry domain before numerator and
denominator accumulation, preserving finite scale-invariant weighted FPR even
when a raw row sum overflows.
Weighted confusion false negative rate rejects scalar-output overlap before
square/finite validation, support/metric reductions, or its final write.
For nonzero-support rows, it cancels the FNR denominator and directly accumulates
scaled off-diagonal entries with compensation; exactly zero-support rows are
excluded to preserve the class convention. Total support is independently
compensated. This avoids overflowing intermediate class FNRs and cancellation
from computing one minus recall. Source-traced regressions cover residual
support acceptance, unchanged output on nonpositive support, a finite aggregate
with an overflowing class FNR, zero-row exclusion, and tiny nonnegative errors.
Additional signed-cancellation fixtures retain +/-1e-20 in off-diagonal sums
between +1 and -1, with expected results +/-1e-20/3. Negative nonzero row
supports remain included, with separate fixtures expecting +/-1e-20.
Compilation and execution remain pending in CLion.
It forms supports in a shared maximum-entry domain before numerator and
denominator accumulation, preserving finite scale-invariant weighted FNR even
when a raw row sum overflows.
Macro confusion false negative rate rejects scalar-output overlap before
square/finite validation, per-class reductions, or its final averaging write.
Finite rates now use two-pass scaled, compensated averaging with division before
rescaling, while nonfinite rates retain legacy propagation. Three-class source
regressions cover a finite negative mean despite raw-sum overflow and a small
rate retained between cancelling large rates. CLion verification remains pending.
Macro confusion false discovery rate rejects scalar-output overlap before
square/finite validation, per-class reductions, or its final averaging write.
Finite class rates now use two-pass scaled, compensated averaging, dividing
before rescaling and preserving legacy nonfinite-rate propagation. Transposed
FNR regressions cover a finite mean despite raw-sum overflow and cancellation
around a small rate. No allocation is added; CLion checks remain pending.
Weighted confusion false discovery rate rejects scalar-output overlap before
its reductions. Support and finite weighted-term sums are independently
compensated. Finite metrics producing nonfinite sums or subnormal/zero-rounded
products trigger exponent-aligned compensated recomputation before division;
nonfinite class metrics retain ordinary propagation. Source-traced regressions
cover positive support residuals, unchanged output on nonpositive support,
signed overflowing products with finite quotients, and infinite class results.
Underflow regressions use supports [a, 0, 0] and class-zero FDR b/(1+b).
Positive/negative representable quotients are recovered from zero-rounded
products (a=|b|=1e-200) and nonzero subnormal products (a=|b|=2e-162).
These are source-traced expectations, not runtime verification.
Numerator-cancellation fixtures use an off-diagonal cycle plus an isolated
diagonal class, giving exact class rates [1, 1, 1, 0] and supports
[1, epsilon, -1, 2]. Expected weighted values are +/-5e-21 for
epsilon=+/-1e-20. These cases isolate compensation from class-rate rounding.
Compilation and execution remain pending in CLion. The overlap guard precedes
square/finite validation, support/metric reductions, or its final write.
It forms supports in a shared maximum-entry domain before numerator and
denominator accumulation, preserving finite scale-invariant weighted FDR even
when a raw row sum overflows.
Micro confusion negative predictive value rejects scalar-output overlap before
square/finite validation, aggregate reductions, or either final output branch.
It directly reduces scaled entries with compensation. In an n-class matrix,
diagonal entries contribute to summed TN n-1 times, off-diagonal entries n-2
times, and TN + FN equals (n-1) times the total. No per-class raw counts are
formed. A one-class matrix retains NPV zero. Dense count-overflow, zero-total,
binary-multiplicity, and single-class regressions await CLion verification.
Micro confusion specificity rejects scalar-output overlap before square/finite
validation, aggregate reductions, or either final output branch.
It delegates to micro NPV's entry-scaled TN-multiplicity reduction: summed FP
equals summed FN for the full matrix. Validation, zero-denominator, and one-class
conventions match. Dense overflow, zero-total, asymmetric binary, and single-class
regressions cover this connection; CLion execution is pending.
Micro confusion false positive rate rejects scalar-output overlap before
square/finite validation, aggregate reductions, or either final output branch.
It directly reduces scaled off-diagonal entries and the total with compensation.
Summed FP is the off-diagonal sum, and TN + FP equals (n-1) times total; the
one-class case returns zero. Direct division avoids cancellation from computing
one minus specificity. Dense-overflow, tiny-rate, zero-total, binary-multiplicity,
and single-class regressions await CLion execution.
Micro confusion balanced accuracy independently rejects scalar-output overlap
before delegated micro metrics or its final averaging write.
Its final average halves operands separately if their finite sum overflows;
otherwise it sums first to preserve equal subnormal operands. Source regressions
cover dense-count connections, positive/negative finite average overflow, and
the smallest positive subnormal. CLion execution remains pending.
Micro confusion false negative rate rejects scalar-output overlap before
square/finite validation, aggregate reductions, or either final output branch.
It directly reduces scaled off-diagonal entries and total with compensation,
without raw-count APIs or subtraction from recall. Dense-overflow, tiny-rate,
zero/signed-total, and single-class regressions are source-wired; CLion execution
remains pending.
Micro confusion false discovery rate rejects scalar-output overlap before
square/finite validation, aggregate reductions, or either final output branch.
It delegates to micro FNR's scaled, compensated off-diagonal/total reduction:
summed FP and FN contain the same entries, and the validation/zero-denominator
contracts match. This avoids raw-count overflow and cancellation from subtracting
precision from one. Dense-overflow, tiny-rate, asymmetric-aggregation, and
zero/signed-total connection tests await CLion execution.
Per-class confusion MCC rejects scalar-output overlap before delegated counts,
denominator construction, or either final output branch.
Per-class confusion MCC reduces TP, TN, FP, and FN in four compensated buckets,
each with its own entry scale. Counts and marginal sums retain independent binary
exponents through numerator and denominator products, so raw-count
overflow cannot reject an otherwise representable correlation. Macro and weighted
MCC delegate to this path. Added overflowing-count regressions for independence,
perfect correlation, and anticorrelation, pending CLion execution. Numerator and
denominator products now track binary exponents separately through division,
avoiding premature product underflow. Added tiny-marginal perfect-correlation
and positive/negative `1e-200` correlation regressions. Independent count scales
also preserve perfect correlation and anticorrelation with `1e-308` and `1e308`
counts, covered by new source regressions. This is not an exact accumulator:
extreme signed cancellation within one bucket still has floating-point limits.
Per-class confusion informedness independently rejects scalar-output overlap
before delegated recall/specificity or its final subtraction write.
Its three-term evaluation now compensates finite addition/subtraction, retaining
tiny recall or specificity when the other rate is one. Nonfinite rates and
overflowing rate sums preserve ordinary propagation. Nonnegative regressions
cover both rate orderings and weighted integration at 1e-200 and the smallest
positive subnormal. Source-reviewed only; CLion checks remain pending.
Signed follow-up regressions cover tiny negative rates in either ordering,
opposite finite rates near +/-1e308 yielding -1, and opposite infinities
yielding NaN. Each fixture also checks weighted integration; runtime results
remain pending, and no additional algorithm change was needed by source review.
Per-class confusion markedness independently rejects scalar-output overlap before
delegated precision/NPV or its final subtraction write.
Finite three-term evaluation now compensates precision + NPV - 1, retaining
tiny signed rates when the other rate is one. Nonfinite rates and overflowing
rate sums preserve ordinary propagation. Transposed informedness fixtures
cover both rate orderings at +/-1e-200 and the smallest positive subnormal.
Further signed fixtures cover opposite finite rates near +/-1e308 yielding
-1, opposite infinities yielding NaN, and same-sign finite rates with a
genuinely overflowing sum yielding positive infinity. The first two include
weighted integration. No additional algorithm change was needed by source review.
Source-reviewed only; CLion compilation and execution remain pending.
Macro confusion MCC rejects scalar-output overlap before square/finite validation,
per-class reductions, or its final averaging write.
Finite class scores now use two-pass scaled, compensated averaging; nonfinite
scores retain legacy propagation. A nonnegative four-class fixture checks the
small residual in the average of rounded class scores, plus the all-zero branch.
This does not recover precision already lost inside a class score. CLion checks
remain pending.
Weighted confusion MCC rejects scalar-output overlap before square/finite
validation. Support and finite weighted-term sums now use independent
compensation; nonfinite derived terms retain ordinary arithmetic propagation.
Signed diagonal regressions cover positive support-residual acceptance with
a zero numerator and unchanged output on negative/zero-support rejection.
An additional nonnegative four-class fixture checks a tiny weighted numerator
between cancelling larger terms. Rounded class MCCs and row supports yield
an expected aggregate of -1e-40/9. This checks aggregation only, not recovery
of precision already lost within class MCCs or rounded row supports.
The same fixture covers a subnormal aggregate at epsilon=2^-530, allowing one
smallest-subnormal unit of rounding error, and true final underflow at
epsilon=1e-200. Weighted MCC now detects subnormal or zero-rounded finite
products and reconstructs them with exponent-aligned compensated summation;
the existing boundary fixtures exercise that path. A proposed signed overflow
fixture instead reaches the per-class zero-denominator convention after bucket-
count rounding, so it is not evidence of weighted-product overflow.
An undefined-class regression uses finite signed entries and positive total
support, explicitly checking both per-class NaN and weighted NaN propagation.
MCC product-overflow reachability remains unproven by a dedicated fixture; the
generic finite-overflow recovery branch is implemented, but the boundary
coverage above is not a full numerical-range guarantee.
These are source-reviewed only; CLion compilation and execution are pending.
The overlap guard precedes square/finite
validation, support/metric reductions, or its final division write.
It forms supports in a shared maximum-entry domain before numerator and
denominator accumulation, preserving finite scale-invariant weighted MCC even
when a raw row sum overflows.
Macro confusion informedness rejects scalar-output overlap before square/finite
validation, per-class reductions, or its final averaging write.
Finite scores now use two-pass scaled, compensated averaging with division before
rescaling. Nonfinite class-score propagation remains unchanged. Source regressions
cover positive/negative overflowing sums with finite means and the all-zero
matrix's existing `-1` result. CLion verification remains pending.
Weighted confusion informedness rejects scalar-output overlap before square/finite
validation. Support and finite weighted-term sums now use independent
compensation, preserving positive support residuals. Finite metrics producing
nonfinite sums or subnormal/zero-rounded products now use exponent-aligned
compensated recomputation before division. Nonfinite class metrics retain
ordinary propagation. Signed overflowing-product finite-quotient regressions
and positive-infinity class propagation coverage are source-traced only.
An additional four-class diagonal fixture [1, 1e-20, 1e-20, -1] has class
informedness scores all equal to one. Both numerator and total support must
retain 2e-20, yielding a weighted value of one. This source-traced case checks
ordinary compensation independently of the product-range fallback.
Further underflow fixtures isolate supports [a, 1, 0, 0] and scores
[b, 0, 0, 0], checking positive/negative smallest-subnormal results at
a=|b|=2e-162 and true final underflow at a=|b|=1e-200. These source-traced
expectations require the per-class three-term compensation described above;
CLion execution remains pending.
Signed diagonal regressions check the zero-class
convention and unchanged output on negative/zero-support rejection.
Compilation and execution remain pending in CLion. The overlap guard precedes
validation, support/metric reductions, or its final division write.
It forms supports in a shared maximum-entry domain before numerator and
denominator accumulation, preserving finite scale-invariant informedness even
when a raw row sum overflows.
Macro confusion markedness rejects scalar-output overlap before square/finite
validation, per-class reductions, or its final averaging write.
Finite scores now use two-pass scaled, compensated averaging with division before
rescaling. Nonfinite class-score propagation remains unchanged. Transposed
informedness regressions cover positive/negative overflowing sums with finite
means and the all-zero matrix's `-1` result. CLion verification remains pending.
Weighted confusion markedness rejects scalar-output overlap before square/finite
validation. Independent support and finite weighted-term compensation retains
positive support residuals between cancelling unit supports. Finite metrics
with nonfinite sums or subnormal/zero-rounded products trigger exponent-aligned
compensated recomputation before division. Nonfinite class metrics retain
ordinary propagation. Signed overflowing-product finite-quotient regressions
and negative-infinity class propagation coverage are source-traced only.
Additional fixtures recover signed representable quotients from zero-rounded
and nonzero subnormal products. Positive cases use supports [a, a, 0] with the
first two rounded scores near a; negative cases use supports [2a, -a, 0] with
scores near [-a, -a, -1]. They check aggregation of rounded rates, not exact
real-valued markedness. A four-class diagonal fixture separately retains 2e-20 in both
numerator and support, yielding one. Compilation/execution remain pending.
Signed diagonal regressions cover the
zero-class convention and unchanged output on nonpositive-support rejection.
Source-reviewed only; CLion compilation/execution remain pending. Its guard
precedes square/finite
validation, support/metric reductions, or its final division write.
It forms supports in a shared maximum-entry domain before numerator and
denominator accumulation, preserving finite scale-invariant markedness even
when a raw row sum overflows.
Micro confusion informedness independently rejects scalar-output overlap before
delegated micro metrics or its final subtraction write.
Micro confusion markedness independently rejects scalar-output overlap before
delegated micro metrics or its final subtraction write.
Confusion expected accuracy rejects scalar-output overlap before reductions and
normalizes its total and row/column marginals in one maximum-entry-scaled domain
before multiplication, avoiding otherwise finite scale-invariant cases
degenerating to `inf / inf`.
Cohen's kappa independently rejects scalar-output overlap before delegated
observed/expected accuracy or either final output branch.
Per-class confusion Jaccard rejects scalar-output overlap and accumulates the
selected row/column entries as exact signed integers in units of the smallest
subnormal, counting TP once. Carry space covers every addressable entry; separate
positive and negative accumulators preserve cancellation. Division uses the
original numerator and a mantissa/exponent representation of the union, so neither
raw count overflow nor normalization underflow destroys the ratio. This requires
binary doubles with at most 64 significand bits; the union is exact and the final
ratio is rounded floating-point arithmetic. The full MinGW suite passes, including
1,458 signed subnormal ratio cases. A development-only exact-rational oracle also
checked 10,000 compiled-C results within four ULPs. Micro Jaccard's separate
entry-scaled reduction is described below.
Macro confusion Jaccard rejects scalar-output overlap before square/finite
validation, per-class reductions, or its final averaging write.
Finite scores now use two-pass scaled, compensated averaging, dividing before
rescaling and preserving legacy nonfinite-score propagation. Five-class source
regressions cover a finite mean despite raw-sum overflow and an isolated class
retained between cancelling large scores. CLion verification remains pending.
Weighted confusion Jaccard rejects scalar-output overlap before square/finite
validation. Independent support and finite weighted-term compensation retains
positive residuals. Finite metrics producing nonfinite sums or subnormal/zero-
rounded products use exponent-aligned compensated recomputation before final
division; nonfinite class metrics retain propagation. Signed diagonal source
regressions cover residual acceptance and unchanged-output nonpositive-support
rejection. Compilation and execution remain pending in CLion.
Nine-class signed product-range regressions independently control row support,
union residual, and total support. They cover finite weighted quotients near
+/-1e308 despite an overflowing intermediate product, plus propagation of a
genuinely infinite class Jaccard. These expectations are source-traced only.
Three-class underflow fixtures isolate class-zero support a and Jaccard
b/(1+a), with all other class scores zero and total support rounding to one.
They distinguish signed smallest-subnormal results at a=|b|=2e-162 from true
final underflow at a=|b|=1e-200. The earlier diagonal residual regression has
all class scores one and therefore exercises both numerator and support sums.
Its guard precedes validation, support/metric reductions, or its final division write.
It forms supports in a shared maximum-entry domain before numerator and
denominator accumulation, preserving finite scale-invariant weighted Jaccard
even when a raw row sum overflows.
Per-class confusion Fowlkes-Mallows independently rejects scalar-output overlap
before delegated precision/recall or its final square-root write.
It multiplies normalized binary fractions and carries their exponents through
the square root, avoiding loss from dividing both metrics by their maximum.
Unequal-magnitude regressions cover both metric orderings (`1e-308` versus `1e20`)
and signed products. Nonfinite intermediate metrics propagate NaN; negative
finite products retain the square-root domain behavior. CLion execution is pending.
Macro confusion Fowlkes-Mallows rejects scalar-output overlap before
per-class reductions or its final averaging write.
Finite scores now use two-pass scaled, compensated averaging with division
before rescaling; nonfinite scores retain legacy propagation. Four-class source
regressions cover a finite `5e307` mean despite raw-sum overflow, all-zero scores,
and an undefined signed class result. CLion compilation/execution remain pending.
Weighted confusion Fowlkes-Mallows rejects scalar-output overlap before
validation. Support and finite weighted-term reductions now use independent
compensation, retaining positive residuals between cancelling unit supports.
Nonfinite derived terms preserve ordinary propagation. Signed diagonal source
regressions cover positive residual acceptance and unchanged-output rejection
for negative/zero support. Compilation and execution remain pending in CLion.
Finite FM metrics whose weighted products are subnormal or zero-rounded now
trigger exponent-aligned compensated recomputation. A three-class fixture with
support a, precision a/(1+a), recall one, and all other weighted scores zero
recovers sqrt(a/(1+a)) for a=2e-216 and for the smallest positive subnormal.
No reachable overflowing-product fixture was established: after cancelling
the recall denominator, support*FM scales as |TP|*sqrt(support/predicted).
This reachability statement is source-derived, not a formal proof for every
possible matrix dimension. Nonfinite class FM propagation is unchanged.
Its overlap guard precedes
support/metric reductions and forms supports in a shared maximum-entry domain
before weighted accumulation, preserving finite scale-invariant results even
when a raw row sum overflows.
Micro confusion Jaccard rejects scalar-output overlap before aggregate count
reductions. It directly reduces scaled entries with compensation: numerator is
the diagonal, denominator counts diagonal entries once and off-diagonal entries
twice. This avoids per-class FP/FN overflow. Dense-overflow, asymmetric-multiplicity,
tiny-ratio, and zero-denominator regressions await CLion execution.
Micro confusion Fowlkes-Mallows independently rejects scalar-output overlap
before delegated micro precision or its final write. Micro precision equals
recall, so the finite geometric mean is its absolute value. This removes a
duplicate matrix reduction and product arithmetic while retaining signed-input
semantics and NaN propagation for nonfinite ratios. Dense-overflow, asymmetric,
signed/zero/large-ratio tests supplement the existing tiny-metric regression;
CLion execution remains pending.
Per-class confusion Dice rejects scalar-output overlap and scales selected
row/column entries before compensated denominator reduction. TP contributes
twice; raw FP/FN counts and doubled raw TP are never materialized. The unused
TN region does not affect scaling. Added count-overflow regressions across all
classes and macro/weighted callers, unused-region scale isolation, and zero
denominators. Source review only; CLion verification is pending. Micro Dice's
equivalent diagonal/total connection is described below.
Macro confusion Dice rejects scalar-output overlap before per-class reductions
or its final averaging write.
Finite scores now use two-pass scaled, compensated averaging, dividing before
rescaling and preserving legacy nonfinite-score propagation. Five-class source
regressions cover a finite mean despite raw-sum overflow and an isolated class
retained between cancelling large scores. CLion verification remains pending.
Weighted confusion Dice rejects scalar-output overlap before support/metric
reductions. Independent support and finite weighted-term compensation retains
positive cancellation residuals. Finite metrics producing nonfinite sums or
subnormal/zero-rounded products trigger exponent-aligned compensated
recomputation before division; nonfinite class metrics retain propagation.
Signed diagonal source regressions cover simultaneous numerator/support
residuals and unchanged-output nonpositive-support rejection. CLion checks
remain pending. Nine-class signed regressions cover positive/negative
overflowing weighted products with finite quotients near +/-5e307 and genuinely
infinite class Dice propagation. Three-class fixtures isolate support a and
rounded Dice b, checking signed recovery from subnormal products at 2e-162 and
zero-rounded products at 1e-200. These are source-traced expectations; CLion
execution remains pending. Its overlap guard precedes support/metric
reductions and forms supports in a shared maximum-entry domain before weighted
accumulation, preserving finite scale-invariant results even when a raw row sum
overflows.
Micro confusion Dice rejects scalar-output overlap before aggregate count
reductions by delegating to micro precision's scaled, compensated diagonal/total
reduction. Summed FP equals summed FN, so the factor of two cancels exactly in
the formula. This avoids per-class raw-count overflow and redundant arithmetic.
Dense-overflow, asymmetric-aggregation, tiny-ratio, and zero/signed-ratio connection
regressions await CLion execution.
Per-class confusion prevalence rejects scalar-output overlap and accumulates its
actual-row count and matrix total in one maximum-magnitude-scaled domain,
preserving finite scale-invariant results when the raw total would overflow.
Both sums now have independent compensation to retain signed-cancellation
residuals. Source tests cover positive total acceptance, the macro connection,
a small row numerator, and unchanged-output rejection of nonpositive totals.
CLion verification remains pending; arbitrary dynamic-range exactness is not guaranteed.
Per-class confusion detection rate rejects scalar-output overlap and evaluates
the diagonal TP and full matrix total in one maximum-magnitude-scaled domain,
preserving finite scale-invariant results when the raw total would overflow.
The total now uses compensated summation to retain signed-cancellation residuals.
Source regressions cover a positive residual and macro connection, plus unchanged
output on negative/zero-total rejection. CLion verification remains pending.
Per-class confusion detection prevalence rejects scalar-output overlap and
accumulates its predicted-column count and matrix total in one
maximum-magnitude-scaled domain when raw totals would overflow.
Both sums now have independent compensation to retain signed-cancellation
residuals. Transposed prevalence regressions cover positive total acceptance,
the macro connection, a small column numerator, and unchanged-output rejection
of nonpositive totals. CLion verification remains pending.
Per-class confusion lift independently rejects scalar-output overlap before
delegated precision/prevalence reductions or either final output branch.
Macro confusion prevalence rejects scalar-output overlap before total validation
or its final write. It validates the positive total with scaled, compensated
summation, then uses the row-partition identity `1 / class_count`. This avoids
forming class ratios that can overflow or lose cancellation residuals and reduces
the scan cost from per-class matrix reductions to O(n^2). Source regressions cover
signed cancellation, unrepresentable intermediate ratios, and unchanged-output
nonpositive-total rejection. CLion verification remains pending.
Macro confusion detection rate validates scalar-output disjointness and reduces
scaled trace and total directly with separate compensated sums. Exponent-aware
division includes class_count before restoring magnitude, avoiding overflowing
individual ratios and trace/total intermediates when the mean fits. Source tests
cover finite aggregate range, cancelling overflowing class ratios, and unchanged
output on nonpositive-total rejection. CLion verification remains pending.
Macro confusion detection prevalence delegates to macro prevalence: column and
row totals partition the same positive matrix total, giving `1 / class_count`.
This shares alias, shape, finiteness, and compensated positive-total validation
without forming potentially overflowing individual ratios. Dedicated regressions
cover cancellation, overflowing ratios, and unchanged-output nonpositive-total
rejection. CLion verification remains pending.
Weighted confusion detection rate rejects scalar-output overlap before
support/metric reductions and forms supports in a shared maximum-entry domain
before weighted accumulation, preserving finite scale-invariant results even
when a raw row sum overflows. Independent support and finite weighted-term
compensation preserves cancellation residuals. Finite class rates whose direct
weighted products overflow, become subnormal, or round to zero are recomputed
in an exponent-aligned domain before the final division; nonfinite rates retain
ordinary propagation. Four-class signed fixtures cover cancelling overflowing
products with finite quotients near +/-1e308. Three-class fixtures cover signed
subnormal boundaries and true final underflow. These expectations are
source-traced; CLion execution remains pending.
Weighted confusion detection prevalence rejects scalar-output overlap before
support/metric reductions and forms supports in a shared maximum-entry domain
before weighted accumulation, preserving finite scale-invariant results even
when a raw row sum overflows. Independent compensated support and finite
weighted-term reductions preserve signed residuals. Exponent-aligned
recomputation covers finite products that become nonfinite, subnormal, or zero
before the final division, while nonfinite class metrics keep their propagation
behavior. Source fixtures cover simultaneous support/product cancellation,
signed subnormal boundaries, and true final underflow; CLion execution remains
pending.
Weighted confusion prevalence rejects scalar-output overlap before
support/metric reductions and forms supports in a shared maximum-entry domain
before weighted accumulation, preserving finite scale-invariant results even
when a raw row sum overflows. Independent compensated support and finite
weighted-term sums retain positive total-support residuals. The shared exponent-
aligned fallback handles finite nonrepresentable, subnormal, or zero-rounded
products, while nonfinite class prevalence keeps ordinary propagation. Signed
diagonal fixtures cover a `1e-20` positive-support residual, unchanged-output
nonpositive-support rejection, and a minimum-subnormal total producing positive
infinity. CLion execution remains pending.
Micro confusion prevalence rejects scalar-output overlap, accumulates actual and
total counts in a shared maximum-magnitude-scaled domain, and divides by the
class count only after their ratio to avoid denominator-product overflow.
Micro confusion detection rate rejects scalar-output overlap, accumulates trace
and total in a shared maximum-magnitude-scaled domain, and divides by the class
count only after their ratio to avoid denominator-product overflow.
Micro confusion detection prevalence rejects scalar-output overlap, accumulates
predicted and total counts in a shared maximum-magnitude-scaled domain, and
divides by the class count only after their ratio.
Frobenius normalization scales finite elements by their maximum magnitude before
norm accumulation and division, remaining valid when the unscaled norm exceeds
the scalar range.
Row-sum matrix normalization uses per-row maximum-magnitude scaling and
compensated summation, preflights every row, then divides in the scaled domain;
every result is preflighted for finiteness, and failure leaves all rows unchanged.
Column-sum normalization mirrors the same scaled compensated reduction,
finite-output preflight, and whole-matrix atomic failure behavior by column.
Preserved vector nonzero counting rejects count-output overlap before scanning,
including successful-empty handling, and leaves input storage unchanged.
Preserved vector zero counting applies the same complete count-output range gate
before scanning while retaining successful-empty behavior.
Preserved vector sparsity rejects scalar-output overlap before its empty-input
gate and zero-count reduction, preserving output on rejection.
Preserved vector density rejects scalar-output overlap before its empty-input
gate and nonzero-count reduction, preserving output on rejection.
Preserved vector positive counting rejects count-output overlap with vector
metadata or complete data storage before scanning.
Preserved vector negative counting applies the same complete count-output range
gate before scanning, including for successful empty-vector calls.
Preserved cosine similarity rejects scalar-output overlap with either input's
metadata or complete data storage before its delegated reductions.
Preserved cosine distance applies the same two-input output-range gate before
delegating similarity and writing its transformed scalar result.
Preserved vector MAE rejects scalar-output overlap with either input object or
complete data range before validation and absolute-error reduction.
Preserved vector MSE applies the same two-input scalar-output range gate before
finite validation and squared-error reduction. Per-difference scaled square
accumulation avoids overflow without erasing errors beside large equal values.
Preserved vector RMSE applies its own two-input output-range gate before
its direct per-difference scaled reduction and final scalar write.
Preserved one-hot class-index extraction rejects index-output overlap with the
vector object or complete data storage before semantic validation and scanning.
Preserved strict-above counting rejects count-output overlap with vector
metadata or complete data storage before threshold scanning.
Preserved strict-below counting applies the same complete count-output range
gate before threshold scanning and successful-empty output.
Preserved strict-above fraction rejects scalar-output overlap before its empty
gate, delegated count, and final ratio write.
Preserved strict-below fraction applies the same scalar-output range gate before
its empty check, delegated count, and final ratio write.
Preserved tolerance-based equality counting rejects overlapping count outputs
and NaN tolerance before finite-input validation and scanning.
Preserved vector tolerance equality uses an ordered nonnegative check so NaN
tolerance cannot turn unequal finite vectors into a reported match.
Preserved sum-to-one tolerance validation explicitly rejects NaN before its
finite-vector scan and delegated sum reduction.
Preserved probability-distribution validation rejects NaN tolerance before its
nonempty, finite, nonnegative, and sum-to-one checks.
Preserved tolerance containment rejects NaN tolerance before target and vector
finiteness validation and its element scan.
Preserved exact first-index lookup rejects index-output overlap before its empty
gate and scan, preserving output on missing and empty rejection.
Preserved tolerant first-index lookup rejects index-output overlap and NaN
tolerance before its empty, finite, and element-match checks.
Preserved exact-value counting rejects count-output overlap with vector metadata
or complete data storage before its scan and successful-empty write.
Preserved exact last-index lookup rejects index-output overlap before its empty
gate and reverse scan, preserving output on missing and empty rejection.
Preserved tolerant last-index lookup rejects index-output overlap and NaN
tolerance before its empty, finite, and reverse-match checks.
Preserved NaN counting rejects count-output overlap with vector metadata or
complete data storage while permitting nonfinite input classification.
Preserved infinity counting applies the same complete count-output range gate
while retaining classification of both positive and negative infinity.
Preserved nonfinite counting rejects count-output overlap while retaining mixed
NaN and signed-infinity classification and successful-empty behavior.
Preserved squared L2 norm rejects scalar-output overlap before accumulation and
now has direct normal, overlap, and successful-empty contract coverage.
Preserved L2 norm applies its own scalar-output range gate before delegated
squared norm and now has direct normal, overlap, and empty coverage.
Preserved squared L2 distance rejects scalar-output overlap with either input
and now has direct normal, four-range, and successful-empty coverage.
Preserved L2 distance applies its own two-input output-range gate before
delegated squared distance and now has direct complete contract coverage.
Preserved vector element reads reject scalar-output overlap with metadata or
complete data storage and preserve output on out-of-range rejection.
L2 norm uses iterative `hypot` accumulation, avoiding intermediate square
overflow when the representable mathematical norm is finite.
In-place L2 normalization divides by the input maximum magnitude before norm
accumulation, so finite vectors remain normalizable even when their unscaled L2
norm exceeds the scalar range; validation completes before mutation.
Cosine similarity scales each finite input by its maximum magnitude before dot
and norm accumulation, avoiding `Inf / Inf` and tiny-value underflow artifacts.
L2 distance uses iterative `hypot` over component differences, avoiding
intermediate square overflow when the representable distance is finite.
MAE represents each finite absolute difference as a scale and bounded factor,
then accumulates those factors against a running maximum error magnitude. This
avoids opposite-sign subtraction and raw-sum overflow when the mean is finite.
RMSE represents each actual finite difference as a scale and bounded factor,
then accumulates squared factors against the maximum difference magnitude. This
avoids overflow without erasing small errors beside large equal components.
`TEZ1` loading consumes exactly the declared fixed-layout tensors; truncation,
non-finite parameters, read errors, close errors, and trailing bytes are fatal.
`TEZ1` saving similarly rejects non-finite parameters before any filesystem
write or destination replacement.
Top-k filtering accepts only finite raw logits and validates scratch allocation
size before sorting, then emits `-INFINITY` masks for softmax consumption.
Uniform parameter initialization requires a finite ordered interval and is
atomic for invalid-bound rejection with respect to both RNG and destination.
LayerNorm requires finite activations, affine parameters, and upstream
gradients; invalid numeric input is rejected before output mutation.
Causal attention likewise requires finite Q/K/V and upstream gradients before
allocating scratch state or producing attention/gradient outputs.
Optimizer updates require finite parameters and gradients, plus finite Adam
moments, and perform these checks before all model/state mutation.

A `(B, ctx)` batch of context bytes flattens to `B*ctx` embedding-lookup
indices; the resulting `(B*ctx, d_embed)` output is *reinterpreted* as
`(B, ctx*d_embed)` for the first matmul rather than physically reshaped --
row-major `(B*ctx, d_embed)` and `(B, ctx*d_embed)` are the same flat byte
layout when indices are ordered row-major `(b, position)`, so this is a
free relabeling of `rows`/`cols`, not a data-movement operation.

MS5 is complete: the struct, its init/free/validity contract,
`ml_model_activations` (alloc/free), `ml_model_forward`,
`ml_model_gradients` (alloc/zero/free), `ml_model_backward`, and
`ml_model_apply_gradients` (plain SGD: `param -= lr * grad`, via
`mat_axpy_inplace` for matrix parameters and a small loop for the raw
`f32*` bias arrays, which `mat_axpy_inplace` doesn't cover since it only
operates on `mat_t`). Verified end-to-end: one SGD step on a real batch
measurably reduces the loss, in addition to each piece's own unit tests.

`ml_model_backward` composes existing `top_tensor` primitives: transpose +
matmul for each weight gradient, `mat_relu_backward`, `mat_bias_grad_rowwise`,
and `mat_embedding_backward` (explicitly zeroing `d_embedding` first, since
that primitive only knows how to scatter-add -- see its doc comment). It
always produces a fresh, non-accumulated gradient each call; `ml_model_gradients_zero`
is a separate utility, not a required precondition.

Backward pass correctness is verified by **numerical gradient checking**
(central finite differences vs. the analytic gradient, eps=1e-3,
tolerance=5e-2) rather than a hand-computed known-answer test. A hand
computation was tried first for the forward pass and worked because the
math was small; for backward, the 256-wide softmax makes hand computation
impractical and error-prone (exactly the kind of arithmetic that produced
bugs in the forward test's *own* expected values, twice). The gradient
check was verified by fault injection: skipping the ReLU mask in the
backward pass (using the pre-mask gradient instead of `mat_relu_backward`'s
output) was caught immediately.

Two real bugs were caught by the known-answer forward-pass test before it
was even fully correct itself: the test initially left `w2` columns 2..255
at their random init values instead of zeroing them (so an "expect column
2 to be exactly 0" assertion failed against noise, not the implementation);
and a negative test tried to pass a too-short context buffer against
activations allocated for a larger batch, which is a buffer over-read
`ml_model_forward` has no way to detect (it has no length parameter for
`context_bytes`, only `act->batch * model->ctx` as the implied contract) --
fixed by testing a genuinely detectable mismatch (activations allocated
against one model, forward called with a different model) instead.

## Training loop wiring (ml_train.h / ml_train.c)

Orchestration layer above `ml_model`/`top_dataset`, wiring the CLI config
into an actual training context. `ml_train_context` owns the loaded
dataset, independent `train_rng` and `eval_rng` streams (derived from
`cfg->seed`, truncated to `uint32_t` -- see the header doc comment), and the
model (sized from `cfg->ctx`/`d_embed`/`h_dim`). Weight initialization and
training batches consume only `train_rng`; validation batches consume only
`eval_rng`, so changing `eval_every` cannot change the trained parameters.
The train/validation split fraction (0.9) is not a CLI flag; it's a documented
default in `ml_train.h` since there's no user-facing need for it yet.

Being built incrementally the same way MS5 was: `ml_train_setup` (load +
split + seed + init), `ml_train_run` (the core step loop), and
`ml_train_eval_loss` (samples one batch from the validation split, forward
+ softmax + cross-entropy, no backward/no update) are all done and tested.
`ml_train_run` calls `ml_train_eval_loss` every `cfg->eval_every` steps and
prints `step N/steps | train_loss X | val_loss Y`; an eval failure (e.g.
empty validation split) is diagnostic-only and does not abort training.
Checkpointing (`ml_model_save_checkpoint`/`ml_model_load_checkpoint` in
`ml_model.h`/`.c`, deliberately placed there rather than in `ml_train.c`
since it's model-state serialization, the same category as init/free, not
training orchestration) is done. Binary format: a fixed 20-byte header
(magic, version, ctx, d_embed, h_dim as raw `uint32_t`/`int32_t`) followed
by the five parameter buffers as raw `f32` in a fixed order (embedding,
w1, b1, w2, b2), platform-native byte order -- no cross-platform
portability requirement exists for this project, the same assumption
`top_dataset` already makes for its own byte I/O. Load re-derives every
buffer's length from the header rather than trusting file size, and
rejects non-finite (NaN/Inf) values as a corrupt-file signal. Loading is
transactional: data is read into a temporary model and replaces an empty or
already-valid destination only after complete validation. A malformed
checkpoint leaves the destination unchanged, and a successful replacement
frees the previously owned model instead of leaking it.
`ml_train_run` calls save every `cfg->save_every` steps when
`cfg->ckpt_path` is set, non-fatal on failure (same policy as eval
reporting). Saves exclusively create a same-directory staging file, skipping
existing candidates rather than truncating them. Concurrent writers own separate
files, with the last successful replacement winning. Windows replacement retries
sharing/access conflicts up to 16 times, separated by 1 ms; persistent errors
still fail and clean up only the caller's staging file. The full checkpoint is
written, flushed, and closed before the temporary file replaces the destination
using the platform replacement primitive. A failed write/flush/close/replace
removes the temporary file rather than truncating the prior checkpoint.

`ml_train_setup` also **resumes** from an existing checkpoint: if
`cfg->ckpt_path` is set and a file already exists there, it's loaded via
`ml_model_load_checkpoint` instead of fresh-initializing, and the
checkpoint's own `ctx`/`d_embed`/`h_dim` must exactly match `cfg`'s values
-- a mismatch is rejected, not silently resolved either way. This is the
*opposite* authority policy from `ml_generate` (where the checkpoint's
shape wins over `cfg->ctx`): at inference time the checkpoint IS the
model, so `cfg`'s hyperparameters are irrelevant noise, but at training
time `cfg`'s hyperparameters are what the user is actively asking to
train, so a shape mismatch against an existing checkpoint is a real user
error worth surfacing. No new CLI flag was added -- resuming is automatic
based on whether `cfg->ckpt_path` already has a file on disk. Verified
both by unit test (loaded params identical to what was saved, not fresh
random values) and manually through the real CLI: trained 100 steps to
loss 4.34, then ran `train` again with the same `--ckpt` path -- the
second run's step-25 loss (3.95) was already well below where a fresh
model would start (~5.5, the byte-level 256-way random-guess baseline),
continuing down to 3.30 by step 100.

`engine_runner`'s `train` CLI mode (`tools/runner/main.c`,
`run_train_mode`) now calls `ml_train_setup` then `ml_train_run` for real
instead of printing "NOT IMPLEMENTED YET" -- `train` is a working feature.
Verified manually end-to-end (this glue code has no dedicated unit-test
harness of its own, unlike everything below it): ran the real CLI binary
against a real text file, confirmed dataset/model init printed correctly,
eval and checkpoint reporting fired at the right steps, the checkpoint
file's size matched the format's byte-for-byte math exactly (20-byte
header + parameter floats), and the failure path (nonexistent data file)
produced a clear error message with exit code 1.

Checkpoint tests were fault-injected twice: removing the finite-value
check (caught by a test that corrupts one float to NaN post-save), and an
off-by-one in the save-cadence condition (caught by a test that trains for
an exact multiple of `save_every` and confirms the on-disk checkpoint
matches the *final* in-memory model, not one step behind it).

`ml_train_eval_loss`'s test deliberately builds a dataset where the train
split (first 90%) is a constant `'a'` pattern and the validation split
(last 10%) is a constant but *different* `'b'` pattern -- after training,
a correct implementation shows val_loss clearly worse than train_loss
(genuinely unseen distribution), while an implementation that accidentally
samples from train instead of val would show anomalously *low* val_loss
matching train's. Fault-injecting exactly that swap (`is_train=1` instead
of `0`) was caught immediately, confirming the test discriminates the two
cases rather than just checking "loss is a number."

`ml_train_run` explicitly checks `cfg->ctx == tc->model.ctx` before
running, even though the model was built from `cfg` in `ml_train_setup` --
this guards against a caller passing a *different* cfg to `_run` than was
used for `_setup`, which `ml_model_forward` has no way to detect on its
own (its `context_bytes` parameter carries no length).

`ml_train_run`'s "does it actually reduce loss" test uses a repeating
4-byte pattern (`"abcd"` repeated), not random bytes -- random bytes have
no learnable structure, so a broken training loop and a working one would
look statistically identical against them. The pattern gives real signal:
fault-injecting a skipped gradient-update step (forward/backward run fine,
weights just never change) was caught immediately by the loss-reduction
assertion.

This stage carries more real bug risk than MS4/MS5 (state management, file
I/O, CLI argument flow) rather than pure math, so verification stays as
strict as before: fault injection confirmed real bugs get caught, including
one instructive negative result -- removing `ml_train_setup`'s own
`d_embed > 0` check didn't cause a test failure, because `ml_model_init`
independently validates the same thing downstream. That's defense-in-depth
working as intended, not a test gap; the follow-up fault injection (skipping
the train/split step, which has no downstream backstop) confirmed the tests
do catch real, uniquely-local bugs.

## Inference (ml_infer.h / ml_infer.c)

New file, mirroring the existing `ml_model` (math) / `ml_train` (training
orchestration) split with a parallel `ml_infer` (inference orchestration)
-- kept separate from `ml_train.c` rather than folded in, so each file
stays focused on one concern.

`ml_generate` loads a checkpoint (the checkpoint's own `ctx`, not
`cfg->ctx`, is authoritative -- same principle as `ml_model_load_checkpoint`
itself), seeds the context window from the trailing bytes of `cfg->prompt`,
and autoregressively generates `cfg->steps` bytes: forward -> top-k mask
(`cfg->topk`) -> centered temperature division -> softmax -> sample,
sliding the context window forward each step. A prompt shorter than the
checkpoint's `ctx` is rejected rather than padded -- this project has no
reserved "padding" byte (every byte 0..255 is real vocabulary), so padding
would inject a synthetic byte the model was never told isn't real data;
requiring a long-enough prompt is simpler and avoids that ambiguity. Output
goes through a caller-supplied buffer, not printed directly, so it's
testable without stdout scraping.

Temperature scaling subtracts the retained row maximum, then divides in
double precision. This avoids overflowing a reciprocal or a common logit
offset. Values below float range become `-INFINITY`, which softmax treats as
zero mass. Top-k runs before scaling so rounding at extreme temperatures
cannot introduce new ties and admit previously excluded tokens. Regression
tests cover positive temperatures from the smallest double subnormal through
`DBL_MAX`, cold unrestricted sampling, and invariance to a common `FLT_MAX`
logit offset. Ordinary seeded sampling remains deterministic, though rounding
changes can alter historical generated sequences.

Tested with a behavioral check, not just shape/plumbing tests: a tiny
model trained on a strongly repeating `"abcd"` pattern, then generated
from with `topk=1` (effectively greedy decoding) starting from the prompt
`"abcd"`, produces a majority match against the expected `"abcdabcd"`
continuation. Fault-injected the piece that makes generation actually
*autoregressive* -- skipping the context-window slide so every step saw
identical input -- and the pattern-match test caught it immediately (the
model just kept repeating instead of cycling through the pattern).

`engine_runner`'s `infer` CLI mode (`tools/runner/main.c`,
`run_infer_mode`) now calls `ml_generate` for real and prints the prompt
followed by the generated continuation, instead of "NOT IMPLEMENTED YET"
-- `infer` is a working feature, at parity with `train`. Verified manually
end-to-end the same way `train` was: trained a real tiny model via
`engine_runner train` against a real text file (loss dropped 5.3 -> 2.3
over 300 steps), then ran `engine_runner infer --ckpt ... --prompt "the
quick brown fox" --steps 60 --temp 0.7 --topk 5` against the saved
checkpoint and got real generated text echoing the prompt and reflecting
the training corpus's vocabulary (word fragments like "the", "fox", "bri",
"toi" -- rough but genuine structure, consistent with such a tiny model
trained briefly). Also verified both failure paths through the real CLI:
a missing checkpoint and a too-short prompt each produced a clear error
message and exit code 1.

## Optimizer: SGD (default) and Adam

`ml_model_apply_gradients` (plain SGD) remains the default and its
behavior is unchanged. `ml_adam_state` (in `ml_model.h`/`.c`, alongside
`ml_model_gradients` since it's the same category -- per-parameter
buffers sized from the model's shape) holds Adam's first/second-moment
moving averages (`m`/`v`, one pair per parameter array, mirroring
`ml_model_gradients`'s own field layout exactly) plus a step counter for
bias correction. Alloc/free/validity follow the identical contract
`ml_model_gradients` already established.

Fault injection here surfaced a defense-in-depth case worth naming
rather than treating as a failure: the first version of the shape-mismatch
test varied `h_dim` between two models, which happens to change both
`w1`'s and `w2`'s shape -- so breaking only the `w1` check in
`ml_adam_state_is_valid` still passed the test, because `w2`'s
still-intact check caught the same mismatch. Fixed by varying `ctx`
instead (which affects only `w1.rows`, leaving embedding/w2/b1/b2
identical), isolating the check the test actually claims to verify.

`ml_model_apply_gradients_adam` implements the standard update (one
shared `adam_update_array` helper reused for every parameter array,
matrices and biases alike, since the per-element math is identical
regardless of shape). Verified with a hand-computed known-answer test:
on the very first step from zero-initialized moments, Adam's bias
correction makes `m_hat == grad` and `v_hat == grad^2` exactly, so the
update collapses to `lr * sign(grad)` -- a real property of the algorithm,
not a coincidence, and exactly why it's a clean hand-checkable case
(param `1.0` with `grad=0.5` lands at `~0.9` after one step with
`lr=0.1`). Fault-injected an off-by-one in the bias-correction exponent
and confirmed it's caught precisely.

CLI flags: `--optimizer sgd|adam` (default `sgd`), `--beta1`/`--beta2`
(each validated to the open interval `(0,1)`, not just `> 0` --
`ml_cli_parse_double_value` only enforces a lower bound, so the upper
bound is a manually-added check specific to these two flags), `--eps`
(`> 0`). Parsed only in `train` mode's branch, not the shared
`ml_cli_parse_common_option`, since `infer` does no training and these
flags don't apply there. Fault-injected the manually-added upper-bound
check specifically (the one piece `ml_cli_parse_double_value` itself
doesn't cover) and confirmed it's caught, not silently passing through.

`ml_train_context` carries an `ml_adam_state` field unconditionally, but
`ml_train_setup` only allocates it when `cfg->optimizer` selects Adam --
left empty (unallocated) for the default SGD case, so nothing is wasted
for the common path. `ml_train_run` branches per-step on `cfg->optimizer`
between `ml_model_apply_gradients` and `ml_model_apply_gradients_adam`.
Resuming a checkpoint with Adam selected always starts with fresh (zeroed)
Adam moments, since `ml_model_save_checkpoint` only persists model
parameters, not optimizer state -- a documented, deliberate scope
boundary, not an oversight. Verified the SGD default path is
byte-for-byte unaffected: every existing SGD-based test (unit and
end-to-end) passed completely unmodified after this change. Fault
injection swapped the optimizer branch condition (the exact "SGD
accidentally calls Adam or vice versa" scenario) and it was caught
immediately and decisively -- two tests failed at once, since a broken
default path cascades into anything built on top of it.

Verified manually end-to-end through the real compiled CLI: trained the
same corpus twice, once with default SGD and once with `--optimizer adam
--beta1 0.9 --beta2 0.999 --eps 0.00000001`. Both ran to completion with
exit code 0; Adam converged to a notably lower loss on this run (1.43 vs
2.97 at 200 steps) -- a plausible, expected outcome on a small corpus, not
just "didn't crash." Also confirmed the real CLI rejects an invalid
`--optimizer` value (exit code 1, usage printed, listing the new flags).

## Transformer architecture rewrite (new parallel path alongside the MLP)

User-authorized rewrite toward an attention-based, multi-layer architecture
("big LLM" fundamentals), added as a **new parallel path** rather than a
replacement. `ml_transformer.h`/`.c` own model/workspace/forward/backward and
optimizer contracts; dedicated train, checkpoint and inference modules own the
runtime path. `--arch mlp|transformer` defaults to `mlp` and dispatches either
pipeline explicitly. The existing MLP (`ml_model.h`/`.c`) stays fully working;
existing checkpoints keep loading exactly as before.

Target shape: decoder-only causal transformer -- token embedding + learned
positional embedding -> N blocks of (LayerNorm -> causal self-attention ->
residual -> LayerNorm -> feedforward -> residual) -> final LayerNorm ->
output projection to 256 logits. Single-head attention for v1 (multi-head
is a later, separately-scoped extension). Causal masking is mandatory.
The transformer checkpoint uses magic `TEZT`, version 1, so an old MLP `TEZ1`
checkpoint fails to load into the transformer path rather than being silently
misinterpreted.

Transformer v1 fixes the remaining choices so implementation does not make
them implicitly: pre-normalization blocks; `epsilon = 1e-5`; one attention
head with `d_head == d_model`; separate bias-free Q/K/V/attention-output
projection matrices; a two-layer feedforward using the existing ReLU primitive
with biases on both feedforward projections; no dropout; an untied vocabulary
output matrix plus output bias; byte vocabulary size 256; and learned absolute
positions up to `max_seq_len`. These are correctness-reference choices, not a
claim that each is optimal at scale. Multi-head attention, RoPE, GELU/SwiGLU,
dropout, and weight tying require later explicit decisions and checkpoint
versioning where they change stored parameters.

Work proceeds bottom-up: primitives (TR1), dispatch (TR2), then the end-to-end
TR3 vertical slice. The former parameter-only TR3 is now TR3-A. TR3-B through
TR3-I add workspace, block/model forward, backward, optimizer/training,
checkpoint/resume, inference, and aggregate acceptance. That vertical slice is
now implemented and locally verified; the old TR4-TR9 labels are obsolete for
v1 status purposes.

### LayerNorm (top_tensor.h / top_tensor.c)

`mat_layernorm_rowwise(out, x, gamma, beta, epsilon)` -- row-wise LayerNorm:
per row, normalize to zero mean / unit (population) variance, then apply a
learned per-column affine transform (`gamma`/`beta`, length `x.cols`,
matching the existing bias convention used by `mat_add_bias_rowwise`).

- **Out-of-place, not in-place.** The transformer backward pass needs the
  pre-normalization input `x`; the backward function recomputes `mu`/`rstd`
  from `x` directly (an O(cols) recomputation per row) rather than the
  forward call caching them separately, which keeps the forward signature
  simple and avoids a bespoke "cache" struct.
- `epsilon` is a required caller-supplied parameter (must be `> 0`), not a
  built-in constant -- it exists specifically to keep `rstd` finite when a
  row is constant (`var == 0` exactly). Verified with a dedicated
  constant-row test (all-finite output, no NaN) plus a fault-injection pass
  that removed the `epsilon > 0` guard and confirmed the rejection test
  fails as expected.
- Known-answer test uses a tiny `epsilon` (`1e-8`) so the hand-computed
  expected values (ignoring epsilon's negligible perturbation) match within
  the standard `1e-5` `near_f32` tolerance.

`mat_layernorm_rowwise_backward(dx, dgamma, dbeta, x, gamma, dy, epsilon)` --
standard LayerNorm backward derivation:
```
dxhat[c] = dy[c] * gamma[c]
dx[c]    = rstd * (dxhat[c] - mean(dxhat) - xhat[c] * mean(dxhat[c] * xhat[c]))
dgamma[c] = sum_r dy[r,c] * xhat[r,c]
dbeta[c]  = sum_r dy[r,c]
```
`dgamma`/`dbeta` are **overwritten**, not accumulated -- matching
`mat_bias_grad_rowwise`'s convention for a column-wise batch reduction
(unlike `mat_embedding_backward`'s scatter-add accumulation, which exists
for a different reason: repeated indices within one call).

Verified by numerical gradient checking (finite differences), not a
hand-derived known-answer test -- the `mean(dxhat)` and
`mean(dxhat*xhat)` correction terms come from `mu`/`var` themselves being
functions of every element in the row, making a hand computation easy to
get subtly wrong. The check uses the standard trick for gradient-checking
an arbitrary-upstream-gradient backward function: treat
`L = sum(layernorm(x,gamma,beta) .* dy_fixed)` as a scalar loss and compare
its finite-difference gradient (perturbing each `x`/`gamma`/`beta` entry by
+-1e-3, tolerance 5e-2) against the analytic output, mirroring the
technique MS5 used for `ml_model_backward`. Fault-injection: corrupted the
`mean(dxhat)` correction term (scaled it by `x.cols`, a bug subtle enough
to still compile cleanly) and confirmed the gradient-check test failed;
reverted.

### Generic softmax backward (top_tensor.h / top_tensor.c)

`mat_softmax_rowwise_backward(dx, y, dy)` -- the softmax-Jacobian-vector
product, added as its own standalone primitive (mirroring
`mat_relu_backward`'s `(dx, y, dy)` calling convention) rather than being
inlined into attention's backward pass. The codebase already had a fused
`mat_softmax_cross_entropy_backward` for the one place softmax previously
fed into a loss, but attention needs softmax's backward with an arbitrary
upstream gradient (the attention weights feed into `A @ V`, not a loss).
Formula: `dx[r,c] = y[r,c] * (dy[r,c] - sum_k y[r,k]*dy[r,k])`. The operation
is out-of-place, rejects destination/input aliasing, and validates both inputs
as finite before modifying the destination. Verified with a hand-computed
known-answer test (simple enough to derive by hand, unlike LayerNorm's coupled
terms) plus invalid-shape, alias, and non-finite-input rejection tests.
Fault-injection: flipped the correction term's sign; confirmed the
known-answer test caught it; reverted.

### Causal self-attention (top_tensor.h / top_tensor.c)

`mat_causal_self_attention(out, q, k, v)` -- single-sequence (2D) scaled
dot-product attention with a mandatory causal mask:
```
S = (Q @ K^T) / sqrt(d_head)
S[i,j] = -INFINITY for j > i        (position i cannot see the future)
A = softmax_rowwise(S)
out = A @ V
```
Operates on one sequence at a time (mat_t is strictly 2D, so no built-in
batch dimension -- same convention as `mat_matmul`); the model layer will
loop over the batch dimension once that work starts. A shared static
helper `compute_causal_attention_weights` computes `A` and is reused by
both the forward call and the backward call (below), rather than
duplicating the mask+softmax logic.

Named "self" because this project only ever calls it with Q/K/V derived
from the same normalized input, but the primitive itself doesn't assume
that -- nothing prevents future cross-attention use.

Tested with a hand-computable known-answer case (seq_len=2, d_head=1) plus
a dedicated causal-masking property test: run attention twice with
identical Q and identical K/V at every position except a "future" position
relative to two earlier rows, and confirm those earlier rows' outputs are
bit-for-bit identical between runs (while the future row's own output
*does* differ, ruling out a vacuously-passing no-op implementation).
Fault-injection: relaxed the mask condition by one position (`j > i + 1`
instead of `j > i`); confirmed the known-answer test caught it; reverted.

`mat_causal_self_attention_backward(dq, dk, dv, q, k, v, dout)` -- standard
attention backward, recomputing `A` internally (same recompute-not-cache
policy as LayerNorm's backward) rather than requiring the forward call to
have cached it:
```
dV = A^T @ dout
dA = dout @ V^T
dS = softmax_backward(A, dA)          (mat_softmax_rowwise_backward; zero
                                        at every causally-masked position
                                        for free, since A is zero there)
d_raw_scores = dS / sqrt(d_head)
dQ = d_raw_scores @ K
dK = d_raw_scores^T @ Q
```
Verified via the same scalar-loss numerical-gradient-check trick used for
LayerNorm's backward (`L = sum(attention(q,k,v) .* dout_fixed)`), checking
every entry of dQ, dK, and dV against finite differences. Fault-injection:
dropped the transpose before the dK matmul (`d_scores` instead of
`d_scores_t` -- shapes still happen to match since both are square, so
this compiles cleanly and would only be caught by a real correctness
check); confirmed the gradient-check test caught it; reverted.

This was phase 1 of the transformer rewrite (the reusable math lives in
`top_tensor`). The model-level vertical slice has since landed under the
expanded TR3 contract described below and in
`TR3_END_TO_END_EXECUTION_PLAN.md`.

## Transformer parameter lifecycle (ml_transformer.h / ml_transformer.c, TR3-A)

TR3-A defines, allocates, initializes, validates and frees transformer
parameters. It is a verified component, not completion of overall TR3. The
full runtime layouts and ordered public contracts are specified before code in
`TR3_END_TO_END_EXECUTION_PLAN.md`.

**Parameter groups** (`d` = d_model, `F` = d_ff, `N` = n_layers,
`S` = max_seq_len; row-major, matrices stored `in x out` so `y = x * W`):
token embedding `256 x d`; positional embedding `S x d`; per block, N times:
LN1 gamma/beta (`d` each), `W_Q`, `W_K`, `W_V`, `W_O` (`d x d`, **no bias**),
LN2 gamma/beta (`d` each), `W_1` (`d x F`) with `b_1` (`F`), `W_2` (`F x d`) with
`b_2` (`d`); final LayerNorm gamma/beta (`d` each); output `W_out` (`d x 256`)
with `b_out` (`256`). The struct has no bias fields for the four attention
matrices, and the tests require the group element counts to sum to the exact
count `P = (514 + S)*d + 256 + N*(4*d*d + 5*d + F*(2*d + 1))`, so a hidden bias
cannot be added without failing a test.

**Initialization scales, per parameter class** (uniform draws are half-open
`[-b, b)`, from `mat_fill_uniform_random`):

| Class | Scale |
| --- | --- |
| token and positional embeddings | uniform, `b = 0.02` |
| `W_Q`, `W_K`, `W_V`, `W_O`, `W_1`, `W_2`, `W_out` | Xavier uniform, `b = sqrt(6 / (fan_in + fan_out))`, with fan_in/fan_out the matrix rows/columns (`d,d` attention; `d,F` for `W_1`; `F,d` for `W_2`; `d,256` for `W_out`); computed in double, narrowed to f32 |
| LayerNorm gamma (LN1, LN2, final) | exactly 1.0 |
| LayerNorm beta (LN1, LN2, final) | exactly 0.0 |
| `b_1`, `b_2`, `b_out` | exactly 0.0 |

Gamma, beta and biases consume no random numbers. `ml_transformer_init` owns a
local `ml_rng` seeded from its `seed` argument (the RNG remaps seed 0 to a fixed
nonzero constant) and draws in a fixed order: token embedding, positional
embedding, then for each block `W_Q, W_K, W_V, W_O, W_1, W_2`, then `W_out`. The
same config and seed therefore give bit-identical parameters on the same build;
reordering these draws changes every parameter and is a determinism-contract
change (the test `init-matches-documented-draw-order` pins the order and the
scales by regenerating the stream independently and comparing bitwise). The LayerNorm epsilon is not a stored parameter; it is the constant
`ML_TRANSFORMER_LAYERNORM_EPSILON` (1e-5) for later milestones.

**Ownership.** An `ml_transformer` owns every buffer it points to: the blocks
array and each matrix and vector inside it, as `7 + 12*N` separate allocations.
Nothing else may free them; a by-value copy of the struct is a non-owning alias.
The valid empty state is config all zero, `param_count` 0, every pointer NULL,
every `mat_t` `{NULL, 0, 0}`. `ml_transformer_set_empty` resets without freeing
(like `ml_model_set_empty`); `ml_transformer_init` requires a model that owns
nothing; `ml_transformer_free` is idempotent and returns to the empty state.

**Size safety and failure.** The parameter count and byte size are summed group
by group with every multiplication and addition checked before it is performed;
overflow is `ML_STATUS_INVALID_ARGUMENT`, and all sizes (including the blocks
array) are validated before the first allocation. Allocation failure is
`ML_STATUS_ERROR`: everything allocated so far is released and the model is left
in the empty state. Allocation goes through an optional hook struct
(`ml_transformer_allocator`, all-NULL means calloc/free) that is copied into the
model, so a model is always released by the allocator that produced it; its
purpose is injecting a failure at any allocation index without global state.

**Validity.** `ml_transformer_is_valid` checks, in order: dimensions, the
computed count against the stored `param_count` (before any block is read), the
allocator hooks, non-NULL pointers and exact matrix shapes, that the buffer
element counts sum to `param_count`, that all buffers, the blocks array and the
model object are pairwise disjoint, and that every value is finite. Limit: the
blocks array stores no length, so a forgery that changes `n_layers` and
`param_count` consistently is not detectable.

**Non-degeneracy checks (tests).** Every randomly initialized matrix must be
non-zero and within its bounds; matrices with at least 16 elements must have a
sample standard deviation of at least half the theoretical value `b / sqrt(3)`;
matrices with at least two columns must have no two identical rows; and
same-shaped random matrices (for example `W_Q` and `W_K`) must not be copies of
each other, which would indicate a reused RNG stream. Smaller matrices are
exempt from the deviation check because a 1x1 matrix has a sample deviation of
zero by definition.

## Transformer v1 runtime ownership and execution

`ml_transformer_workspace` owns two allocations: the layer-view array and one
contiguous f32 arena. Matrices inside the workspace are non-owning views into
that arena. A workspace is fixed to one model configuration, batch size and
sequence length; forward and backward allocate nothing. Each layer retains
pre-normalization inputs, Q/K/V, causal attention probabilities, projected
attention, both residuals, feedforward pre/post-activation values and output.
Final normalization/logits and backward scratch are also workspace-owned.

Forward execution is byte/position embedding followed by each pre-norm block,
final LayerNorm and the untied vocabulary projection. Backward walks the cached
graph in reverse and explicitly adds both residual branches before accumulating
token/position embeddings. `ml_transformer_gradients` mirrors the parameter
layout. SGD and Adam first validate every gradient and candidate scalar, so a
non-finite update cannot partially modify the model.

`ml_transformer_train_context` owns the dataset, separate training/evaluation
RNG streams, model, gradients, Adam state, workspace and sampled batch buffers.
TEZT v2 is a canonical little-endian format. Its fixed-width metadata and all
IEEE-754 binary32/binary64 bit patterns form one bounded payload followed by a
CRC32C over that entire payload. The envelope declares its exact payload length;
extra bytes and all truncation are rejected. The decoder verifies the checksum,
hard dimension limits (d_model 4096, d_ff 16384, 256 layers, sequence 65536),
the 20,000,000-parameter limit and the 256 MiB file limit before model/optimizer
allocation. Unauthenticated native-layout TEZT v1 files are deliberately
rejected rather than treated as trusted checkpoints.

The checkpoint is written to a unique same-directory temporary file. File data
is flushed and explicitly synchronized (`FlushFileBuffers` on Windows, `fsync`
on POSIX), closed, and atomically replaced. POSIX additionally synchronizes the
containing directory after rename; Windows uses `MOVEFILE_WRITE_THROUGH`.
Deterministic seams exercise allocation, read, write, flush, sync, close and
replace failures. Before replacement, every failure removes the writer's
temporary file and preserves the prior destination. These calls establish the
software durability contract; physical power-loss behavior still depends on the
filesystem/device and is not claimed without hardware fault testing. Load is
transactional and validates architecture, optimizer/hyperparameters, cadence,
seed, dataset content/split hash, parameter count, model/state finiteness,
global step, both RNG states and exact EOF before replacing live state.

Inference accepts any nonempty byte prompt, retains its trailing
`max_seq_len` bytes and uses only the last-position logits. A session-owned KV
cache appends growing contexts without allocation. Because learned absolute
positions change when a full context shifts left, rollover resets and prefills
the cache from the retained window. Generation stages bytes so
output/count/statistics remain unchanged on failure.
Temperature scaling subtracts the maximum first; top-k 1 is deterministic
argmax, while other modes sample from a dedicated seeded RNG.
`ml_transformer_roll_context` grows short contexts and left-shifts full ones;
this primitive has a direct known-answer rollover test independent of learned
model behavior.

TR3's full-context forward remains the correctness oracle. TR10 adds incremental
KV caching only after fixing the multi-head configuration, per-layer layout and
invalidation contract; cached logits are checked bit-for-bit against that oracle
for growing and reset/refilled contexts.

## TR10 multi-head topology contract

TR10 retains the existing pre-normalization block, learned absolute positions,
ReLU feedforward and separate bias-free Q/K/V/O projections. No profiler or
quality evidence currently justifies changing positions or activation, so those
choices remain stable while multi-head correctness is established.

`ml_transformer_config.n_heads` is positive and must divide `d_model` exactly;
`d_head = d_model / n_heads`. Q, K and V remain separate packed `d_model x
d_model` matrices. Columns `[h*d_head, (h+1)*d_head)` are head `h`'s independent
projection parameters. The packed representation preserves the established
one-head draw order, parameter count and optimizer coverage while avoiding a
separate allocation per head. It does not share a head's projected state with
another head.

The execution layout splits projected `(batch*sequence) x d_model` rows into
contiguous head-major storage `[batch, head, sequence, d_head]`. Attention scores
and the causal mask are `[batch, head, query, key]`; head outputs merge back to
`[batch, sequence, d_model]` before the existing output projection. Backward
performs the inverse merge/split and accumulates every head's disjoint packed
Q/K/V columns before the shared input-gradient reductions. Residual placement,
LayerNorm placement and per-layer parameter ownership do not change.

The workspace owns all split Q/K/V, per-head probabilities, head outputs and
backward scratch; compute calls allocate nothing. Optimizers continue to cover
the complete packed matrices. Checkpoint format v2 has no `n_heads` field and is
therefore decoded explicitly as one head. Format v3 records `n_heads`; new saves
always use v3 and reject invalid or non-divisible serialized topology.

The inference cache has logical shape
`[layer, head, position, d_head]` for both K and V and is owned by one inference
session. Reset, model/config change and context discontinuity invalidate it.
With learned absolute positions, a full-window left rollover changes every
retained token's position, so rollover invalidates and prefills the cache rather
than reusing stale keys/values. Cached one-token logits must match full-context
reference logits within the approved tolerance before cache use becomes the
default.

Verified locally and in the complete hosted matrix: configuration/head-dimension
validation, split/merge,
multi-head forward/backward, optimizer coverage, checkpoint v3 with explicit v2
one-head migration, exact multi-head resume, and transactional KV-cache
execution are implemented. GitHub Actions run
<https://github.com/ER404NF/tepegoz/actions/runs/43273565727> (attempt 2) passed
all ten jobs at commit `a9627c5791e327de1db743d58dd7de14b105a538`.
The aggregate smoke gate reports `TR10 FINAL RESULT: PASS`. The owner approved
TR10 on 2026-11-13 based on commit
`c1b0d8b5483d346c0e2b92881e659959a7310bcd` and GitHub Actions run
<https://github.com/ER404NF/tepegoz/actions/runs/43278232056>. Release remains
unset; the approval does not extend to TR11, SCALE-0 or SC1-SC4.

## TR11 tokenizer identity foundation

TR11 begins with a versioned tokenizer boundary rather than silently replacing
the byte vocabulary. Three approaches were considered:

1. Retain only implicit raw bytes. This is maximally reversible and simple but
   provides no serialized tokenizer identity and cannot support an evidence-led
   subword comparison.
2. Introduce a subword tokenizer immediately. This could improve compression,
   but choosing its algorithm and vocabulary without an authorized corpus and
   measurements would make token IDs, model vocabulary shape and checkpoint
   compatibility arbitrary.
3. Establish a versioned tokenizer descriptor and preserve byte mode first,
   then add measured alternatives behind the same identity contract.

Option 3 is selected. `ml_tokenizer` v1 is allocation-free and canonical:
token IDs 0 through 255 map exactly to the corresponding bytes. All byte
sequences, including embedded zeroes and malformed UTF-8, round-trip exactly.
There are no BOS, EOS, padding or unknown tokens because every byte is data;
absent special-token IDs are represented explicitly as `UINT32_MAX`.

The canonical serialized descriptor is the fixed 40-byte `TEZK` v1 format:
four magic bytes, eight little-endian `uint32_t` fields (format version plus the
seven descriptor fields), and a little-endian CRC32C over the preceding 36
bytes. Decoding requires exact length, validates the checksum and canonical
descriptor, and preserves the prior destination on every failure. This format
defines tokenizer identity; datasets, both training-checkpoint families, and
canonical manifest records carry it, so identity remains explicit across every
supported dataset and checkpoint path.

`top_dataset` now owns one value-only tokenizer descriptor alongside its token
buffer and split sizes. A successful raw-byte load installs the canonical byte
descriptor; the exact-empty dataset contains the all-zero empty descriptor.
`top_dataset_is_valid` accepts only those two states and rejects inconsistent
split metadata or tokenizer identity. Sampling and checkpoint entry points
perform that validation before consuming RNG state, modifying outputs, or
serializing training state.

Transformer checkpoint v4 appended the exact 40-byte `TEZK` descriptor to the
canonical fixed metadata. Canonical TEZT v5 retains it and appends exact total,
train, validation, and test counts plus the 48-byte dataset identity before
model values. All metadata is covered by the complete-payload CRC32C; the
tokenizer descriptor also retains its internal CRC32C. Resume compares the
decoded tokenizer, split sizes, dataset hash, and identity before replacing
model or optimizer state. Authenticated v2 checkpoints migrate as one head plus
byte tokenizer; v3 keeps its recorded head count; v4 also keeps its tokenizer.
Training resume from v2-v4 is limited to the legacy two-way raw dataset with an
absent identity, so older files cannot silently acquire test or manifest
semantics. Model-only inference accepts all three migrations because it does
not require corpus state.

The platform-native MLP full-state extension is now version 3. It retains the
v2 canonical tokenizer descriptor and adds exact validation/test sizes plus
the value-only dataset identity before any Adam moment buffers. Extensions v1
and v2 migrate only when the live dataset is the legacy two-way raw form with
an absent identity; they cannot silently acquire a test split or manifest.
Restore validates tokenizer, all split sizes, dataset identity, complete
length, all metadata, and every Adam value before copying any moment or
changing progress/RNG state. This retains the earlier fix for partial mutation
when a late Adam value is invalid. The outer model-checkpoint CRC continues to
protect the complete extension.

Dataset source identity uses SHA-256 rather than the checkpoint CRCs. CRC32 and
CRC32C remain appropriate accidental-corruption checks for their existing
containers, but they are too collision-prone for duplicate and contamination
evidence. `ml_sha256` is an allocation-free C11 streaming implementation with a
64-bit bit-length limit enforced before mutation, non-mutating finalization,
explicit alias rejection, and one-shot overlapping input/output support. Known-
answer tests include empty input, standard short and multi-block vectors, one
million `a` bytes, chunk-boundary equivalence, overflow rejection, and failure
preservation. `ml_sha256_file` supplies the first connection: it streams in
fixed memory, records an exact `uint64_t` byte count, rejects overlapping path/
output storage, and commits digest and size only after successful EOF and close.
Manifest serialization remains subsequent work.

`ml_dataset_manifest_record` is the allocation-free canonical row for one
accepted source. It binds the exact source identifier and authorization/license
evidence to SHA-256, byte count, tokenizer descriptor, filtering version, and
one of train/validation/test. Constructors are transactional and support either
already-loaded bytes or a binary file. Fixed strings must be non-empty, NUL-
terminated within their limits, and zero-filled after the terminator so struct
state is deterministic.

The manifest audit defines exact duplicate identity as equal byte count and
SHA-256. It reports both all duplicate pairs and the subset crossing split
boundaries. Acceptance additionally requires unique source identifiers, one
tokenizer and filtering version across the build, no exact duplicates, and at
least one byte in each of train, validation, and test. This is an in-memory
policy gate only; canonical serialization, near-duplicate detection, content
filtering, and streaming/sharding remain open.

`top_dataset` split metadata supports three canonical states: unsplit
`(0,0,0)`, legacy train/validation `(train,val,0)`, and train/validation/test
with all three partitions nonempty. Three-way materialization uses positive
`uint32_t` weights whose sum must fit `uint32_t`. It calculates train and
validation using quotient/remainder integer arithmetic, avoiding both
floating-point platform differences and `n * weight` overflow; test receives
the remaining tokens so counts always reconcile exactly. Sampling selects an
explicit partition and derives windows wholly inside its `[base, base+span)`
range. The original boolean sampler delegates to train or validation to retain
source compatibility.

This representation is not yet a persisted training-state format. Current MLP
and transformer checkpoint entry points reject datasets with `test_n != 0`
rather than silently storing only the old train boundary and later treating
test data as validation. Connecting three-way materialization to training
requires a versioned checkpoint migration and manifest-driven build identity.

One manifest record is persisted independently of C struct layout as the fixed
1388-byte `TEZR` v1 format. The byte order is little-endian: magic and format
version; source and authorization lengths; 32-byte SHA-256; 64-bit byte count;
the exact 40-byte `TEZK` descriptor; filter version and split; 1024-byte source
and 256-byte authorization fields including canonical zero padding; then a
CRC32C over the preceding 1384 bytes. Decoding requires exact size, checksum,
matching explicit lengths, canonical strings, tokenizer validity, and a valid
split. This codec intentionally handles one record only; a subsequent container
must define canonical record order, manifest identity, and transactional file
publication without conflating those policies with row encoding.

The whole-manifest `TEZM` v1 container adds a 24-byte header containing magic,
version, record count, fixed record size, and zero flags. It emits accepted
records in ascending source-byte order using its checked source index, so caller
order does not affect identity. The review-closure implementation
replaces selection and pairwise duplicate scans with checked temporary indexes
and a deterministic bottom-up merge sort. Source and `(byte_size, SHA-256,
split)` orders are each O(n log n); group arithmetic preserves exact duplicate,
cross-split, and duplicate-source pair counts. The same helper drives audit,
decode validation, serialization order, and identity generation, preventing
policy drift. A 32-byte SHA-256 footer covers the header and all `TEZR` bytes.
Decode validates each record once into compact index metadata and publishes
caller records only after digest, ordering, shared identity, duplicate, and
nonempty-split validation succeeds. All index allocation and size arithmetic is
checked, and allocation failure preserves outputs.

Canonical TEZM files are capped at 256 MiB and use the same durable publication
ordering as checkpoints: an exclusively created same-directory temporary file
is completely written, flushed, platform-synchronized, and closed before atomic
replacement. Windows uses write-through replacement; POSIX synchronizes the
containing directory after rename. All pre-replacement failures preserve an
existing destination and attempt to remove only the writer-owned temporary
file. Atomic replacement is the publication commit point. After that point the
new complete file is already visible, so parent-directory sync or close failure
cannot be returned as an ordinary save failure implying preservation of the old
destination. The API returns success for published replacements; success means
publication, while post-commit physical durability remains uncertain and is not
power-loss certification. Fault seams cover immediately before and after
replacement plus POSIX directory sync and close.

File loading first enforces the fixed size limit and checked `long`/`size_t`/
`uint64_t` conversions, then reads and closes the exact file before invoking the
transactional TEZM decoder. Malformed content, insufficient caller capacity,
allocation failure, and open/read/close failure leave caller records and count
unchanged. Deterministic seams cover allocation, open, partial read/write,
flush, file sync, close, replacement, and cleanup. Cleanup injection reports an
error but still performs the real removal so tests do not manufacture leaked
staging files.

Policy evaluation deliberately consumes structurally valid candidate records,
not an already accepted TEZM container. It streams and reauthenticates every
source before publishing outcomes. Open/read/close errors, allocation failure,
or byte-count/SHA-256 drift abort the operation and preserve all outputs; these
are operational failures, not silently dropped data. Candidate outcomes and
their exact accounting can then produce the accepted TEZM identity.

Policy v1 is intentionally conservative and reproducible. It requires valid
UTF-8, at least eight bytes, at least one ASCII letter, no non-whitespace ASCII
controls, and at least 80 percent printable-or-whitespace bytes. All-non-ASCII
text is rejected as language-undetermined because the reference engine has no
defensible language classifier. Two fixed case-insensitive unsafe phrases and
email-shaped personal data are rejected. These checks are deterministic policy
signals, not general content-safety, language, or privacy classifiers; they have
known false positives and false negatives.

Formatting-only near duplicates use SHA-256 over content that is ASCII-
lowercased with ASCII whitespace collapsed and trimmed. Exact, normalized, and
source keys are sorted, making the audit O(n log n) instead of the canonical
TEZM decoder's bounded O(n^2) reference check. Test outranks validation, which
outranks train; source-byte order breaks same-split ties. A lower-priority cross-
split exact or normalized duplicate receives the stable
`evaluation_contamination` reason. The normalized hash is not semantic
similarity and cannot prove that paraphrases or translated examples are clean.

The reconciliation object accounts for every candidate source and byte exactly
once, accepted records/bytes/tokens by split, and rejected records/bytes under
one stable machine-readable reason. Byte-tokenizer token counts equal accepted
bytes. The shard-plan connection additionally records exact shard count and
bytes by split; those totals must equal accepted source and split totals.

The first materialization connection is deliberately bounded. The accepted-set
builder reauthenticates candidates, retains only accepted outcomes, source-sorts
them, and requires the resulting records to pass the canonical accepted-
manifest gate. The compatibility adapter then streams each accepted source
directly into one staged allocation ordered as train, validation, then test,
with source-byte order inside each partition. It recomputes exact SHA-256 and
byte count while copying and atomically replaces an empty or prior-valid
`top_dataset` only after the complete three-way layout validates.

That adapter is capped at 256 MiB because current MLP and transformer trainers
own a contiguous in-memory `top_dataset`. It proves the manifest-to-existing-
trainer connection for bounded experiments. Source files are streamed one at
a time; the accepted corpus itself is resident only in this explicitly bounded
compatibility adapter.

Three shard representations were considered for the larger-corpus reference
path:

1. Copy accepted bytes into newly published fixed-size shard files. This can
   improve sequential I/O but duplicates corpus storage, requires another
   transactional multi-file publication protocol, and can split a source in
   ways that make provenance less direct.
2. Treat every accepted source as an immutable logical shard described by the
   accepted TEZM. This reuses the already authenticated source identity and
   atomic descriptor publication, keeps provenance exact, and requires no
   corpus-sized copy.
3. Concatenate all sources virtually and permit windows across source
   boundaries. This is compact but creates artificial training sequences and
   violates split/source isolation.

Option 2 is selected for the C11 correctness reference. A nonzero seed and the
complete canonical TEZR record produce a versioned SHA-256 order key; records
are sorted independently within train, validation, and test. The assigned
split-local ordinal is then included in a separate shard identity. The plan
therefore neither repeats one order nor silently shares state across splits.

Sampling is uniform over the total count of valid next-token windows in the
requested split, not uniform over shards (which would overweight short
sources). A window never crosses a source boundary. The sampler stages RNG and
output, streams and hashes the entire selected source, verifies exact byte
count and SHA-256, and commits only after close succeeds. Its allocation is
bounded by context size, while its O(source bytes) work per sample is an
intentional correctness/performance trade-off. Indexed offsets, authenticated
block caches, prefetch, and concurrent readers remain performance debt and
must demonstrate bit-for-bit sampling equivalence plus safe cache invalidation
before adoption.

The dataset identity connection is value-only and has an exact-zero legacy
raw-file state. Manifest materialization installs identity v1 containing the
identity kind, TEZM format version, filter version, and the canonical TEZM
footer SHA-256. The digest is computed by streaming the canonical header and
source-sorted TEZR encodings through SHA-256, so it is byte-identical to the
serialized footer without allocating the complete container. Invalid policy,
aliasing, or encoding failure preserves the caller digest. The bounded adapter
stages this identity with tokens, split sizes, and tokenizer, and publishes all
fields together only after the complete source copy validates. MLP v3 and TEZT
v5 checkpoints persist the resulting identity and exact split sizes.

## TR11 manifest CLI and held-out test execution

The runner accepts two deliberately distinct training inputs. `--data` retains
the legacy single-file, two-way byte split for compatibility. `--manifest`
loads one authenticated TEZM, reauthenticates every source through the bounded
materializer, and preserves its explicit train/validation/test boundaries and
identity. The parser requires exactly one selection and never falls back after
manifest failure.

`test` is a separate runner mode rather than an overloaded training cadence. It
requires `--manifest` plus an existing checkpoint, restores the complete
dataset/model/optimizer/RNG identity, and samples only the TEST partition. It
does not optimize or save. Training-time evaluation continues to select only
VALIDATION, while inference is intentionally corpus-independent and relies on
the checkpoint tokenizer and model identity. Both architectures use the same
split contract; their internal batch representations remain architecture
specific.

Alternatives rejected were treating test as another `eval_every` event, which
risks test-set feedback during training, and accepting `--data` in test mode,
which has no persisted test partition or manifest identity. A dedicated CTest
workflow builds fixtures through the public manifest API, invokes the real
runner for MLP and transformer train/save/resume/test/infer, and checks corrupt,
conflicting, and identity-mismatch failures.

## TR11 tokenizer decision: KEEP-BYTE

The decision gate compared canonical byte v1 against separately versioned,
evaluation-only `TEZC-pair-v1`: 256 byte fallbacks plus 48 fixed ASCII pair
tokens. The candidate is deterministic and exactly reversible, but it is not a
supported `ml_tokenizer` kind and cannot appear in a manifest or checkpoint.
This separation prevents experimental vocabulary identity from silently
becoming a compatibility promise.

On fixed English, multilingual UTF-8, and all-byte fixtures, the candidate
reduced token count by 27.91%, 10.34%, and 1.17% respectively. Its simple
linear-search encoder was roughly two orders of magnitude slower than byte
encoding in the local Release microbenchmark. These fixtures do not measure
downstream model quality or represent a production corpus, so they cannot
justify the normalization, vocabulary governance, codec, and migration burden
of a learned tokenizer. Byte v1 remains the only supported tokenizer. Exact
fixtures, local throughput evidence, limitations, and reconsideration criteria
are recorded in `TR11_TOKENIZER_DECISION_2026-11-15.md`.

## TR11 aggregate evidence gate

`tr11_gate` is an executable aggregator rather than a documentation-only
status printer. CMake passes it the built baseline and focused-test executable
paths. It runs each target, passes the real runner path into the CLI workflow,
records each exit status independently, and prints the final PASS only when all
statuses are successful. A shared test-process helper uses `CreateProcess` with
Windows CRT-compatible argv quoting on Windows and `fork`/`execv`/`waitpid` on
POSIX. No command shell interprets executable paths or arguments. Missing
programs, nonzero exits, and abnormal termination fail closed; tests cover
spaces and shell metacharacters in the child path and workflow argument. The
CLI workflow uses the same helper with explicit argv arrays.

This intentionally duplicates work already registered as individual CTests.
The individual entries preserve focused failure diagnostics, while the
aggregate provides one milestone-specific acceptance result. Neither replaces
the supported-platform CI matrix or owner approval.

## TR11 owner approval boundary

The owner approved TR11 on 2026-11-18 based on current verified commit
`53b0cffef62c11ae757f5a6339e7f4ca73a0e876` and GitHub Actions run
43927558610, which passed all ten supported jobs. The approval accepts the
documented C11 reference scope: KEEP-BYTE, the bounded 256 MiB contiguous
trainer adapter, deterministic policy-v1 limitations, logical-shard sampling
as a correctness reference, and no physical power-loss certification.

This approval does not set TR11 Release and does not approve SCALE-0 or
SC1-SC4. Accelerator APIs, vendor libraries, distributed communication,
precision policy, hardware, cost, and legal/data-governance authority remain
separate SCALE-0 owner decisions.

## SCALE-0 accepted accelerator boundary

The measured CPU reference remains the numerical oracle. Checked accounting
shows that a direct device copy of the current materialized attention layout is
not viable at long context: attention grows with batch, heads, layers, and the
square of context. A scalable backend therefore needs library GEMM plus a
memory-efficient attention implementation, device-owned workspaces, explicit
asynchronous lifetime/synchronization, and a versioned sharded checkpoint
successor above TEZT v5's 20M-parameter/256 MiB limits.

The accepted decision is an optional CUDA-first backend behind a C ABI: Linux
as a future production target, Windows single-device development,
cuBLASLt/library kernels first, FP32 conformance before BF16 storage with FP32
accumulation/master/Adam state, and NCCL deferred to SC2. CUDA/C++ translation
units are isolated from the C11 CPU reference. Custom fused kernels require a
measured library-baseline bottleneck and CPU conformance tests.

ROCm/HIP is the credible AMD alternative. SYCL offers a broader source model
but adds C++/plug-in and oneCCL Linux constraints. Vulkan preserves a C host API
and broad device reach but would make TEPEGOZ own substantially more ML kernels
and has optional rather than universal FP16 support. CPU-only remains the
correctness baseline, not a data-center-scale solution.

The owner accepted this ADR on 2026-11-18 with the exact decisions in
`SCALE0_OWNER_DECISION_REQUEST.md`. SC1 may use the existing RTX 4060 Laptop
GPU with 8 GB VRAM for bounded bring-up at USD 0 additional spend. Toolkit
installation was not authorized by this ADR; purchases, paid cloud use,
production data, pilot training, distributed execution, binary redistribution,
and SC2-SC4 remain unauthorized.
The owner separately authorized the zero-cost local Visual Studio/SDK repair
and CUDA 13.4 development-tool installation on 2026-11-19; that later action
does not broaden the remaining exclusions.
The architecture target is 2,048 tokens and development toward 100M
parameters, but physical claims remain limited to shapes and contexts actually
measured on the device. SCALE-0 Release remains unset; the decision begins SC1
engineering but does not approve SC1.

## SC1 backend boundary revisions 1-2

The first SC1 boundary is intentionally below tensors and model operations.
`ml_backend.h` is a CUDA-free C11 interface for explicit device enumeration and
selection, backend identity/capabilities, checked buffer sizing, allocation,
ownership, H2D/D2H copies, and synchronization. CPU is the default build. A
CPU-only CUDA stub returns `UNAVAILABLE` without modifying outputs or silently
selecting CPU. The deterministic mock backend injects allocation, copy, and
synchronization and GEMM failures so transactional contracts are exercised
independently of vendor-runtime failure timing.

Buffers are owned by the exact address of one live backend handle. Live handles
cannot be copied or moved, backends cannot be destroyed with live buffers, and
successful destruction returns handles to an exact empty state. Copy bounds
use subtraction after proving the offset is in range. D2H uses staging so any
backend failure preserves the caller destination. These choices favor clear
ownership and testability over asynchronous performance; streams, events, and
device-owned workspaces remain a later ABI revision.

Revision 2 retains the same public C ownership boundary and adds row-major FP32
GEMM. Dimensions and byte products are checked before dispatch, buffers must
belong to the selected backend, and the output may not alias either input. CPU
and mock use the reference loop. The isolated C++17/CUDA unit uses independent
cuBLASLt matrix layouts and a fresh device result allocation. It synchronizes
and destroys library descriptors before releasing the old output allocation
and committing with a private handle swap. This favors transactional semantics
and a small conformance surface over asynchronous throughput; streams, persistent
workspaces, tensors, and model kernels remain later revisions.

`TEPEGOZ_ENABLE_CUDA` is explicitly opt-in. Missing `nvcc`, CUDA Runtime, or
cuBLASLt development targets stop configuration. With the verified CUDA 13.4.3
and MSVC toolchain, the on build compiles the real adapter; the off build still
links only the CUDA-free stub. Physical evidence is bounded to device identity,
allocation/copy/synchronization, and the recorded small FP32 cuBLASLt GEMM. It
does not establish mixed precision, model-kernel, performance, or end-to-end
GPU training claims. See `SC1_BACKEND_ABI.md` and
`SC1_ENVIRONMENT_REPORT.md`.

Revision 3 begins the FP32 model-operation layer with byte embedding and
LayerNorm. Public C functions keep shapes, ownership and failure semantics at
the backend boundary; CUDA kernels and test seams stay in the isolated `.cu`
unit. CPU/mock dispatch reuses the established tensor primitives as the
semantic oracle, while CUDA performs device-side index, finite-value and
result-range checks before committing fresh result allocations. Embedding
backward loops over input indices in stable order per table element, avoiding
nondeterministic atomic accumulation for repeated tokens.

Transactional CUDA staging retains the complete allocation of an oversized
output and copies its old contents before a kernel overwrites the required
prefix. This keeps the public `size_bytes` contract truthful and preserves the
tail; allocating only the result prefix would leave a handle that advertised
more capacity than its device allocation and would permit a later out-of-bounds
copy.

LayerNorm backward returns one packed device buffer containing `dx`, then
`dgamma`, then `dbeta`. This is an explicit transactional choice: independently
owned output buffers cannot all be replaced atomically if a later device copy
or release fails. The packed allocation lets all three gradients synchronize
and validate before one private handle swap. This correctness-first kernel is
not the final performance layout; persistent workspaces and optimized
reductions require profiling after full FP32 model conformance.

Revision 4 adds backend-neutral FP32 causal attention without changing the
public ownership model. Q/K/V use the transformer's existing head-major layout
`[batch, head, sequence, d_head]`; attention is isolated per batch/head and the
causal softmax considers only keys through the current query. The CPU/mock path
is an independent deterministic C11 reference implementation. The CUDA path
uses device kernels for probabilities, output, score gradients, and packed
Q/K/V gradients, with no host computation or silent fallback.

Backward recomputes probabilities instead of retaining forward state, matching
the reference transformer's correctness-first policy at the cost of extra
work. It returns one allocation containing `dQ`, `dK`, and `dV`; this gives the
three logical outputs the same atomic commit and tail-preservation guarantees
as packed LayerNorm backward. CUDA probabilities and score gradients are
temporary device allocations. All launches complete and numeric status is
copied back before scratch is released and the staged allocation is committed.

The review also tightened GEMM, embedding, LayerNorm, and attention output
validation from exact-handle alias checks to byte-range overlap rejection.
This closes partial-alias cases where a forged view began inside an input while
advertising enough capacity to pass size validation. These checks are at the
public boundary so CPU, mock, and CUDA dispatch share the same rule.

Revision 5 adds checked FP32 residual addition as the shared forward residual
and backward gradient-accumulation primitive. Both finite inputs are
backend-owned row-major matrices with one checked shape. They may be the same
buffer, but the destination may not overlap either input, including partial
overlap. CPU/mock stage the complete result prefix before commit. CUDA stages
the destination's complete advertised allocation, validates both inputs and
every sum on device, synchronizes, and commits by one private handle swap.
This preserves the destination prefix and oversized tail on numeric,
allocation, launch, synchronization, and injected-operation failures. A
separate residual-backward API would duplicate the same identity-plus-add
operation without adding a distinct contract, so backward routing uses this
primitive directly.

Revision 6 adds out-of-place FP32 ReLU forward/backward while retaining the
existing transformer's activation choice and zero-derivative convention.
Backward consumes the pre-activation, not the post-ReLU result, and defines
`d_input = pre_activation > 0 ? d_out : 0`; this distinguishes the exact
boundary at zero without storing extra activation state. Both finite backward
inputs may alias each other, but output overlap is rejected. CPU/mock stage the
result prefix, while CUDA stages the complete destination allocation, validates
inputs on device, launches the activation kernel, synchronizes, and commits by
one handle swap. Failures therefore preserve both the prefix and oversized
tail. GELU/SwiGLU remain outside the current transformer contract.

The Phase 4 dependency audit found that revision 2 GEMM was not yet safe to use
inside a composite MLP: the host path wrote directly into caller storage and
neither backend rejected non-finite inputs or results. The repaired host path
computes into staging with double intermediates and commits only finite FP32
results. CUDA now stages the full advertised destination, validates inputs and
the cuBLASLt result on device, synchronizes, and releases all descriptors and
numeric scratch before its handle-swap commit. This closes partial-output and
non-finite propagation risks before MLP composition; it does not by itself
implement MLP forward/backward.

Revision 7 adds row-wise FP32 bias addition as the next MLP dependency. It
broadcasts one finite bias vector across a finite matrix, validates every sum
in double precision, and retains the same no-output-overlap and transactional
full-capacity staging rules on CPU/mock and CUDA. The operation is deliberately
separate from GEMM so MLP composition can retain explicit intermediate failure
boundaries and reuse it for both feedforward projections.

## Milestone gates

`ml_milestone_gate.c` prints a PASS/FAIL report per milestone. Each gate
function takes the real `ml_status` values produced by the corresponding
tests in `ml_startup_tests.c` (or, for the runner-level MS3 gate,
`tools/runner/main.c`) and derives its printed lines from those values.
Line items that don't have a dedicated test in the current suite are
derived from the overall pass/fail of the tests that do exist, rather than
being printed as an unconditional literal.

Milestone ordering, current status, dependencies, and precise acceptance
criteria are maintained in [`ROADMAP.md`](ROADMAP.md). This architecture file
records design rationale; it is not the status source of truth.
