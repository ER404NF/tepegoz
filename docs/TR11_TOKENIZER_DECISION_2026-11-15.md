# TR11 Tokenizer Decision Evidence - 2026-11-15

Decision: **KEEP-BYTE** for the supported TEPEGOZ tokenizer.

This is a bounded reference-engine decision, not a claim that byte tokenization
is optimal for a future production-scale model. The canonical `TEZK` byte
tokenizer, its checkpoint identity, and existing data remain unchanged.

## Compared designs

1. Canonical byte v1: vocabulary 256, `token_id == byte`, no unknown or special
   tokens, allocation-free descriptor, and exact coverage of arbitrary bytes.
2. Evaluation-only `TEZC-pair-v1`: vocabulary 304, consisting of all 256 byte
   fallbacks plus 48 fixed common ASCII pairs. Encoding is deterministic greedy
   left-to-right pair selection; decoding expands pair tokens exactly.
3. Learned BPE/unigram migration: not implemented because the evidence below
   does not yet justify new vocabulary training, normalization, serialization,
   migration, and checkpoint compatibility contracts.

The pair candidate is separately versioned but deliberately not accepted by
`ml_tokenizer_is_valid` and is not serialized into datasets or checkpoints. It
exists in the decision test only, preventing experimental identity from being
mistaken for a supported format.

## Fixed-fixture results

Command (MinGW GCC Release build, Windows x86-64):

```text
ctest --test-dir cmake-build-tr11-shard-release -R ^tokenizer_decision$ -V
```

The test uses 100,000 encode/decode iterations. Throughput is a local CPU-time
microbenchmark and will vary by compiler and host; token counts and round-trip
results are deterministic.

| Fixture | Bytes / byte tokens | Pair tokens | Token reduction | Bytes per pair token | Byte encode | Pair encode | Byte decode | Pair decode |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| English reference sentence | 129 | 93 | 27.91% | 1.387097 | 12302.40 MiB/s | 89.80 MiB/s | 1757.49 MiB/s | 1757.49 MiB/s |
| Multilingual UTF-8 (Italian, Russian, Japanese, Arabic) | 87 | 78 | 10.34% | 1.115385 | 8296.97 MiB/s | 79.02 MiB/s | 1382.83 MiB/s | 1659.39 MiB/s |
| Every byte value 0..255 | 256 | 253 | 1.17% | 1.011858 | 8138.02 MiB/s | 65.98 MiB/s | 1743.86 MiB/s | 1525.88 MiB/s |

All three fixtures decoded byte-for-byte. The arbitrary-byte fixture proves
candidate coverage for every individual byte value; it does not prove every
possible sequence. Byte fallback makes sequence coverage structural.

## Decision rationale

The pair candidate demonstrates that subword-like tokens can shorten the fixed
English fixture, but it offers limited compression on multilingual and
arbitrary-byte inputs and its simple reference encoder is substantially slower.
The fixtures are too small and unrepresentative to estimate model-quality or
production-corpus gains. A learned tokenizer would additionally require a
governed training corpus, normalization policy, immutable vocabulary artifact,
special-token contract, portable codec, checkpoint migration, and compatibility
tests. None is justified by the current evidence.

Therefore TR11 keeps byte v1 as the only supported tokenizer. A future tokenizer
proposal must use a representative authorized corpus, compare downstream model
quality and end-to-end throughput as well as token count, and introduce a new
explicit tokenizer identity without reinterpreting existing checkpoints.
