# Strata tokenizer normalization companion worksheet

This standalone companion extends the
[Strata preparation worksheet](MODELS.md#strata-preparation-worksheet) in
`MODELS.md`. It is an offline worksheet for an external operator comparing a
pinned tokenizer reference against observations supplied from an intended
build. It loads no tokenizer, claims no upstream behavior, and contacts no
service. All revisions, identifiers, labels, text snippets, and token IDs
below are synthetic placeholders.

## Why metadata and rendered bytes are not enough

A tokenizer mismatch can survive checks that only inspect:

- Vocabulary size (`vocab_size`)
- Special token IDs (`special_token_ids`)
- Exact UTF-8 bytes of the rendered prompt (`utf8_hex`)

Two builds can report the same vocabulary size, the same special token IDs,
and receive identical prompt bytes while applying different Unicode
normalization or whitespace/pre-tokenization splitting. That difference
changes the ordered token ID sequence, can change token counts, and can
invalidate a context fit decision even when the vocabulary is unchanged.

In this worksheet, the **supplied pinned reference** alone determines the
expected ordered token IDs and counts for each test vector. Do not assume any
particular normalization form or splitting rule is upstream behavior.

## Pinned synthetic reference vectors

The four fictional vectors below cover composed accents, decomposed accents,
a leading space, and repeated whitespace. All IDs, counts, and budget values
are invented for offline comparison only.

```json
{
  "reference": {
    "build_id": "<synthetic-intended-build-r1>",
    "model_revision": "<synthetic-model-r1>",
    "tokenizer_revision": "<synthetic-tokenizer-r1>",
    "vocab_size": 32000,
    "special_token_ids": {"bos": 1, "eos": 2, "pad": 0},
    "fit_budget": {
      "context_limit_tokens": 16,
      "reserved_overhead_tokens": 2,
      "safety_margin_tokens": 1,
      "max_prompt_tokens": 13
    },
    "vectors": [
      {
        "id": "composed_accent",
        "category": "composed_accent",
        "text": "café",
        "utf8_hex": "636166c3a9",
        "utf8_byte_length": 5,
        "expected_ids": [101, 102],
        "expected_count": 2,
        "note": "fictional example containing composed U+00E9"
      },
      {
        "id": "decomposed_accent",
        "category": "decomposed_accent",
        "text": "cafe\u0301",
        "utf8_hex": "63616665cc81",
        "utf8_byte_length": 6,
        "expected_ids": [101, 103, 104],
        "expected_count": 3,
        "note": "fictional example containing U+0065 followed by U+0301"
      },
      {
        "id": "leading_space",
        "category": "leading_space",
        "text": " note",
        "utf8_hex": "206e6f7465",
        "utf8_byte_length": 5,
        "expected_ids": [201, 202],
        "expected_count": 2,
        "note": "fictional example with a single leading ASCII space"
      },
      {
        "id": "repeated_whitespace",
        "category": "repeated_whitespace",
        "text": "a   b",
        "utf8_hex": "6120202062",
        "utf8_byte_length": 5,
        "expected_ids": [301, 302, 303],
        "expected_count": 3,
        "note": "fictional example with three consecutive ASCII spaces"
      }
    ],
    "total_expected_tokens": 10,
    "expected_remaining_tokens": 3,
    "expected_fit": "fit"
  }
}
```

## Worked observations from the intended build

Each observation below is supplied offline for the same intended build
placeholder. In every case where metadata is reported, `vocab_size`,
`special_token_ids`, and every vector's rendered `utf8_hex` match the pinned
reference exactly. A case passes the tokenizer check only when:

1. Metadata (`vocab_size` and `special_token_ids`) matches the reference.
2. Every reference vector has a supplied, non-null observation with matching
   `utf8_hex`.
3. Every vector's observed `token_ids` list matches `expected_ids` element by
   element in the same order (same count alone is not enough).
4. The summed observed token count does not exceed `max_prompt_tokens`.

Hold on any missing observation or any mismatch.

```json
{
  "observations": {
    "matching": {
      "build_id": "<synthetic-intended-build-r1>",
      "vocab_size": 32000,
      "special_token_ids": {"bos": 1, "eos": 2, "pad": 0},
      "vectors": {
        "composed_accent": {"utf8_hex": "636166c3a9", "token_ids": [101, 102], "count": 2},
        "decomposed_accent": {"utf8_hex": "63616665cc81", "token_ids": [101, 103, 104], "count": 3},
        "leading_space": {"utf8_hex": "206e6f7465", "token_ids": [201, 202], "count": 2},
        "repeated_whitespace": {"utf8_hex": "6120202062", "token_ids": [301, 302, 303], "count": 3}
      },
      "total_tokens": 10,
      "remaining_tokens": 3,
      "fit_decision": "fit",
      "tokenizer_check": "match",
      "reason": "all metadata, rendered bytes, ordered IDs, counts, and fit match the pinned reference"
    },
    "normalization_mismatch": {
      "build_id": "<synthetic-intended-build-r1>",
      "vocab_size": 32000,
      "special_token_ids": {"bos": 1, "eos": 2, "pad": 0},
      "vectors": {
        "composed_accent": {"utf8_hex": "636166c3a9", "token_ids": [101, 103, 104], "count": 3},
        "decomposed_accent": {"utf8_hex": "63616665cc81", "token_ids": [101, 105, 106, 107], "count": 4},
        "leading_space": {"utf8_hex": "206e6f7465", "token_ids": [201, 202], "count": 2},
        "repeated_whitespace": {"utf8_hex": "6120202062", "token_ids": [301, 302, 303], "count": 3}
      },
      "total_tokens": 12,
      "remaining_tokens": 1,
      "fit_decision": "fit",
      "tokenizer_check": "mismatch",
      "reason": "composed_accent and decomposed_accent diverge in ordered IDs and counts despite identical vocab_size, special_token_ids, and rendered bytes"
    },
    "splitting_mismatch": {
      "build_id": "<synthetic-intended-build-r1>",
      "vocab_size": 32000,
      "special_token_ids": {"bos": 1, "eos": 2, "pad": 0},
      "vectors": {
        "composed_accent": {"utf8_hex": "636166c3a9", "token_ids": [101, 102], "count": 2},
        "decomposed_accent": {"utf8_hex": "63616665cc81", "token_ids": [101, 103, 104], "count": 3},
        "leading_space": {"utf8_hex": "206e6f7465", "token_ids": [203, 204, 205], "count": 3},
        "repeated_whitespace": {"utf8_hex": "6120202062", "token_ids": [301, 304, 304, 304, 305, 303], "count": 6}
      },
      "total_tokens": 14,
      "remaining_tokens": -1,
      "fit_decision": "overflow",
      "tokenizer_check": "mismatch",
      "reason": "leading_space and repeated_whitespace split into extra tokens, invalidating the synthetic context fit budget by 1 token even with unchanged vocabulary and rendered bytes"
    },
    "same_length_substitution": {
      "build_id": "<synthetic-intended-build-r1>",
      "vocab_size": 32000,
      "special_token_ids": {"bos": 1, "eos": 2, "pad": 0},
      "vectors": {
        "composed_accent": {"utf8_hex": "636166c3a9", "token_ids": [101, 102], "count": 2},
        "decomposed_accent": {"utf8_hex": "63616665cc81", "token_ids": [101, 103, 104], "count": 3},
        "leading_space": {"utf8_hex": "206e6f7465", "token_ids": [201, 209], "count": 2},
        "repeated_whitespace": {"utf8_hex": "6120202062", "token_ids": [301, 302, 303], "count": 3}
      },
      "total_tokens": 10,
      "remaining_tokens": 3,
      "fit_decision": "fit",
      "tokenizer_check": "mismatch",
      "reason": "leading_space keeps the expected length of 2 and fits the budget, but substitutes token ID 209 for 202"
    },
    "missing_observation": {
      "build_id": "<synthetic-intended-build-r1>",
      "vocab_size": 32000,
      "special_token_ids": {"bos": 1, "eos": 2, "pad": 0},
      "vectors": {
        "composed_accent": {"utf8_hex": "636166c3a9", "token_ids": [101, 102], "count": 2},
        "decomposed_accent": null,
        "leading_space": {"utf8_hex": "206e6f7465", "token_ids": [201, 202], "count": 2},
        "repeated_whitespace": {"utf8_hex": "6120202062", "token_ids": [301, 302, 303], "count": 3}
      },
      "total_tokens": null,
      "remaining_tokens": null,
      "fit_decision": "unknown",
      "tokenizer_check": "hold",
      "reason": "decomposed_accent observation is missing; cannot verify ordered IDs, total token count, or context fit"
    }
  }
}
```

## Walkthrough across both published synthetic inventories

A tokenizer comparison never clears an earlier hardware or capacity hold from
`MODELS.md`. Both published synthetic inventories remain on hold for their
own hardware reasons even when every tokenizer vector matches the reference.

- **`x86_64` inventory** (`MODELS.md` synthetic source 1): `platform.supported`
  is `true`, `memory.effective_available_bytes` is `null`, and upstream target
  support and build flags remain unknown. Earlier hardware hold: **hold**.
- **`aarch64` inventory** (`MODELS.md` synthetic source 2): `platform.supported`
  is `true`, memory and effective limits are `null` (`cgroup_status: "unknown"`),
  and overlapping Intel PCI/DRM views do not establish accelerator placement
  or backend readiness. Earlier hardware hold: **hold**.

```json
{
  "inventory_walkthrough": [
    {
      "inventory": "x86_64",
      "effective_available_bytes": null,
      "earlier_hardware_hold": "hold",
      "earlier_hold_reason": "effective_available_bytes is null and upstream target support and build flags are unknown",
      "scenarios": {
        "matching": {
          "tokenizer_check": "match",
          "fit_decision": "fit",
          "overall_decision": "hold",
          "preserved_holds": ["hardware:effective-memory-unknown", "hardware:upstream-target-unknown"]
        },
        "normalization_mismatch": {
          "tokenizer_check": "mismatch",
          "fit_decision": "fit",
          "overall_decision": "hold",
          "preserved_holds": ["hardware:effective-memory-unknown", "hardware:upstream-target-unknown", "tokenizer:normalization-mismatch"]
        },
        "splitting_mismatch": {
          "tokenizer_check": "mismatch",
          "fit_decision": "overflow",
          "overall_decision": "hold",
          "preserved_holds": ["hardware:effective-memory-unknown", "hardware:upstream-target-unknown", "tokenizer:splitting-mismatch", "context:token-budget-overflow"]
        },
        "same_length_substitution": {
          "tokenizer_check": "mismatch",
          "fit_decision": "fit",
          "overall_decision": "hold",
          "preserved_holds": ["hardware:effective-memory-unknown", "hardware:upstream-target-unknown", "tokenizer:same-length-substitution"]
        },
        "missing_observation": {
          "tokenizer_check": "hold",
          "fit_decision": "unknown",
          "overall_decision": "hold",
          "preserved_holds": ["hardware:effective-memory-unknown", "hardware:upstream-target-unknown", "tokenizer:missing-observation"]
        }
      }
    },
    {
      "inventory": "aarch64",
      "effective_available_bytes": null,
      "earlier_hardware_hold": "hold",
      "earlier_hold_reason": "memory and effective limits are unknown and accelerator placement is not established",
      "scenarios": {
        "matching": {
          "tokenizer_check": "match",
          "fit_decision": "fit",
          "overall_decision": "hold",
          "preserved_holds": ["hardware:memory-unknown", "hardware:accelerator-placement-unknown"]
        },
        "normalization_mismatch": {
          "tokenizer_check": "mismatch",
          "fit_decision": "fit",
          "overall_decision": "hold",
          "preserved_holds": ["hardware:memory-unknown", "hardware:accelerator-placement-unknown", "tokenizer:normalization-mismatch"]
        },
        "splitting_mismatch": {
          "tokenizer_check": "mismatch",
          "fit_decision": "overflow",
          "overall_decision": "hold",
          "preserved_holds": ["hardware:memory-unknown", "hardware:accelerator-placement-unknown", "tokenizer:splitting-mismatch", "context:token-budget-overflow"]
        },
        "same_length_substitution": {
          "tokenizer_check": "mismatch",
          "fit_decision": "fit",
          "overall_decision": "hold",
          "preserved_holds": ["hardware:memory-unknown", "hardware:accelerator-placement-unknown", "tokenizer:same-length-substitution"]
        },
        "missing_observation": {
          "tokenizer_check": "hold",
          "fit_decision": "unknown",
          "overall_decision": "hold",
          "preserved_holds": ["hardware:memory-unknown", "hardware:accelerator-placement-unknown", "tokenizer:missing-observation"]
        }
      }
    }
  ]
}
```

## Operator boundaries

- Use placeholders only in shared notes; keep real paths, service details, and
  model data private.
- Re-run this comparison whenever the pinned source, build output, model, or
  tokenizer revision changes.
- A matching tokenizer comparison does not establish authorship, upstream
  support, or hardware readiness.
- On any missing observation or mismatch, hold and record the discrepancy
  privately for operator reconciliation. Do not send prompts.
