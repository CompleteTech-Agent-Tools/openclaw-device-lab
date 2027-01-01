# CompleteTech LLC · Strata merge priority companion worksheet

**Innovation at Every Integration**

This offline companion to the
[Strata preparation worksheet](MODELS.md#strata-preparation-worksheet) in
`MODELS.md` demonstrates why a matching vocabulary and token ID table alone
cannot establish identical prompt tokenization.

It uses a tiny invented byte pair encoding (BPE) example with two competing
merges, identical input bytes, fixed normalization, and an identical
vocabulary. It does **not** claim that Strata uses this algorithm universally,
does not run any tokenizer package, does not fetch artifacts, and does not
change the Device Lab skill.

All revisions, vocabulary entries, merge lists, input bytes, and digests below
are synthetic fixtures for offline comparison only. Keep real local paths,
endpoints, credentials, and artifact bytes private.

## Why vocabulary equality is not enough

Two tokenizer configurations can share the exact same vocabulary mapping,
normalization rule, and input bytes while still splitting the same prompt into
different token IDs—even when the total token count happens to agree. In BPE,
the **ranked merge priority list** determines which adjacent pair is combined
first. If two merges compete on overlapping symbols, reversing their rank
changes the intermediate symbols and final token IDs without changing either
the vocabulary table or the token count.

Treat merge priority evidence as its own independently pinned artifact:

- **Match:** vocabulary, normalization, and ranked merge priority all match
  their independent pins. Tokenization comparison passes (hardware and service
  prerequisites from `MODELS.md` still apply independently).
- **Mismatch:** any pin differs, including reversed merge priority. **Hold**
  before prompt use even when the token count agrees or a control prompt is
  unaffected.
- **Unknown:** merge priority evidence is missing or unavailable. **Hold**
  before prompt use even when vocabulary, normalization, and token count match.

## Toy BPE fixture and independent pins

The fixture fixes normalization to `none:utf8-chars` (split the UTF-8 byte
sequence directly into single-character symbols with no case folding or
whitespace rewriting). Every case uses the identical vocabulary serialized as
canonical JSON (`sort_keys=True, separators=(",", ":")`) and UTF-8 ranked merge
text (one space-separated pair per line, trailing newline, rank order top to
bottom).

All SHA-256 digests are computed over exact UTF-8 bytes and represent byte
consistency with an independent record, not authorship.

```json
{
  "normalization": {
    "rule": "none:utf8-chars",
    "sha256": "43dc2d8c92f511bbbecae635047ac191cad7c861232d1b5f5fd10fdb7f716bd7"
  },
  "vocabulary": {
    "entries": {
      "a": 0,
      "b": 1,
      "c": 2,
      "ab": 3,
      "bc": 4
    },
    "canonical_json": "{\"a\":0,\"ab\":3,\"b\":1,\"bc\":4,\"c\":2}",
    "sha256": "8d4e9d8bbd00db3850b91ad864cc0915095329363f56067015172a983b5dc065"
  },
  "intended": {
    "normalization_rule": "none:utf8-chars",
    "normalization_sha256": "43dc2d8c92f511bbbecae635047ac191cad7c861232d1b5f5fd10fdb7f716bd7",
    "vocabulary_sha256": "8d4e9d8bbd00db3850b91ad864cc0915095329363f56067015172a983b5dc065",
    "merge_revision": "<synthetic-merges-r1>",
    "merge_rules": [["a", "b"], ["b", "c"]],
    "merge_text": "a b\nb c\n",
    "merge_rules_sha256": "974fc280eefeb7bad5e87c2edef595aef398f15ba0681585b2cffe69e345bccd"
  },
  "inputs": {
    "competing": {
      "text": "abc",
      "utf8_hex": "616263",
      "sha256": "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
      "initial_symbols": ["a", "b", "c"]
    },
    "control": {
      "text": "ab",
      "utf8_hex": "6162",
      "sha256": "fb8e20fc2e4c3f248c60c39bd652f3c1347298bb977b8b4d5903b85055620603",
      "initial_symbols": ["a", "b"]
    }
  }
}
```

## Worked merge-priority cases

In every case below, the vocabulary and normalization rule match the intended
pins. The cases differ only in the observed merge priority evidence and the
selected input string.

| Case | Input | Merge ranks | Intermediate steps | Final symbols | Token IDs | Count | Merge pin | Tokenization decision |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `exact_match` | `abc` (`616263`) | 0: `a b`, 1: `b c` | `["a","b","c"]` -> `["ab","c"]` | `["ab","c"]` | `[3, 2]` | 2 | `match` | `allow_tokenization` |
| `reversed_priority` | `abc` (`616263`) | 0: `b c`, 1: `a b` | `["a","b","c"]` -> `["a","bc"]` | `["a","bc"]` | `[0, 4]` | 2 | `mismatch` | `hold` |
| `missing_priority` | `abc` (`616263`) | missing (`null`) | unavailable | unavailable | unavailable | unavailable | `unknown` | `hold` |
| `control_unaffected` | `ab` (`6162`) | 0: `b c`, 1: `a b` | `["a","b"]` -> `["ab"]` | `["ab"]` | `[3]` | 1 | `mismatch` | `hold` |

Notice two traps demonstrated by this table:

1. In `reversed_priority`, the token count is still `2`—matching `exact_match`—
   yet the segmentation changed from `["ab", "c"]` (`[3, 2]`) to `["a", "bc"]`
   (`[0, 4]`).
2. In `control_unaffected`, the control string `"ab"` produces the exact same
   symbols (`["ab"]`), token IDs (`[3]`), and count (`1`) under both merge
   orders. A control string unaffected by the reversal cannot clear a
   mismatched or missing merge priority pin.

```json
{
  "cases": {
    "exact_match": {
      "input": "competing",
      "normalization_rule": "none:utf8-chars",
      "vocabulary_sha256": "8d4e9d8bbd00db3850b91ad864cc0915095329363f56067015172a983b5dc065",
      "merge_revision": "<synthetic-merges-r1>",
      "merge_rules": [["a", "b"], ["b", "c"]],
      "merge_text": "a b\nb c\n",
      "merge_rules_sha256": "974fc280eefeb7bad5e87c2edef595aef398f15ba0681585b2cffe69e345bccd",
      "intermediate_symbols": [
        ["a", "b", "c"],
        ["ab", "c"]
      ],
      "final_symbols": ["ab", "c"],
      "token_ids": [3, 2],
      "token_count": 2,
      "pin_status": "match",
      "tokenization_decision": "allow_tokenization",
      "reason": "vocabulary, normalization, and ranked merge priority match intended pins"
    },
    "reversed_priority": {
      "input": "competing",
      "normalization_rule": "none:utf8-chars",
      "vocabulary_sha256": "8d4e9d8bbd00db3850b91ad864cc0915095329363f56067015172a983b5dc065",
      "merge_revision": "<synthetic-merges-r2>",
      "merge_rules": [["b", "c"], ["a", "b"]],
      "merge_text": "b c\na b\n",
      "merge_rules_sha256": "3fe1640608d2e82206331ccb23579a4f5793fbe35de96ed04f6e6f7271ecc8fc",
      "intermediate_symbols": [
        ["a", "b", "c"],
        ["a", "bc"]
      ],
      "final_symbols": ["a", "bc"],
      "token_ids": [0, 4],
      "token_count": 2,
      "pin_status": "mismatch",
      "tokenization_decision": "hold",
      "reason": "hold: merge priority pin mismatch changes segmentation and token IDs even though token count agrees (2 == 2)"
    },
    "missing_priority": {
      "input": "competing",
      "normalization_rule": "none:utf8-chars",
      "vocabulary_sha256": "8d4e9d8bbd00db3850b91ad864cc0915095329363f56067015172a983b5dc065",
      "merge_revision": null,
      "merge_rules": null,
      "merge_text": null,
      "merge_rules_sha256": null,
      "intermediate_symbols": null,
      "final_symbols": null,
      "token_ids": null,
      "token_count": null,
      "pin_status": "unknown",
      "tokenization_decision": "hold",
      "reason": "hold: merge priority evidence is missing; matching vocabulary and normalization cannot establish identical tokenization"
    },
    "control_unaffected": {
      "input": "control",
      "normalization_rule": "none:utf8-chars",
      "vocabulary_sha256": "8d4e9d8bbd00db3850b91ad864cc0915095329363f56067015172a983b5dc065",
      "merge_revision": "<synthetic-merges-r2>",
      "merge_rules": [["b", "c"], ["a", "b"]],
      "merge_text": "b c\na b\n",
      "merge_rules_sha256": "3fe1640608d2e82206331ccb23579a4f5793fbe35de96ed04f6e6f7271ecc8fc",
      "intermediate_symbols": [
        ["a", "b"],
        ["ab"]
      ],
      "final_symbols": ["ab"],
      "token_ids": [3],
      "token_count": 1,
      "pin_status": "mismatch",
      "tokenization_decision": "hold",
      "reason": "hold: control string output is unaffected by reversal, but merge priority pin still mismatches"
    }
  }
}
```

## Synthetic hardware dry-run walkthrough

Both synthetic hardware inventories from `MODELS.md` go through the exact same
offline merge-priority check. Neither hardware probe supplies tokenizer merge
priority evidence, effective memory availability, or backend readiness. Even
when `exact_match` clears the tokenization pin check, overall prompt readiness
remains `hold` until the separate hardware and service prerequisites in
`MODELS.md` are verified.

```json
{
  "hardware_checks": [
    {
      "inventory": "x86_64",
      "source_doc": "MODELS.md#offline-synthetic-hardware-dry-run",
      "os": "linux",
      "architecture": "x86_64",
      "cpu_features": ["avx2", "sse4_2"],
      "effective_available_bytes": null,
      "gpu_backend_status": "not_checked",
      "cases": {
        "exact_match": {
          "tokenization_decision": "allow_tokenization",
          "prompt_use_decision": "hold",
          "open_prerequisites": ["effective_available_bytes_unknown", "service_identity_unverified"]
        },
        "reversed_priority": {
          "tokenization_decision": "hold",
          "prompt_use_decision": "hold",
          "open_prerequisites": ["merge_priority_mismatch", "effective_available_bytes_unknown", "service_identity_unverified"]
        },
        "missing_priority": {
          "tokenization_decision": "hold",
          "prompt_use_decision": "hold",
          "open_prerequisites": ["merge_priority_unknown", "effective_available_bytes_unknown", "service_identity_unverified"]
        },
        "control_unaffected": {
          "tokenization_decision": "hold",
          "prompt_use_decision": "hold",
          "open_prerequisites": ["merge_priority_mismatch", "effective_available_bytes_unknown", "service_identity_unverified"]
        }
      }
    },
    {
      "inventory": "aarch64",
      "source_doc": "MODELS.md#offline-synthetic-hardware-dry-run",
      "os": "linux",
      "architecture": "aarch64",
      "cpu_features": ["asimd", "neon"],
      "effective_available_bytes": null,
      "gpu_backend_status": "not_checked",
      "cases": {
        "exact_match": {
          "tokenization_decision": "allow_tokenization",
          "prompt_use_decision": "hold",
          "open_prerequisites": ["memory_unknown", "accelerator_placement_unknown", "service_identity_unverified"]
        },
        "reversed_priority": {
          "tokenization_decision": "hold",
          "prompt_use_decision": "hold",
          "open_prerequisites": ["merge_priority_mismatch", "memory_unknown", "accelerator_placement_unknown", "service_identity_unverified"]
        },
        "missing_priority": {
          "tokenization_decision": "hold",
          "prompt_use_decision": "hold",
          "open_prerequisites": ["merge_priority_unknown", "memory_unknown", "accelerator_placement_unknown", "service_identity_unverified"]
        },
        "control_unaffected": {
          "tokenization_decision": "hold",
          "prompt_use_decision": "hold",
          "open_prerequisites": ["merge_priority_mismatch", "memory_unknown", "accelerator_placement_unknown", "service_identity_unverified"]
        }
      }
    }
  ]
}
```

## Verify offline

From the repository root, run the standard library verification test:

```sh
python3.13 -B -m unittest discover -s openclaw/skills/tests -p 'test_strata_merges.py' -v
```
