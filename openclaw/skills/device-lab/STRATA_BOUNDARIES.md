# Strata pre-merge splitting boundaries companion

This standalone companion extends the [Strata preparation worksheet](MODELS.md#strata-preparation-worksheet)
with offline examples of how text is split **before** token merging. It uses
only synthetic placeholders and toy rules.

This document does not claim upstream behavior, does not invoke a tokenizer,
does not fetch artifacts, and does not run a service.

## Why splitting rules matter before merging

Even when an operator pins the exact same vocabulary, applies identical
normalization, and uses the exact same merge priorities, splitting the rendered
string into different pre-merge pieces prevents merges from crossing those
boundaries. Moving whitespace or punctuation onto a neighboring piece can:

- change the number of resulting input tokens, shifting remaining context after
  reserving output;
- produce **different token IDs and UTF-8 byte ranges with equal token counts**;
- leave compatibility **unknown** when the locally declared splitting rule is
  missing.

Keep every splitting rule comparison separate from hardware readiness and
earlier holds. Matching a splitting rule never clears a hardware hold.

## Worked toy splitting comparison

The synthetic rendered string below is `"café,  hi!"` (10 Unicode code
points, 11 UTF-8 bytes). It includes a multibyte UTF-8 character (`é`, bytes
`c3 a9` at `[3, 5)`) and repeated ASCII spaces (`"  "`, bytes `20 20` at
`[6, 8)`). Every rule below shares:

- identical normalization (`<synthetic-norm-nfc>`);
- identical toy vocabulary (IDs `1` through `18`);
- identical ordered merge priorities (applied only within each piece).

The context budget (`8192` window, `1024` reserved output, `7168` available
input tokens) is a synthetic arithmetic example that reuses the `8192` token
figure from `MODELS.md`. Both earlier hardware holds remain in force.

```json
{
  "rendered_string": "café,  hi!",
  "utf8_byte_length": 11,
  "code_point_length": 10,
  "normalization": "<synthetic-norm-nfc>",
  "vocabulary": {
    "c": 1,
    "a": 2,
    "f": 3,
    "é": 4,
    ",": 5,
    " ": 6,
    "h": 7,
    "i": 8,
    "!": 9,
    "ca": 10,
    "caf": 11,
    "café": 12,
    "hi": 13,
    "  ": 14,
    "  hi": 15,
    ",  ": 16,
    "café,": 17,
    "hi!": 18
  },
  "merge_priorities": [
    ["c", "a", "ca"],
    ["ca", "f", "caf"],
    ["caf", "é", "café"],
    ["h", "i", "hi"],
    [" ", " ", "  "],
    ["  ", "hi", "  hi"],
    [",", "  ", ",  "],
    ["café", ",", "café,"],
    ["hi", "!", "hi!"]
  ],
  "pinned_rule_id": "attach_leading_space",
  "context_budget": {
    "context_window_tokens": 8192,
    "reserved_output_tokens": 1024,
    "available_input_tokens": 7168
  },
  "rules": {
    "attach_leading_space": {
      "pattern": " +[^\\s,!?;:.]+|[^\\s,!?;:.]+|[,!?;:.]+| +",
      "compatibility": "match",
      "pieces": [
        {"text": "café", "byte_start": 0, "byte_end": 5, "utf8_hex": "636166c3a9"},
        {"text": ",", "byte_start": 5, "byte_end": 6, "utf8_hex": "2c"},
        {"text": "  hi", "byte_start": 6, "byte_end": 10, "utf8_hex": "20206869"},
        {"text": "!", "byte_start": 10, "byte_end": 11, "utf8_hex": "21"}
      ],
      "tokens": [
        {"text": "café", "id": 12, "byte_start": 0, "byte_end": 5},
        {"text": ",", "id": 5, "byte_start": 5, "byte_end": 6},
        {"text": "  hi", "id": 15, "byte_start": 6, "byte_end": 10},
        {"text": "!", "id": 9, "byte_start": 10, "byte_end": 11}
      ],
      "token_count": 4,
      "remaining_context_tokens": 7164
    },
    "attach_trailing_space": {
      "pattern": "[^\\s,!?;:.]+ +|[^\\s,!?;:.]+|[,!?;:.]+ +|[,!?;:.]+| +",
      "compatibility": "mismatch",
      "pieces": [
        {"text": "café", "byte_start": 0, "byte_end": 5, "utf8_hex": "636166c3a9"},
        {"text": ",  ", "byte_start": 5, "byte_end": 8, "utf8_hex": "2c2020"},
        {"text": "hi", "byte_start": 8, "byte_end": 10, "utf8_hex": "6869"},
        {"text": "!", "byte_start": 10, "byte_end": 11, "utf8_hex": "21"}
      ],
      "tokens": [
        {"text": "café", "id": 12, "byte_start": 0, "byte_end": 5},
        {"text": ",  ", "id": 16, "byte_start": 5, "byte_end": 8},
        {"text": "hi", "id": 13, "byte_start": 8, "byte_end": 10},
        {"text": "!", "id": 9, "byte_start": 10, "byte_end": 11}
      ],
      "token_count": 4,
      "remaining_context_tokens": 7164
    },
    "separate_all_classes": {
      "pattern": "[^\\s,!?;:.]+|[,!?;:.]+| +",
      "compatibility": "mismatch",
      "pieces": [
        {"text": "café", "byte_start": 0, "byte_end": 5, "utf8_hex": "636166c3a9"},
        {"text": ",", "byte_start": 5, "byte_end": 6, "utf8_hex": "2c"},
        {"text": "  ", "byte_start": 6, "byte_end": 8, "utf8_hex": "2020"},
        {"text": "hi", "byte_start": 8, "byte_end": 10, "utf8_hex": "6869"},
        {"text": "!", "byte_start": 10, "byte_end": 11, "utf8_hex": "21"}
      ],
      "tokens": [
        {"text": "café", "id": 12, "byte_start": 0, "byte_end": 5},
        {"text": ",", "id": 5, "byte_start": 5, "byte_end": 6},
        {"text": "  ", "id": 14, "byte_start": 6, "byte_end": 8},
        {"text": "hi", "id": 13, "byte_start": 8, "byte_end": 10},
        {"text": "!", "id": 9, "byte_start": 10, "byte_end": 11}
      ],
      "token_count": 5,
      "remaining_context_tokens": 7163
    },
    "isolate_spaces_attach_punct": {
      "pattern": "[^\\s,!?;:.]+[,!?;:.]+|[^\\s,!?;:.]+|[,!?;:.]+| +",
      "compatibility": "mismatch",
      "pieces": [
        {"text": "café,", "byte_start": 0, "byte_end": 6, "utf8_hex": "636166c3a92c"},
        {"text": "  ", "byte_start": 6, "byte_end": 8, "utf8_hex": "2020"},
        {"text": "hi!", "byte_start": 8, "byte_end": 11, "utf8_hex": "686921"}
      ],
      "tokens": [
        {"text": "café,", "id": 17, "byte_start": 0, "byte_end": 6},
        {"text": "  ", "id": 14, "byte_start": 6, "byte_end": 8},
        {"text": "hi!", "id": 18, "byte_start": 8, "byte_end": 11}
      ],
      "token_count": 3,
      "remaining_context_tokens": 7165
    },
    "missing_rule": {
      "pattern": null,
      "compatibility": "unknown",
      "pieces": null,
      "tokens": null,
      "token_count": null,
      "remaining_context_tokens": null
    }
  }
}
```

### Summary of rule outcomes

| Rule | Compatibility | Token count | Token IDs | Remaining context (`8192 - 1024 - input`) | Notes |
| --- | --- | --- | --- | --- | --- |
| `attach_leading_space` | `match` | 4 | `[12, 5, 15, 9]` | 7164 | Independently pinned toy rule |
| `attach_trailing_space` | `mismatch` | 4 | `[12, 16, 13, 9]` | 7164 | Equal token count and remaining context, but different IDs and UTF-8 byte boundaries |
| `separate_all_classes` | `mismatch` | 5 | `[12, 5, 14, 13, 9]` | 7163 | Longer input; 1 fewer token remains after output reserve |
| `isolate_spaces_attach_punct` | `mismatch` | 3 | `[17, 14, 18]` | 7165 | Shorter input; appears roomier than pinned, still incompatible |
| `missing_rule` | `unknown` | `null` | `null` | `null` | Local rule absent; compatibility cannot be established |

Every present rule covers bytes `[0, 11)` contiguously with no gaps and no
overlaps, and never splits inside the two-byte `é` sequence at `[3, 5)`.

## Synthetic inventory rule comparisons

Both synthetic inventories from [MODELS.md](MODELS.md#offline-synthetic-hardware-dry-run)
keep their earlier hardware holds in force regardless of whether the locally
declared splitting rule matches the independently pinned rule.

```json
{
  "inventories": [
    {
      "inventory": "<synthetic-x86-inventory>",
      "architecture": "x86_64",
      "provisional_target": "x86_64",
      "hardware_hold_in_force": true,
      "earlier_hardware_hold": "hold: effective_available_bytes is null; 8K decision unresolved; upstream target support and build flags unknown",
      "cases": {
        "matching_rule": {
          "pinned_rule": "<synthetic-split-leading-space>",
          "local_rule": "<synthetic-split-leading-space>",
          "rule_compatibility": "match",
          "token_count_equal": true,
          "hardware_hold_in_force": true,
          "overall_decision": "hold"
        },
        "equal_count_mismatch": {
          "pinned_rule": "<synthetic-split-leading-space>",
          "local_rule": "<synthetic-split-trailing-space>",
          "rule_compatibility": "mismatch",
          "token_count_equal": true,
          "hardware_hold_in_force": true,
          "overall_decision": "stop"
        },
        "different_length_mismatch": {
          "pinned_rule": "<synthetic-split-leading-space>",
          "local_rule": "<synthetic-split-separate-all>",
          "rule_compatibility": "mismatch",
          "token_count_equal": false,
          "hardware_hold_in_force": true,
          "overall_decision": "stop"
        },
        "missing_local_rule": {
          "pinned_rule": "<synthetic-split-leading-space>",
          "local_rule": null,
          "rule_compatibility": "unknown",
          "token_count_equal": null,
          "hardware_hold_in_force": true,
          "overall_decision": "hold"
        }
      }
    },
    {
      "inventory": "<synthetic-arm-inventory>",
      "architecture": "aarch64",
      "provisional_target": "aarch64",
      "hardware_hold_in_force": true,
      "earlier_hardware_hold": "hold: memory and effective limits unknown; overlapping Intel PCI/DRM views do not prove accelerator placement; upstream target support and service prerequisites unknown",
      "cases": {
        "matching_rule": {
          "pinned_rule": "<synthetic-split-leading-space>",
          "local_rule": "<synthetic-split-leading-space>",
          "rule_compatibility": "match",
          "token_count_equal": true,
          "hardware_hold_in_force": true,
          "overall_decision": "hold"
        },
        "equal_count_mismatch": {
          "pinned_rule": "<synthetic-split-leading-space>",
          "local_rule": "<synthetic-split-trailing-space>",
          "rule_compatibility": "mismatch",
          "token_count_equal": true,
          "hardware_hold_in_force": true,
          "overall_decision": "stop"
        },
        "different_length_mismatch": {
          "pinned_rule": "<synthetic-split-leading-space>",
          "local_rule": "<synthetic-split-separate-all>",
          "rule_compatibility": "mismatch",
          "token_count_equal": false,
          "hardware_hold_in_force": true,
          "overall_decision": "stop"
        },
        "missing_local_rule": {
          "pinned_rule": "<synthetic-split-leading-space>",
          "local_rule": null,
          "rule_compatibility": "unknown",
          "token_count_equal": null,
          "hardware_hold_in_force": true,
          "overall_decision": "hold"
        }
      }
    }
  ]
}
```

## Operator check

From the repository root, verify the companion examples, UTF-8 byte coverage,
inventory holds, and download allowlist entries:

```sh
python3.13 -B -m unittest discover -s openclaw/skills/tests -p 'test_strata_boundaries.py' -v
```

Use only private local records for real splitting rules, digests, and
inventories. Keep live endpoints, local model paths, and credentials out of
shared notes.
