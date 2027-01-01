# Strata split-media transfer worksheet

This is an **offline companion worksheet** to [MODELS.md](MODELS.md#strata-preparation-worksheet) for an external operator moving a pinned artifact larger than a transfer medium's single-file limit. It contains documentation and synthetic placeholders only: no downloader, no real storage devices, no runtime provisioning, no service start, and no upstream Strata support claims.

Keep live endpoints, real local paths, device identifiers, credentials, and model bytes out of shared notes. Record only sanitized outcomes, revision labels, and hold reasons outside the private operator record.

## Transport pieces vs model shards

Split-media transport pieces and format-level model shards solve different problems and must not be conflated.

| Property | Transport pieces | Model shards |
| --- | --- | --- |
| Purpose | Fit a single pinned artifact onto a transfer medium with a single-file size limit | Partition model weights according to the model format specification |
| Created by | Operator's offline packaging or transfer step | Upstream model author or packager |
| Consumed by loader? | **No** — never pass transport pieces to a model loader | **Yes**, when the loader and format specification explicitly support multi-shard loading |
| Verification record | Independently retained ordered piece list (index, revision, byte range, length, piece SHA-256) plus the original build or model pin | Individual shard pins and metadata revision defined by the model record |
| Acceptance rule | Reassemble in exact byte-range order and verify the complete artifact against the original build or model pin before accepting | Verify every shard pin and format metadata before loading |

Never hand transport pieces to a runtime loader, and never relabel an arbitrary byte-range split as a model shard.

## Synthetic routes across both inventories

The example below carries one 40-byte placeholder bundle (`<synthetic-bundle-r1>`) across both synthetic hardware inventories from [MODELS.md](MODELS.md#offline-synthetic-hardware-dry-run). The inventory observations remain unchanged; this worksheet adds no hardware probe claims, memory budgets, or accelerator support claims.

- **Route A (`direct_copy`, `<synthetic-x86-inventory>`)**: Linux `x86_64` with `sse4_2 avx2` on 4 of 8 logical CPUs and `effective_available_bytes: null`. The synthetic transfer medium allows up to 64 bytes per file, so the 40-byte bundle moves as a single direct copy without splitting. Verify the copied file's length and SHA-256 against the original pin before accepting. Provisional native target remains `x86_64` to investigate; the 8K context hold and unknown upstream support stay in force.
- **Route B (`local_reassembly`, `<synthetic-arm-inventory>`)**: Linux `aarch64` with `neon asimd` on 4 allowed CPUs, overlapping Intel PCI/DRM views, and unknown memory limits. The synthetic transfer medium allows at most 16 bytes per file, so the same 40-byte bundle moves as three ordered transport pieces (`[0, 16)`, `[16, 32)`, `[32, 40)`) and is reassembled locally into one complete artifact. Verify every piece against the independently retained list, then verify the reassembled artifact against the original pin before accepting. Provisional native target remains `aarch64` to research; memory, accelerator placement, and upstream support holds stay in force.

### Worked placeholder bundle and route plan

All byte ranges are 0-indexed, half-open intervals `[start_byte, end_byte)`. The expected digests are fixed SHA-256 values of the synthetic hex bytes below. A matching SHA-256 establishes byte consistency only, not authorship or runtime compatibility.

```json
{
  "bundle": {
    "artifact_id": "<synthetic-bundle>",
    "revision": "<synthetic-bundle-r1>",
    "total_length": 40,
    "payload_hex": "5354524154412d53594e5448455449432d42554e444c452d52312d5041594c4f41442d303030310a",
    "original_pin_sha256": "68bee1f2794c8457e5501a236e6c4302d2a0262abe638df9adaf6360a4995155"
  },
  "routes": {
    "direct_copy": {
      "inventory": "<synthetic-x86-inventory>",
      "architecture": "x86_64",
      "transfer_mode": "direct_copy",
      "media_single_file_limit_bytes": 64,
      "split_required": false,
      "destination_free_bytes": 64,
      "provisional_status": "investigate",
      "context_8k_decision": "hold",
      "expected_decision": "accept"
    },
    "local_reassembly": {
      "inventory": "<synthetic-arm-inventory>",
      "architecture": "aarch64",
      "transfer_mode": "local_reassembly",
      "media_single_file_limit_bytes": 16,
      "split_required": true,
      "destination_free_bytes": 128,
      "provisional_status": "research",
      "context_8k_decision": "hold",
      "expected_decision": "accept"
    }
  },
  "retained_piece_list": [
    {
      "index": 0,
      "piece_id": "bundle.part-000",
      "revision": "<synthetic-bundle-r1>",
      "start_byte": 0,
      "end_byte": 16,
      "length": 16,
      "bytes_hex": "5354524154412d53594e544845544943",
      "sha256": "6b44c07483b0801d41889999115425bfab0ea6e5ced8403c02ac95e036b5eb8c"
    },
    {
      "index": 1,
      "piece_id": "bundle.part-001",
      "revision": "<synthetic-bundle-r1>",
      "start_byte": 16,
      "end_byte": 32,
      "length": 16,
      "bytes_hex": "2d42554e444c452d52312d5041594c4f",
      "sha256": "3f8c631aad7581c7ab0cd02fadbf684cc01df4b641aa126c4abff0ecdefa8d57"
    },
    {
      "index": 2,
      "piece_id": "bundle.part-002",
      "revision": "<synthetic-bundle-r1>",
      "start_byte": 32,
      "end_byte": 40,
      "length": 8,
      "bytes_hex": "41442d303030310a",
      "sha256": "a95e0af2e09bc6a0f19da37f1669a5677d08450deaff1d2130163386da47119b"
    }
  ]
}
```

## Verification order

Follow these checks in order before accepting any transferred artifact:

1. **Retained list integrity**: Obtain the piece list independently from the transfer medium. Confirm every entry belongs to the same revision, indices are sequential (`0, 1, ..., n-1`) with no duplicates, each `length` equals `end_byte - start_byte`, and the half-open ranges are contiguous from `0` to `total_length` with no gaps or overlaps.
2. **Destination capacity check**: Before writing the reassembled artifact, confirm the destination itself has enough free capacity to store the complete result (plus staging space if pieces and the reassembled file coexist). If the destination cannot store the result, **hold** and do not write partial output as complete.
3. **Piece verification**: For each received transport piece in ascending range order, verify presence, matching revision, exact byte length, and exact SHA-256 against the independently retained list. Reject or hold on any missing, repeated, out-of-order, truncated, stale, or mixed-revision piece.
4. **Local reassembly**: Concatenate verified pieces strictly in ascending byte-range order into a staging location. Never concatenate pieces in arrival order without verifying their indices and byte ranges.
5. **Final pin check**: Hash the complete reassembled artifact and compare both its `total_length` and SHA-256 against the original build or model pin from the pre-transfer record. **Passing every piece check is necessary but not sufficient**: individually consistent pieces can still assemble into the wrong final digest if the piece list itself does not match the original pin.

## Worked failure and recovery cases

These synthetic cases exercise the acceptance gate against the 40-byte placeholder bundle above. `hold` and `reject` leave the destination unpromoted and require operator reconciliation before retry or cleanup.

```json
{
  "cases": {
    "direct_copy_match": {
      "route": "direct_copy",
      "destination_free_bytes": 64,
      "payload_hex": "5354524154412d53594e5448455449432d42554e444c452d52312d5041594c4f41442d303030310a",
      "expected_decision": "accept"
    },
    "reassembly_match": {
      "route": "local_reassembly",
      "destination_free_bytes": 128,
      "pieces": [
        {"index": 0, "revision": "<synthetic-bundle-r1>", "start_byte": 0, "end_byte": 16, "bytes_hex": "5354524154412d53594e544845544943", "sha256": "6b44c07483b0801d41889999115425bfab0ea6e5ced8403c02ac95e036b5eb8c"},
        {"index": 1, "revision": "<synthetic-bundle-r1>", "start_byte": 16, "end_byte": 32, "bytes_hex": "2d42554e444c452d52312d5041594c4f", "sha256": "3f8c631aad7581c7ab0cd02fadbf684cc01df4b641aa126c4abff0ecdefa8d57"},
        {"index": 2, "revision": "<synthetic-bundle-r1>", "start_byte": 32, "end_byte": 40, "bytes_hex": "41442d303030310a", "sha256": "a95e0af2e09bc6a0f19da37f1669a5677d08450deaff1d2130163386da47119b"}
      ],
      "expected_decision": "accept"
    },
    "missing_piece": {
      "route": "local_reassembly",
      "destination_free_bytes": 128,
      "pieces": [
        {"index": 0, "revision": "<synthetic-bundle-r1>", "start_byte": 0, "end_byte": 16, "bytes_hex": "5354524154412d53594e544845544943", "sha256": "6b44c07483b0801d41889999115425bfab0ea6e5ced8403c02ac95e036b5eb8c"},
        {"index": 2, "revision": "<synthetic-bundle-r1>", "start_byte": 32, "end_byte": 40, "bytes_hex": "41442d303030310a", "sha256": "a95e0af2e09bc6a0f19da37f1669a5677d08450deaff1d2130163386da47119b"}
      ],
      "expected_decision": "hold",
      "reason": "missing_piece"
    },
    "repeated_piece": {
      "route": "local_reassembly",
      "destination_free_bytes": 128,
      "pieces": [
        {"index": 0, "revision": "<synthetic-bundle-r1>", "start_byte": 0, "end_byte": 16, "bytes_hex": "5354524154412d53594e544845544943", "sha256": "6b44c07483b0801d41889999115425bfab0ea6e5ced8403c02ac95e036b5eb8c"},
        {"index": 1, "revision": "<synthetic-bundle-r1>", "start_byte": 16, "end_byte": 32, "bytes_hex": "2d42554e444c452d52312d5041594c4f", "sha256": "3f8c631aad7581c7ab0cd02fadbf684cc01df4b641aa126c4abff0ecdefa8d57"},
        {"index": 1, "revision": "<synthetic-bundle-r1>", "start_byte": 16, "end_byte": 32, "bytes_hex": "2d42554e444c452d52312d5041594c4f", "sha256": "3f8c631aad7581c7ab0cd02fadbf684cc01df4b641aa126c4abff0ecdefa8d57"}
      ],
      "expected_decision": "hold",
      "reason": "repeated_piece"
    },
    "transposed_pieces": {
      "route": "local_reassembly",
      "destination_free_bytes": 128,
      "pieces": [
        {"index": 0, "revision": "<synthetic-bundle-r1>", "start_byte": 0, "end_byte": 16, "bytes_hex": "5354524154412d53594e544845544943", "sha256": "6b44c07483b0801d41889999115425bfab0ea6e5ced8403c02ac95e036b5eb8c"},
        {"index": 2, "revision": "<synthetic-bundle-r1>", "start_byte": 32, "end_byte": 40, "bytes_hex": "41442d303030310a", "sha256": "a95e0af2e09bc6a0f19da37f1669a5677d08450deaff1d2130163386da47119b"},
        {"index": 1, "revision": "<synthetic-bundle-r1>", "start_byte": 16, "end_byte": 32, "bytes_hex": "2d42554e444c452d52312d5041594c4f", "sha256": "3f8c631aad7581c7ab0cd02fadbf684cc01df4b641aa126c4abff0ecdefa8d57"}
      ],
      "expected_decision": "hold",
      "reason": "transposed_pieces"
    },
    "mixed_revision": {
      "route": "local_reassembly",
      "destination_free_bytes": 128,
      "pieces": [
        {"index": 0, "revision": "<synthetic-bundle-r1>", "start_byte": 0, "end_byte": 16, "bytes_hex": "5354524154412d53594e544845544943", "sha256": "6b44c07483b0801d41889999115425bfab0ea6e5ced8403c02ac95e036b5eb8c"},
        {"index": 1, "revision": "<synthetic-bundle-r2>", "start_byte": 16, "end_byte": 32, "bytes_hex": "524556322d414c542d50494543452d31", "sha256": "dd2c97885f76122fa171501cb9c5abfae693af6c2ec0107d437823a6b78e1f65"},
        {"index": 2, "revision": "<synthetic-bundle-r1>", "start_byte": 32, "end_byte": 40, "bytes_hex": "41442d303030310a", "sha256": "a95e0af2e09bc6a0f19da37f1669a5677d08450deaff1d2130163386da47119b"}
      ],
      "expected_decision": "hold",
      "reason": "mixed_revision"
    },
    "consistent_pieces_wrong_final_digest": {
      "route": "local_reassembly",
      "destination_free_bytes": 128,
      "alternate_piece_list": [
        {"index": 0, "revision": "<synthetic-bundle-r1>", "start_byte": 0, "end_byte": 16, "length": 16, "sha256": "6b44c07483b0801d41889999115425bfab0ea6e5ced8403c02ac95e036b5eb8c"},
        {"index": 1, "revision": "<synthetic-bundle-r1>", "start_byte": 16, "end_byte": 32, "length": 16, "sha256": "3f8c631aad7581c7ab0cd02fadbf684cc01df4b641aa126c4abff0ecdefa8d57"},
        {"index": 2, "revision": "<synthetic-bundle-r1>", "start_byte": 32, "end_byte": 40, "length": 8, "sha256": "ecc153c189c0395cd2b294585d5097038e838b30af6e4e0c984e5812ec80b925"}
      ],
      "pieces": [
        {"index": 0, "revision": "<synthetic-bundle-r1>", "start_byte": 0, "end_byte": 16, "bytes_hex": "5354524154412d53594e544845544943", "sha256": "6b44c07483b0801d41889999115425bfab0ea6e5ced8403c02ac95e036b5eb8c"},
        {"index": 1, "revision": "<synthetic-bundle-r1>", "start_byte": 16, "end_byte": 32, "bytes_hex": "2d42554e444c452d52312d5041594c4f", "sha256": "3f8c631aad7581c7ab0cd02fadbf684cc01df4b641aa126c4abff0ecdefa8d57"},
        {"index": 2, "revision": "<synthetic-bundle-r1>", "start_byte": 32, "end_byte": 40, "bytes_hex": "41442d303030320a", "sha256": "ecc153c189c0395cd2b294585d5097038e838b30af6e4e0c984e5812ec80b925"}
      ],
      "reassembled_sha256": "1e1ae2256cb6d5730fd4b192dc8fcf13e666d8c050506436e6b5c3dc4b1489d7",
      "expected_decision": "reject",
      "reason": "final_pin_mismatch"
    },
    "interrupted_transfer": {
      "route": "local_reassembly",
      "destination_free_bytes": 128,
      "pieces": [
        {"index": 0, "revision": "<synthetic-bundle-r1>", "start_byte": 0, "end_byte": 16, "bytes_hex": "5354524154412d53594e544845544943", "sha256": "6b44c07483b0801d41889999115425bfab0ea6e5ced8403c02ac95e036b5eb8c"},
        {"index": 1, "revision": "<synthetic-bundle-r1>", "start_byte": 16, "end_byte": 32, "bytes_hex": "2d42554e444c452d52312d5041594c4f", "sha256": "3f8c631aad7581c7ab0cd02fadbf684cc01df4b641aa126c4abff0ecdefa8d57"},
        {"index": 2, "revision": "<synthetic-bundle-r1>", "start_byte": 32, "end_byte": 37, "bytes_hex": "41442d3030", "sha256": "d33e83905c300c8821106a0e798bfacc4474e582c67d9ec3d4b5c6e5b93cf362"}
      ],
      "verified_keep_indices": [0, 1],
      "incomplete_retry_indices": [2],
      "expected_decision": "hold",
      "reason": "interrupted_piece"
    },
    "replace_stale_piece": {
      "route": "local_reassembly",
      "destination_free_bytes": 128,
      "stale_piece": {
        "index": 1,
        "revision": "<synthetic-bundle-r0>",
        "start_byte": 16,
        "end_byte": 32,
        "bytes_hex": "524556302d4f4c442d50494543452d31",
        "sha256": "c26d8420bb782547509f6b7f3c949f175cf60a800fbe85aee815893b68183977"
      },
      "replacement_piece": {
        "index": 1,
        "revision": "<synthetic-bundle-r1>",
        "start_byte": 16,
        "end_byte": 32,
        "bytes_hex": "2d42554e444c452d52312d5041594c4f",
        "sha256": "3f8c631aad7581c7ab0cd02fadbf684cc01df4b641aa126c4abff0ecdefa8d57"
      },
      "expected_decision_before_replace": "hold",
      "expected_decision_after_replace": "accept"
    },
    "destination_capacity_hold": {
      "route": "local_reassembly",
      "destination_free_bytes": 39,
      "required_result_bytes": 40,
      "required_with_coexisting_pieces_bytes": 80,
      "expected_decision": "hold",
      "reason": "insufficient_destination_capacity"
    }
  }
}
```

### Handling interruption and stale-piece replacement

- **Interrupted transfer**: Stop before reassembly. Keep verified pieces (`0` and `1`) untouched, record piece `2` as incomplete (5 of 8 bytes received), and re-transfer only the missing or truncated piece. Repeat all piece checks and the final pin check after recovery.
- **Stale-piece replacement**: A piece from an earlier revision (`<synthetic-bundle-r0>`) fails the revision and digest checks even when its length and byte range happen to match. Hold while the stale piece is present, replace only that piece with the verified `<synthetic-bundle-r1>` piece, then re-verify the full sequence and final pin.
- **Destination capacity hold**: A destination with 39 free bytes cannot hold the 40-byte artifact (nor the 80 bytes needed when pieces and the reassembled output coexist). Hold before writing output; do not silently truncate, overwrite source media, or delete pinned data to make room.

## Cleanup and closeout

Keep cleanup strictly separated by ownership:

| Category | Disposition |
| --- | --- |
| Disposable staging and partial transfer files created for this run | Remove only after verified acceptance (or authorized abort closeout), under local handling rules |
| Independently retained piece list, original pin record, and transfer log | Retain intact as evidence |
| Source bundle, pinned artifacts, and pre-existing operator data | Never delete as transfer scratch |
| Unresolved, interrupted, or rejected pieces | Preserve privately for operator reconciliation before removal |

When ownership or disposition is unclear, leave the item untouched and preserve the evidence privately.
