# Strata Offline Source Extraction Companion

This document is a companion to the [Strata preparation worksheet](MODELS.md#strata-preparation-worksheet). It walks through a correct offline source bundle unpacked with the wrong directory layout, using placeholder archive members and an independently pinned relative tree.

Scope boundaries:

- **No extraction utility** is provided or invoked here.
- **No downloads** are performed or required.
- **No actual builds** are performed.
- **No upstream layout assumptions** are made; the member names and bytes below are synthetic placeholders.

A matching relative path and SHA-256 digest only confirm byte equality against the independently recorded pin. They do not prove authorship, upstream target support, hardware capacity, or runtime readiness.

## Independently pinned relative tree

All archive members belong to a single unchanged synthetic bundle rooted under `placeholder-source-v1/`. Stripping exactly `1` leading component yields the expected relative tree. The bundle includes:

- required top-level and nested inputs (`BUILD.manifest`, `src/entry.c`, `include/config.h`, `locks/runtime.lock`, `cmake/modules/target.cmake`),
- an optional second component (`extras/alt-profile.txt`), which may be omitted when not needed, or must match its independent digest when present,
- a nested sibling subproject (`subproject/BUILD.manifest`, `subproject/src/entry.c`) whose similarly named files illustrate how choosing the wrong top directory or stripping too many components leaves a plausible build file visible while selecting a different source.

```json
{
  "expected_root_prefix": "placeholder-source-v1",
  "expected_strip_components": 1,
  "archive_members": [
    {
      "archive_path": "placeholder-source-v1/BUILD.manifest",
      "payload_utf8": "build-manifest: primary-v1\n",
      "sha256": "c9aca7118ade3924d4b1f51554d43c63b0bd90c85b85fad5773ed29812300bc6"
    },
    {
      "archive_path": "placeholder-source-v1/src/entry.c",
      "payload_utf8": "entry: primary-v1\n",
      "sha256": "1c5cc8bf2845f8d41570a1e3ba5dee3d9ab5cfa398de4307ce18698afb7e76c6"
    },
    {
      "archive_path": "placeholder-source-v1/include/config.h",
      "payload_utf8": "config: primary-v1\n",
      "sha256": "89a2dc02fac74cbac56e8d6af1aa17c69da270b59844843cb7983b6283657879"
    },
    {
      "archive_path": "placeholder-source-v1/locks/runtime.lock",
      "payload_utf8": "lock: primary-v1\n",
      "sha256": "7f5a46935306c13dc9e99cf4bd8f00107219b1d7242c2e5f5054795f6793815b"
    },
    {
      "archive_path": "placeholder-source-v1/cmake/modules/target.cmake",
      "payload_utf8": "module: primary-v1\n",
      "sha256": "4e21291eb1ec8e28fb0dc5a354fc48f1712210cb7420c62f6e14654e2d8f1718"
    },
    {
      "archive_path": "placeholder-source-v1/extras/alt-profile.txt",
      "payload_utf8": "alt-profile: optional-v1\n",
      "sha256": "9d820f4743783731597385ff06a6baf0d8d6f64a2d7f978a71a65457e33bc975"
    },
    {
      "archive_path": "placeholder-source-v1/subproject/BUILD.manifest",
      "payload_utf8": "build-manifest: decoy-subproject\n",
      "sha256": "da165202ff16fa32843397010138192352377acaf63afe6da6414ac0c74fa725"
    },
    {
      "archive_path": "placeholder-source-v1/subproject/src/entry.c",
      "payload_utf8": "entry: decoy-subproject\n",
      "sha256": "316d9935935628431023f65c801502ead9eeac359c78862fa42de74deef10d1f"
    }
  ],
  "required": {
    "BUILD.manifest": "c9aca7118ade3924d4b1f51554d43c63b0bd90c85b85fad5773ed29812300bc6",
    "cmake/modules/target.cmake": "4e21291eb1ec8e28fb0dc5a354fc48f1712210cb7420c62f6e14654e2d8f1718",
    "include/config.h": "89a2dc02fac74cbac56e8d6af1aa17c69da270b59844843cb7983b6283657879",
    "locks/runtime.lock": "7f5a46935306c13dc9e99cf4bd8f00107219b1d7242c2e5f5054795f6793815b",
    "src/entry.c": "1c5cc8bf2845f8d41570a1e3ba5dee3d9ab5cfa398de4307ce18698afb7e76c6",
    "subproject/BUILD.manifest": "da165202ff16fa32843397010138192352377acaf63afe6da6414ac0c74fa725",
    "subproject/src/entry.c": "316d9935935628431023f65c801502ead9eeac359c78862fa42de74deef10d1f"
  },
  "optional": {
    "extras/alt-profile.txt": "9d820f4743783731597385ff06a6baf0d8d6f64a2d7f978a71a65457e33bc975"
  }
}
```

## Expected trace through extraction

| Archive member | Relative name (`strip_components=1`) | Role | SHA-256 byte commitment |
| --- | --- | --- | --- |
| `placeholder-source-v1/BUILD.manifest` | `BUILD.manifest` | required | `c9aca7118ade3924d4b1f51554d43c63b0bd90c85b85fad5773ed29812300bc6` |
| `placeholder-source-v1/src/entry.c` | `src/entry.c` | required | `1c5cc8bf2845f8d41570a1e3ba5dee3d9ab5cfa398de4307ce18698afb7e76c6` |
| `placeholder-source-v1/include/config.h` | `include/config.h` | required | `89a2dc02fac74cbac56e8d6af1aa17c69da270b59844843cb7983b6283657879` |
| `placeholder-source-v1/locks/runtime.lock` | `locks/runtime.lock` | required | `7f5a46935306c13dc9e99cf4bd8f00107219b1d7242c2e5f5054795f6793815b` |
| `placeholder-source-v1/cmake/modules/target.cmake` | `cmake/modules/target.cmake` | required | `4e21291eb1ec8e28fb0dc5a354fc48f1712210cb7420c62f6e14654e2d8f1718` |
| `placeholder-source-v1/extras/alt-profile.txt` | `extras/alt-profile.txt` | optional second component | `9d820f4743783731597385ff06a6baf0d8d6f64a2d7f978a71a65457e33bc975` |
| `placeholder-source-v1/subproject/BUILD.manifest` | `subproject/BUILD.manifest` | required | `da165202ff16fa32843397010138192352377acaf63afe6da6414ac0c74fa725` |
| `placeholder-source-v1/subproject/src/entry.c` | `subproject/src/entry.c` | required | `316d9935935628431023f65c801502ead9eeac359c78862fa42de74deef10d1f` |

## Failure modes and decision rules

Stop before build selection (`hold`) whenever any of the following occurs:

1. **Wrong top directory (`placeholder-source-v1/subproject`)**: `BUILD.manifest` and `src/entry.c` remain visible at the extraction root, so a superficial existence check looks healthy. However, their SHA-256 digests mismatch the pinned root files (selecting the decoy source), and all other required nested inputs are missing.
2. **Stripping too many components (`strip_components=2`)**: `placeholder-source-v1/BUILD.manifest` is dropped because it only has two path components. Meanwhile, `placeholder-source-v1/subproject/BUILD.manifest` is promoted to `BUILD.manifest` and `placeholder-source-v1/subproject/src/entry.c` is promoted to `src/entry.c`. A similarly named build file stays visible while selecting a different source, and nested inputs (`include/config.h`, `locks/runtime.lock`, `cmake/modules/target.cmake`, and optional `extras/alt-profile.txt`) are displaced to shallower paths (`config.h`, `runtime.lock`, `modules/target.cmake`, `alt-profile.txt`).
3. **Missing required input**: omitting `locks/runtime.lock` leaves the required set incomplete.
4. **Unexpected extra input**: an unpinned file such as `locks/override.lock` appears in the unpacked directory.
5. **Displaced input**: moving `locks/runtime.lock` to `runtime.lock` creates both a missing required input and an unexpected path sharing the same basename.
6. **Optional second component mismatch**: omitting `extras/alt-profile.txt` is allowed (`absent_optional`), but if it is present with different bytes, the mismatch forces `hold`.

## Two published synthetic inventories and extraction scenarios

The two inventory cases below reuse the exact synthetic observations from [Offline synthetic hardware dry run](MODELS.md#offline-synthetic-hardware-dry-run). Extraction verification checks only the unpacked relative tree; it never establishes upstream target support, effective memory capacity, or accelerator placement.

- **`x86_64` case**: Linux `x86_64`, four allowed CPUs with shared `avx2` and `sse4_2`, `effective_available_bytes: null`, GPU backend `not_checked`. Target `x86_64` remains `investigate`. Any extraction `hold` stops the worksheet before build selection; even after a clean extraction, the hypothetical 8K budget still requires separate effective-memory evidence.
- **`aarch64` case**: Linux `aarch64`, four allowed CPUs with shared `asimd` and `neon`, `effective_available_bytes: null`, overlapping Intel PCI (`1`) and DRM (`1`) counts that must not be added, GPU backend `not_checked`. Target `aarch64` remains `research`. Any extraction `hold` stops the worksheet before build selection; even after a clean extraction, memory and accelerator placement stay unresolved.

```json
{
  "inventory_cases": [
    {
      "name": "x86_64",
      "provisional_target": "x86_64",
      "provisional_status": "investigate",
      "effective_available_bytes": null,
      "gpu_backend_status": "not_checked"
    },
    {
      "name": "aarch64",
      "provisional_target": "aarch64",
      "provisional_status": "research",
      "effective_available_bytes": null,
      "gpu_backend_status": "not_checked",
      "pci_intel_count": 1,
      "drm_intel_count": 1
    }
  ],
  "scenarios": {
    "clean_reconstruction": {
      "missing_required": [],
      "mismatched": [],
      "unexpected": [],
      "displaced": [],
      "optional_status": {
        "extras/alt-profile.txt": "match"
      },
      "decision": "proceed_to_build_selection_review"
    },
    "clean_without_optional": {
      "missing_required": [],
      "mismatched": [],
      "unexpected": [],
      "displaced": [],
      "optional_status": {
        "extras/alt-profile.txt": "absent_optional"
      },
      "decision": "proceed_to_build_selection_review"
    },
    "optional_component_mismatch": {
      "missing_required": [],
      "mismatched": [
        "extras/alt-profile.txt"
      ],
      "unexpected": [],
      "displaced": [],
      "optional_status": {
        "extras/alt-profile.txt": "mismatch"
      },
      "decision": "hold"
    },
    "wrong_top_directory": {
      "missing_required": [
        "cmake/modules/target.cmake",
        "include/config.h",
        "locks/runtime.lock",
        "subproject/BUILD.manifest",
        "subproject/src/entry.c"
      ],
      "mismatched": [
        "BUILD.manifest",
        "src/entry.c"
      ],
      "unexpected": [],
      "displaced": [],
      "optional_status": {
        "extras/alt-profile.txt": "absent_optional"
      },
      "decision": "hold"
    },
    "over_stripped_components": {
      "missing_required": [
        "cmake/modules/target.cmake",
        "include/config.h",
        "locks/runtime.lock",
        "subproject/BUILD.manifest",
        "subproject/src/entry.c"
      ],
      "mismatched": [
        "BUILD.manifest",
        "src/entry.c"
      ],
      "unexpected": [
        "alt-profile.txt",
        "config.h",
        "entry.c",
        "modules/target.cmake",
        "runtime.lock"
      ],
      "displaced": [
        "config.h",
        "entry.c",
        "modules/target.cmake",
        "runtime.lock"
      ],
      "optional_status": {
        "extras/alt-profile.txt": "absent_optional"
      },
      "decision": "hold"
    },
    "missing_required_input": {
      "missing_required": [
        "locks/runtime.lock"
      ],
      "mismatched": [],
      "unexpected": [],
      "displaced": [],
      "optional_status": {
        "extras/alt-profile.txt": "match"
      },
      "decision": "hold"
    },
    "unexpected_extra_input": {
      "missing_required": [],
      "mismatched": [],
      "unexpected": [
        "locks/override.lock"
      ],
      "displaced": [],
      "optional_status": {
        "extras/alt-profile.txt": "match"
      },
      "decision": "hold"
    },
    "displaced_input": {
      "missing_required": [
        "locks/runtime.lock"
      ],
      "mismatched": [],
      "unexpected": [
        "runtime.lock"
      ],
      "displaced": [
        "runtime.lock"
      ],
      "optional_status": {
        "extras/alt-profile.txt": "match"
      },
      "decision": "hold"
    }
  }
}
```

## Clean reconstruction in fresh scratch space

When an unpacked directory fails verification, do not patch it in place or move stray files until they appear to match:

1. Keep the failed extraction directory intact as private evidence until an operator reconciles it.
2. Leave the source bundle unchanged.
3. Create a **fresh scratch** directory that is empty and separate from the broken extraction.
4. Re-plan the mapping from the unchanged bundle using the pinned root prefix (`placeholder-source-v1`) and component strip count (`1`).
5. Recompute every relative name and SHA-256 byte commitment against the independent pin table, including checking whether the optional second component is `match`, `absent_optional`, or `mismatch`.
6. Confirm zero missing required inputs, zero mismatched commitments, and zero unexpected or displaced paths before advancing to build-selection review.

## Relocation invariance

Absolute paths are local observations, not pins. Relocating the entire unpacked tree under a different parent directory preserves every relative name, byte commitment, finding, and decision (`proceed_to_build_selection_review` stays `proceed_to_build_selection_review`; `hold` stays `hold`). Moving to a different host still requires repeating the hardware inventory, capacity, and target checks recorded in the [Strata preparation worksheet](MODELS.md#strata-preparation-worksheet).

## Independent check

Run the companion verification tests from the repository root:

```sh
python3.13 -B -m unittest openclaw/skills/tests/test_strata_extraction.py -v
```
