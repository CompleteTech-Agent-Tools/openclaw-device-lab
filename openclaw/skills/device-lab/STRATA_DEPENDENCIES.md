# CompleteTech LLC · Illustrative offline dependency closure guide

**Innovation at Every Integration**

This standalone companion guide extends the offline build exercise in
[`MODELS.md`](MODELS.md#strata-preparation-worksheet). It shows why the same
lockfile and a populated local store can still leave a selected target without
a required build input.

> All names, versions, targets, byte strings, and SHA-256 digests in this
> document are invented placeholders. They make no claim about upstream
> Strata dependencies, supported targets, or required toolchains. Do not run
> package managers, compilers, downloads, or services from this guide.

## Why a shared lockfile and populated store are not enough

A lockfile typically records the union of build inputs across every supported
target and optional variant. A local store can therefore appear populated
because it holds inputs fetched for another target, while still missing what
the selected root actually needs:

1. **Selected root determines the required set.** Only nodes reachable from
   the chosen target root belong to that build's required closure. An unused
   variant for another target is outside the closure and must not block the
   selected target.
2. **Indirect dependencies matter.** Having every direct input present does
   not satisfy the build if a shared indirect dependency is missing from the
   local store.
3. **Exact variant matching.** An artifact with the right `name` and `version`
   for a different `target` does not satisfy the selected target's edge.
4. **Byte identity against independent pins.** A matching `(name, version,
   target)` label does not prove integrity. Each resolved local artifact must
   match its independently recorded SHA-256 digest. A digest comparison checks
   byte consistency only; it does not establish authorship.
5. **Target information must be known.** If target metadata is missing or
   unknown, the operator cannot choose which root or alternative target library
   to walk, so the build must hold even when the local store is full.

A dependency-closure `allow` decision below means only that the selected
root's placeholder graph resolved cleanly against the independent pins. It
does **not** clear any hardware, effective-memory, accelerator-placement,
service-identity, or closeout holds from `MODELS.md`.

## Two synthetic hardware inventories

The two inventories below reuse the synthetic `x86_64` and `aarch64` dry-run
cases from `MODELS.md` (`### Offline synthetic hardware dry run`). They select
the provisional target root to inspect while retaining their separate hardware
and memory holds.

```json
{
  "inventories": {
    "x86_64": {
      "platform": {"os": "linux", "architecture": "x86_64", "supported": true},
      "cpu": {
        "logical_count": 8,
        "affinity_count": 4,
        "features": ["avx2", "sse4_2"],
        "visible_quota_cores": [3, 2],
        "quota_cores": null,
        "cgroup_status": "visible_only"
      },
      "memory": {
        "total_bytes": 8388608,
        "available_bytes": 4194304,
        "visible_cgroup_limit_bytes": 2500000,
        "visible_cgroup_headroom_bytes": 1000000,
        "effective_available_bytes": null,
        "address_limit_bytes": 6000000,
        "cgroup_status": "visible_only"
      },
      "gpu": {
        "pci": {"status": "unknown", "counts": null},
        "drm": {"status": "unknown", "counts": null},
        "backend_status": "not_checked"
      },
      "separate_holds": ["effective_available_memory_unknown", "target_support_unverified"]
    },
    "aarch64": {
      "platform": {"os": "linux", "architecture": "aarch64", "supported": true},
      "cpu": {"affinity_count": 4, "features": ["asimd", "neon"]},
      "memory": {
        "total_bytes": null,
        "available_bytes": null,
        "visible_cgroup_limit_bytes": null,
        "visible_cgroup_headroom_bytes": null,
        "effective_available_bytes": null,
        "cgroup_status": "unknown"
      },
      "gpu": {
        "pci": {"status": "observed", "counts": {"nvidia": 0, "amd": 0, "intel": 1, "other": 0}},
        "drm": {"status": "observed", "counts": {"nvidia": 0, "amd": 0, "intel": 1, "other": 0}},
        "backend_status": "not_checked"
      },
      "separate_holds": ["memory_and_limits_unknown", "accelerator_placement_unknown", "target_support_unverified"]
    }
  }
}
```

## Placeholder dependency graph and independent pins

The illustrative graph has:

- two target roots (`root-x86_64` and `root-aarch64`),
- one shared build tool (`build-tool`),
- two alternative target libraries that share the same `name` and `version`
  but differ in `target` (`lib-x86_64` and `lib-aarch64`), and
- one shared indirect dependency (`shared-indirect`) required by both the
  build tool and each target library.

Every worked case references the exact same `lockfile` identifier and digest.
`independent_pin` values are fixed SHA-256 digests computed from the UTF-8
fixture bytes in this synthetic graph.

```json
{
  "lockfile": {
    "id": "synthetic-lockfile-r1",
    "bytes": "synthetic-strata-lockfile-r1",
    "sha256": "b30a52d0a038650b12891df4c1996dea4be15883451c07dcd53ff1bca734787d"
  },
  "targets": {
    "x86_64": "root-x86_64",
    "aarch64": "root-aarch64"
  },
  "nodes": {
    "root-x86_64": {
      "name": "synthetic-app",
      "version": "1.0.0",
      "target": "x86_64",
      "role": "root",
      "depends_on": ["build-tool", "lib-x86_64"],
      "independent_pin": "4a4abdc065d54092616881c9527af4b35a688745f81bc8d26bf79c90e976072e"
    },
    "root-aarch64": {
      "name": "synthetic-app",
      "version": "1.0.0",
      "target": "aarch64",
      "role": "root",
      "depends_on": ["build-tool", "lib-aarch64"],
      "independent_pin": "94efa542a347b95cf8c04ebe9865d6a0524aa3d37f59c2e2c95a678cf7124155"
    },
    "build-tool": {
      "name": "synthetic-build-tool",
      "version": "2.1.0",
      "target": "synthetic-host",
      "role": "build_tool",
      "depends_on": ["shared-indirect"],
      "independent_pin": "327ca8177041f713adee3d4852c7a8b1744009d0f8052e02210faa5e1e563e9e"
    },
    "lib-x86_64": {
      "name": "synthetic-target-lib",
      "version": "3.4.0",
      "target": "x86_64",
      "role": "target_library",
      "depends_on": ["shared-indirect"],
      "independent_pin": "5b53dc67c5d7f8967a18a411d6ba656faf46a5548265af671981a74299ebecb8"
    },
    "lib-aarch64": {
      "name": "synthetic-target-lib",
      "version": "3.4.0",
      "target": "aarch64",
      "role": "target_library",
      "depends_on": ["shared-indirect"],
      "independent_pin": "24499017661d25a8c397336129c62c5b60aea62a4933cb4972594c722a5565ed"
    },
    "shared-indirect": {
      "name": "synthetic-shared-core",
      "version": "1.2.0",
      "target": "synthetic-portable",
      "role": "shared_indirect",
      "depends_on": [],
      "independent_pin": "fe2d5aa4ac77c5b2f13804b311076f654cc1d1cc65b494e92c93986acdd3089f"
    }
  }
}
```

### Walk rule

Given a selected target:

1. If the target is `null` or not present in `targets`, stop and report
   `unknown_target` with decision `hold`.
2. Start from `root = targets[selected_target]` and traverse `depends_on`
   recursively to form `required_artifacts`. Every other node in `nodes` is in
   `unused_artifacts`.
3. For each artifact ID in `required_artifacts`, inspect the `local_store` for
   an entry matching the node's exact `(name, version, target)`:
   - If an exact `(name, version, target)` entry is present:
     - Recompute SHA-256 of its UTF-8 `bytes` and compare to `record_sha256`
       and `independent_pin`.
     - If they agree, status is `match`.
     - If the digest differs from `independent_pin`, status is
       `digest_mismatch`.
   - If no exact `(name, version, target)` entry is present:
     - If another entry in `local_store` has the same `name` and `version` but
       a different `target`, status is `wrong_target`.
     - Otherwise, status is `missing`.
4. Ignore any entry in `unused_artifacts` when deciding whether the selected
   target can proceed.
5. Decision is `allow` only if every required artifact has status `match`;
   otherwise decision is `hold`.

## Worked offline dependency cases

All seven cases share `synthetic-lockfile-r1`. Each `local_store` entry
represents a synthetic local artifact record with its `name`, `version`,
`target`, UTF-8 `bytes`, and observed `record_sha256`.

```json
{
  "lockfile_id": "synthetic-lockfile-r1",
  "lockfile_sha256": "b30a52d0a038650b12891df4c1996dea4be15883451c07dcd53ff1bca734787d",
  "cases": {
    "complete_x86_64": {
      "inventory_case": "x86_64",
      "selected_target": "x86_64",
      "local_store": {
        "root-x86_64": {
          "name": "synthetic-app",
          "version": "1.0.0",
          "target": "x86_64",
          "bytes": "synthetic-root-x86_64-v1.0.0",
          "record_sha256": "4a4abdc065d54092616881c9527af4b35a688745f81bc8d26bf79c90e976072e"
        },
        "build-tool": {
          "name": "synthetic-build-tool",
          "version": "2.1.0",
          "target": "synthetic-host",
          "bytes": "synthetic-build-tool-v2.1.0-host",
          "record_sha256": "327ca8177041f713adee3d4852c7a8b1744009d0f8052e02210faa5e1e563e9e"
        },
        "lib-x86_64": {
          "name": "synthetic-target-lib",
          "version": "3.4.0",
          "target": "x86_64",
          "bytes": "synthetic-target-lib-v3.4.0-x86_64",
          "record_sha256": "5b53dc67c5d7f8967a18a411d6ba656faf46a5548265af671981a74299ebecb8"
        },
        "shared-indirect": {
          "name": "synthetic-shared-core",
          "version": "1.2.0",
          "target": "synthetic-portable",
          "bytes": "synthetic-shared-core-v1.2.0-portable",
          "record_sha256": "fe2d5aa4ac77c5b2f13804b311076f654cc1d1cc65b494e92c93986acdd3089f"
        }
      },
      "required_artifacts": ["build-tool", "lib-x86_64", "root-x86_64", "shared-indirect"],
      "unused_artifacts": ["lib-aarch64", "root-aarch64"],
      "blocking_reasons": [],
      "decision": "allow",
      "note": "x86_64 closure is complete even though lib-aarch64 is absent; MODELS.md hardware and memory holds remain separate."
    },
    "complete_aarch64": {
      "inventory_case": "aarch64",
      "selected_target": "aarch64",
      "local_store": {
        "root-aarch64": {
          "name": "synthetic-app",
          "version": "1.0.0",
          "target": "aarch64",
          "bytes": "synthetic-root-aarch64-v1.0.0",
          "record_sha256": "94efa542a347b95cf8c04ebe9865d6a0524aa3d37f59c2e2c95a678cf7124155"
        },
        "build-tool": {
          "name": "synthetic-build-tool",
          "version": "2.1.0",
          "target": "synthetic-host",
          "bytes": "synthetic-build-tool-v2.1.0-host",
          "record_sha256": "327ca8177041f713adee3d4852c7a8b1744009d0f8052e02210faa5e1e563e9e"
        },
        "lib-aarch64": {
          "name": "synthetic-target-lib",
          "version": "3.4.0",
          "target": "aarch64",
          "bytes": "synthetic-target-lib-v3.4.0-aarch64",
          "record_sha256": "24499017661d25a8c397336129c62c5b60aea62a4933cb4972594c722a5565ed"
        },
        "shared-indirect": {
          "name": "synthetic-shared-core",
          "version": "1.2.0",
          "target": "synthetic-portable",
          "bytes": "synthetic-shared-core-v1.2.0-portable",
          "record_sha256": "fe2d5aa4ac77c5b2f13804b311076f654cc1d1cc65b494e92c93986acdd3089f"
        }
      },
      "required_artifacts": ["build-tool", "lib-aarch64", "root-aarch64", "shared-indirect"],
      "unused_artifacts": ["lib-x86_64", "root-x86_64"],
      "blocking_reasons": [],
      "decision": "allow",
      "note": "aarch64 closure is complete even though lib-x86_64 is absent; MODELS.md memory and accelerator holds remain separate."
    },
    "unused_variant_does_not_block": {
      "inventory_case": "x86_64",
      "selected_target": "x86_64",
      "local_store": {
        "root-x86_64": {
          "name": "synthetic-app",
          "version": "1.0.0",
          "target": "x86_64",
          "bytes": "synthetic-root-x86_64-v1.0.0",
          "record_sha256": "4a4abdc065d54092616881c9527af4b35a688745f81bc8d26bf79c90e976072e"
        },
        "build-tool": {
          "name": "synthetic-build-tool",
          "version": "2.1.0",
          "target": "synthetic-host",
          "bytes": "synthetic-build-tool-v2.1.0-host",
          "record_sha256": "327ca8177041f713adee3d4852c7a8b1744009d0f8052e02210faa5e1e563e9e"
        },
        "lib-x86_64": {
          "name": "synthetic-target-lib",
          "version": "3.4.0",
          "target": "x86_64",
          "bytes": "synthetic-target-lib-v3.4.0-x86_64",
          "record_sha256": "5b53dc67c5d7f8967a18a411d6ba656faf46a5548265af671981a74299ebecb8"
        },
        "shared-indirect": {
          "name": "synthetic-shared-core",
          "version": "1.2.0",
          "target": "synthetic-portable",
          "bytes": "synthetic-shared-core-v1.2.0-portable",
          "record_sha256": "fe2d5aa4ac77c5b2f13804b311076f654cc1d1cc65b494e92c93986acdd3089f"
        },
        "lib-aarch64": {
          "name": "synthetic-target-lib",
          "version": "3.4.0",
          "target": "aarch64",
          "bytes": "synthetic-target-lib-v3.4.0-aarch64-corrupt",
          "record_sha256": "544e5c652f010299580da44672c40da06f8fde08ad6c1bbcad6c15829fcb330c"
        }
      },
      "required_artifacts": ["build-tool", "lib-x86_64", "root-x86_64", "shared-indirect"],
      "unused_artifacts": ["lib-aarch64", "root-aarch64"],
      "blocking_reasons": [],
      "decision": "allow",
      "note": "lib-aarch64 has altered bytes in the local store, but it is unused for x86_64 and does not block x86_64."
    },
    "missing_indirect_input": {
      "inventory_case": "x86_64",
      "selected_target": "x86_64",
      "local_store": {
        "root-x86_64": {
          "name": "synthetic-app",
          "version": "1.0.0",
          "target": "x86_64",
          "bytes": "synthetic-root-x86_64-v1.0.0",
          "record_sha256": "4a4abdc065d54092616881c9527af4b35a688745f81bc8d26bf79c90e976072e"
        },
        "build-tool": {
          "name": "synthetic-build-tool",
          "version": "2.1.0",
          "target": "synthetic-host",
          "bytes": "synthetic-build-tool-v2.1.0-host",
          "record_sha256": "327ca8177041f713adee3d4852c7a8b1744009d0f8052e02210faa5e1e563e9e"
        },
        "lib-x86_64": {
          "name": "synthetic-target-lib",
          "version": "3.4.0",
          "target": "x86_64",
          "bytes": "synthetic-target-lib-v3.4.0-x86_64",
          "record_sha256": "5b53dc67c5d7f8967a18a411d6ba656faf46a5548265af671981a74299ebecb8"
        }
      },
      "required_artifacts": ["build-tool", "lib-x86_64", "root-x86_64", "shared-indirect"],
      "unused_artifacts": ["lib-aarch64", "root-aarch64"],
      "blocking_reasons": [
        {"artifact": "shared-indirect", "status": "missing"}
      ],
      "decision": "hold",
      "note": "Every direct dependency is present, yet the shared indirect dependency is missing from the local store."
    },
    "wrong_target_variant": {
      "inventory_case": "aarch64",
      "selected_target": "aarch64",
      "local_store": {
        "root-aarch64": {
          "name": "synthetic-app",
          "version": "1.0.0",
          "target": "aarch64",
          "bytes": "synthetic-root-aarch64-v1.0.0",
          "record_sha256": "94efa542a347b95cf8c04ebe9865d6a0524aa3d37f59c2e2c95a678cf7124155"
        },
        "build-tool": {
          "name": "synthetic-build-tool",
          "version": "2.1.0",
          "target": "synthetic-host",
          "bytes": "synthetic-build-tool-v2.1.0-host",
          "record_sha256": "327ca8177041f713adee3d4852c7a8b1744009d0f8052e02210faa5e1e563e9e"
        },
        "lib-x86_64": {
          "name": "synthetic-target-lib",
          "version": "3.4.0",
          "target": "x86_64",
          "bytes": "synthetic-target-lib-v3.4.0-x86_64",
          "record_sha256": "5b53dc67c5d7f8967a18a411d6ba656faf46a5548265af671981a74299ebecb8"
        },
        "shared-indirect": {
          "name": "synthetic-shared-core",
          "version": "1.2.0",
          "target": "synthetic-portable",
          "bytes": "synthetic-shared-core-v1.2.0-portable",
          "record_sha256": "fe2d5aa4ac77c5b2f13804b311076f654cc1d1cc65b494e92c93986acdd3089f"
        }
      },
      "required_artifacts": ["build-tool", "lib-aarch64", "root-aarch64", "shared-indirect"],
      "unused_artifacts": ["lib-x86_64", "root-x86_64"],
      "blocking_reasons": [
        {"artifact": "lib-aarch64", "status": "wrong_target"}
      ],
      "decision": "hold",
      "note": "The store has synthetic-target-lib version 3.4.0 for x86_64, which matches name and version but not the selected aarch64 target."
    },
    "changed_digest": {
      "inventory_case": "x86_64",
      "selected_target": "x86_64",
      "local_store": {
        "root-x86_64": {
          "name": "synthetic-app",
          "version": "1.0.0",
          "target": "x86_64",
          "bytes": "synthetic-root-x86_64-v1.0.0",
          "record_sha256": "4a4abdc065d54092616881c9527af4b35a688745f81bc8d26bf79c90e976072e"
        },
        "build-tool": {
          "name": "synthetic-build-tool",
          "version": "2.1.0",
          "target": "synthetic-host",
          "bytes": "synthetic-build-tool-v2.1.0-host-changed",
          "record_sha256": "096ca9597656f2581b81dbf2b1f87281bee931c828bd508bd57ebe096fffd6e6"
        },
        "lib-x86_64": {
          "name": "synthetic-target-lib",
          "version": "3.4.0",
          "target": "x86_64",
          "bytes": "synthetic-target-lib-v3.4.0-x86_64",
          "record_sha256": "5b53dc67c5d7f8967a18a411d6ba656faf46a5548265af671981a74299ebecb8"
        },
        "shared-indirect": {
          "name": "synthetic-shared-core",
          "version": "1.2.0",
          "target": "synthetic-portable",
          "bytes": "synthetic-shared-core-v1.2.0-portable",
          "record_sha256": "fe2d5aa4ac77c5b2f13804b311076f654cc1d1cc65b494e92c93986acdd3089f"
        }
      },
      "required_artifacts": ["build-tool", "lib-x86_64", "root-x86_64", "shared-indirect"],
      "unused_artifacts": ["lib-aarch64", "root-aarch64"],
      "blocking_reasons": [
        {"artifact": "build-tool", "status": "digest_mismatch"}
      ],
      "decision": "hold",
      "note": "build-tool matches name, version, target, and its own record_sha256, but differs from the independent pin."
    },
    "unknown_target_info": {
      "inventory_case": "unknown",
      "selected_target": null,
      "local_store": {
        "root-x86_64": {
          "name": "synthetic-app",
          "version": "1.0.0",
          "target": "x86_64",
          "bytes": "synthetic-root-x86_64-v1.0.0",
          "record_sha256": "4a4abdc065d54092616881c9527af4b35a688745f81bc8d26bf79c90e976072e"
        },
        "root-aarch64": {
          "name": "synthetic-app",
          "version": "1.0.0",
          "target": "aarch64",
          "bytes": "synthetic-root-aarch64-v1.0.0",
          "record_sha256": "94efa542a347b95cf8c04ebe9865d6a0524aa3d37f59c2e2c95a678cf7124155"
        },
        "build-tool": {
          "name": "synthetic-build-tool",
          "version": "2.1.0",
          "target": "synthetic-host",
          "bytes": "synthetic-build-tool-v2.1.0-host",
          "record_sha256": "327ca8177041f713adee3d4852c7a8b1744009d0f8052e02210faa5e1e563e9e"
        },
        "lib-x86_64": {
          "name": "synthetic-target-lib",
          "version": "3.4.0",
          "target": "x86_64",
          "bytes": "synthetic-target-lib-v3.4.0-x86_64",
          "record_sha256": "5b53dc67c5d7f8967a18a411d6ba656faf46a5548265af671981a74299ebecb8"
        },
        "lib-aarch64": {
          "name": "synthetic-target-lib",
          "version": "3.4.0",
          "target": "aarch64",
          "bytes": "synthetic-target-lib-v3.4.0-aarch64",
          "record_sha256": "24499017661d25a8c397336129c62c5b60aea62a4933cb4972594c722a5565ed"
        },
        "shared-indirect": {
          "name": "synthetic-shared-core",
          "version": "1.2.0",
          "target": "synthetic-portable",
          "bytes": "synthetic-shared-core-v1.2.0-portable",
          "record_sha256": "fe2d5aa4ac77c5b2f13804b311076f654cc1d1cc65b494e92c93986acdd3089f"
        }
      },
      "required_artifacts": [],
      "unused_artifacts": ["build-tool", "lib-aarch64", "lib-x86_64", "root-aarch64", "root-x86_64", "shared-indirect"],
      "blocking_reasons": [
        {"artifact": null, "status": "unknown_target"}
      ],
      "decision": "hold",
      "note": "Even with every placeholder artifact present and matching its pin, unknown target information prevents selecting a root and forces a hold."
    }
  }
}
```

## Summary of outcomes

| Case | Selected target | Decision | Reason |
| --- | --- | --- | --- |
| `complete_x86_64` | `x86_64` | `allow` | All four `x86_64` required artifacts match independent pins; `lib-aarch64` is unused. |
| `complete_aarch64` | `aarch64` | `allow` | All four `aarch64` required artifacts match independent pins; `lib-x86_64` is unused. |
| `unused_variant_does_not_block` | `x86_64` | `allow` | Corrupted `lib-aarch64` is outside the `x86_64` required set and does not block. |
| `missing_indirect_input` | `x86_64` | `hold` | `shared-indirect` is missing even though direct dependencies are present. |
| `wrong_target_variant` | `aarch64` | `hold` | `synthetic-target-lib` `3.4.0` is present for `x86_64`, not `aarch64`. |
| `changed_digest` | `x86_64` | `hold` | `build-tool` bytes differ from the independent pin. |
| `unknown_target_info` | `null` | `hold` | Target metadata is unknown, so no root can be selected. |

## Verification

Run only the companion documentation test from the repository root:

```sh
python3.13 -B -m unittest discover -s openclaw/skills/tests -p 'test_strata_dependencies.py' -v
```
