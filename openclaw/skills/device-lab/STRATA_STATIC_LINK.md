# Strata Static Link Provenance Companion Worksheet

This is an offline companion to the
[Strata preparation worksheet](MODELS.md#strata-preparation-worksheet) in
`MODELS.md`. It examines a narrower question: **which static library members
actually entered a built output**.

A pinned archive file on disk and a list of runtime shared libraries cannot
settle that question. An archive file on disk may never be chosen if an
earlier library search directory supplies a same-named archive. A thin archive
can keep an unchanged index while its referenced external object file changes.
Runtime library lists only describe dynamic dependencies loaded at run time;
they say nothing about static archive members copied into the output at link
time.

> All names, paths, revisions, digests, search orders, and link maps in this
> document are invented synthetic placeholders. This worksheet invokes no
> compiler or linker, inspects no host, and makes no claim that upstream Strata
> supports any target, flag, archive layout, or build path shown here.

## Record template

Keep real paths, archive files, and link maps in the private operator build
record. Use logical placeholders in shared notes.

| Item | Placeholder value | Evidence required |
| --- | --- | --- |
| Build target | `<target-triple-from-inventory>` | Matches the provisional inventory and pinned build record |
| Archive logical name | `<archive-name>.a` | Declared static input name |
| Archive pin | `<archive-index-sha256>` | Independent digest of the archive file or thin index |
| Archive format | `<regular-or-thin>` | Whether members are embedded or referenced externally |
| Selected member pin | `<member-name>.o` / `<member-sha256>` | Independent digest of each member bytes entering output |
| Unused member record | `<member-name>.o` | Recorded as present in archive, not selected by link map |
| Library search order | `[<search-dir-1>, <search-dir-2>, ...]` | Ordered list of directories searched by the linker |
| Link map | `<link-map-record>` | Maps every selected input to archive path, member name, and bytes |
| Runtime library list | `[<shared-lib-1>, ...]` | Separate dynamic dependency record; does not prove static inputs |

## Selection rules

Evaluate each case against its declared inputs:

1. **Resolve the archive by ordered search location.** Pick the first
   directory in `search_order` that contains the requested `archive_name`.
   Do not assume the pinned directory was selected just because it exists
   later in `search_order`.
2. **Require link map provenance.** If `link_map` is missing (`null`), empty,
   or omits the resolved archive or selected member entries, **hold**. A
   pinned archive on disk and an unchanged runtime library list cannot replace
   a link map.
3. **Distinguish selected inputs from unused members.** For each archive
   member, classify it from the link map as `selected` (entered the output) or
   `unused` (present in the archive, did not enter the output). Only
   `selected` members enter the output; record `unused` members separately so
   they are not mistaken for linked inputs.
4. **Verify archive and member pins from declared bytes.** Recompute the
   SHA-256 digest of the archive index bytes and of each selected member's
   bytes (including the referenced external object for a thin archive). Compare
   each digest against the independently pinned value.
5. **Hold on any selection mismatch or missing evidence.** If an earlier
   directory shadows the pinned archive, a thin archive's referenced object
   differs from its pinned digest, an archive index mismatches, or link map
   provenance is missing, **hold** the static-link decision.
6. **Keep memory and capacity holds separate.** A matching static-link
   provenance check never clears an open memory or capacity hold from the
   [Strata preparation worksheet](MODELS.md#strata-preparation-worksheet).
   Likewise, having 8K budget arithmetic on paper does not establish that the
   linked binary used the intended static members.

## Worked walkthrough: `x86_64` synthetic inventory

This walkthrough reuses the first synthetic inventory from
[MODELS.md](MODELS.md#strata-preparation-worksheet): Linux `x86_64`, four
allowed CPUs with shared `sse4_2` and `avx2` flags, and
`effective_available_bytes: null`.

- **Static-link question:** Did the intended `libmath.a` member
  `kernel_avx2.o` enter the output, while `fallback_scalar.o` stayed unused?
- **Separate memory hold:** The synthetic inventory has
  `effective_available_bytes: null`. Even when static-link provenance matches,
  the hypothetical 6.0 GiB 8K budget (weights 3.0 + runtime 0.5 + context
  cache 1.0 + other allocations 0.5 + safety reserve 1.0 GiB) stays on hold
  until independent effective-memory evidence exists.

```json
{
  "inventory_ref": "x86_64-synthetic",
  "platform": {
    "os": "linux",
    "architecture": "x86_64",
    "cpu_features": ["avx2", "sse4_2"]
  },
  "memory_hold": {
    "effective_available_bytes": null,
    "status": "hold",
    "reason": "effective_available_bytes is null; hypothetical 6.0 GiB 8K budget is unverified"
  },
  "runtime_libraries": ["<synthetic-libc.so>", "<synthetic-libm.so>"],
  "intended": {
    "archive_name": "libmath.a",
    "archive_dir": "<pinned-dir-x86>",
    "archive_format": "regular",
    "archive_index_sha256": "5ba34e4d1e4f7c1aeaadd57600e434d7f78ae3158855fbb9a1eff4ff9f415730",
    "selected_members": {
      "kernel_avx2.o": "bfd5d2761cc10a25f24bad116f1176d8f474c5efce0c9ad13ee75ef4515befb4"
    },
    "unused_members": ["fallback_scalar.o"]
  },
  "cases": {
    "matching_native": {
      "search_order": ["<pinned-dir-x86>", "<fallback-dir-x86>"],
      "available_archives": {
        "<pinned-dir-x86>/libmath.a": {
          "archive_format": "regular",
          "index_bytes": "synthetic-x86-libmath-archive-index-v1",
          "members": {
            "kernel_avx2.o": {
              "storage": "embedded",
              "bytes": "synthetic-x86-kernel-avx2-v1"
            },
            "fallback_scalar.o": {
              "storage": "embedded",
              "bytes": "synthetic-x86-fallback-scalar-v1"
            }
          }
        }
      },
      "link_map": {
        "selected": [
          {
            "archive_path": "<pinned-dir-x86>/libmath.a",
            "member": "kernel_avx2.o"
          }
        ],
        "unused": [
          {
            "archive_path": "<pinned-dir-x86>/libmath.a",
            "member": "fallback_scalar.o"
          }
        ]
      },
      "expected_link_decision": "match",
      "expected_selected_archive": "<pinned-dir-x86>/libmath.a",
      "expected_selected_members": ["kernel_avx2.o"],
      "expected_unused_members": ["fallback_scalar.o"],
      "expected_memory_hold": "hold"
    },
    "shadowed_earlier_dir": {
      "search_order": ["<override-dir-x86>", "<pinned-dir-x86>"],
      "available_archives": {
        "<override-dir-x86>/libmath.a": {
          "archive_format": "regular",
          "index_bytes": "synthetic-x86-shadow-libmath-index-v1",
          "members": {
            "kernel_avx2.o": {
              "storage": "embedded",
              "bytes": "synthetic-x86-shadow-kernel-v1"
            },
            "fallback_scalar.o": {
              "storage": "embedded",
              "bytes": "synthetic-x86-fallback-scalar-v1"
            }
          }
        },
        "<pinned-dir-x86>/libmath.a": {
          "archive_format": "regular",
          "index_bytes": "synthetic-x86-libmath-archive-index-v1",
          "members": {
            "kernel_avx2.o": {
              "storage": "embedded",
              "bytes": "synthetic-x86-kernel-avx2-v1"
            },
            "fallback_scalar.o": {
              "storage": "embedded",
              "bytes": "synthetic-x86-fallback-scalar-v1"
            }
          }
        }
      },
      "link_map": {
        "selected": [
          {
            "archive_path": "<override-dir-x86>/libmath.a",
            "member": "kernel_avx2.o"
          }
        ],
        "unused": [
          {
            "archive_path": "<override-dir-x86>/libmath.a",
            "member": "fallback_scalar.o"
          }
        ]
      },
      "expected_link_decision": "hold",
      "expected_reason": "archive_shadowed",
      "expected_selected_archive": "<override-dir-x86>/libmath.a",
      "expected_selected_members": ["kernel_avx2.o"],
      "expected_unused_members": ["fallback_scalar.o"],
      "expected_memory_hold": "hold"
    },
    "thin_archive_changed_object": {
      "search_order": ["<thin-pinned-dir-x86>"],
      "thin_intended": {
        "archive_dir": "<thin-pinned-dir-x86>",
        "archive_format": "thin",
        "archive_index_sha256": "e71ab47eb69089422444cf2716f388a7859e6e7a999c48272af996f98a2a09e9",
        "selected_members": {
          "kernel_avx2.o": "2c28826ab0baa9c6c83aab85342f68c2890de17832f661d237c88cb52e81138f"
        },
        "unused_members": ["fallback_scalar.o"]
      },
      "available_archives": {
        "<thin-pinned-dir-x86>/libmath.a": {
          "archive_format": "thin",
          "index_bytes": "synthetic-x86-thin-libmath-index-v1",
          "members": {
            "kernel_avx2.o": {
              "storage": "external_object",
              "object_ref": "<obj-dir-x86>/kernel_avx2.o",
              "bytes": "synthetic-x86-thin-kernel-obj-v2-changed"
            },
            "fallback_scalar.o": {
              "storage": "external_object",
              "object_ref": "<obj-dir-x86>/fallback_scalar.o",
              "bytes": "synthetic-x86-fallback-scalar-v1"
            }
          }
        }
      },
      "link_map": {
        "selected": [
          {
            "archive_path": "<thin-pinned-dir-x86>/libmath.a",
            "member": "kernel_avx2.o"
          }
        ],
        "unused": [
          {
            "archive_path": "<thin-pinned-dir-x86>/libmath.a",
            "member": "fallback_scalar.o"
          }
        ]
      },
      "expected_link_decision": "hold",
      "expected_reason": "member_digest_mismatch",
      "expected_index_matches": true,
      "expected_selected_archive": "<thin-pinned-dir-x86>/libmath.a",
      "expected_selected_members": ["kernel_avx2.o"],
      "expected_unused_members": ["fallback_scalar.o"],
      "expected_memory_hold": "hold"
    },
    "missing_provenance": {
      "search_order": ["<pinned-dir-x86>"],
      "available_archives": {
        "<pinned-dir-x86>/libmath.a": {
          "archive_format": "regular",
          "index_bytes": "synthetic-x86-libmath-archive-index-v1",
          "members": {
            "kernel_avx2.o": {
              "storage": "embedded",
              "bytes": "synthetic-x86-kernel-avx2-v1"
            },
            "fallback_scalar.o": {
              "storage": "embedded",
              "bytes": "synthetic-x86-fallback-scalar-v1"
            }
          }
        }
      },
      "link_map": null,
      "expected_link_decision": "hold",
      "expected_reason": "missing_link_map",
      "expected_selected_archive": "<pinned-dir-x86>/libmath.a",
      "expected_memory_hold": "hold"
    }
  }
}
```

## Worked walkthrough: `aarch64` synthetic inventory

This walkthrough reuses the second synthetic inventory from
[MODELS.md](MODELS.md#strata-preparation-worksheet): Linux `aarch64`, four
allowed CPUs with shared `asimd` and `neon` flags, overlapping Intel PCI and
DRM views, and unknown memory and effective limits.

- **Static-link question:** Did the intended `libmath.a` member
  `kernel_neon.o` enter the output, while `fallback_scalar.o` stayed unused?
- **Separate memory hold:** Memory and effective limits are missing
  (`total_bytes: null`, `effective_available_bytes: null`,
  `cgroup_status: "unknown"`), and the overlapping Intel counts do not
  establish accelerator placement. Static-link provenance matching never lifts
  that hold.

```json
{
  "inventory_ref": "aarch64-synthetic",
  "platform": {
    "os": "linux",
    "architecture": "aarch64",
    "cpu_features": ["asimd", "neon"]
  },
  "memory_hold": {
    "effective_available_bytes": null,
    "cgroup_status": "unknown",
    "status": "hold",
    "reason": "memory and effective limits are unknown; no accelerator placement evidence"
  },
  "runtime_libraries": ["<synthetic-libc.so>", "<synthetic-libm.so>"],
  "intended": {
    "archive_name": "libmath.a",
    "archive_dir": "<pinned-dir-arm>",
    "archive_format": "regular",
    "archive_index_sha256": "ec5e5a8d8c3798a2bb60950fa9f97ce664bd5f4c76939298f46386e967ab8250",
    "selected_members": {
      "kernel_neon.o": "79e2201f9ac07bf5bc29623f58600a866d821387049e1f89aab4fb444694873a"
    },
    "unused_members": ["fallback_scalar.o"]
  },
  "cases": {
    "matching_native": {
      "search_order": ["<pinned-dir-arm>", "<fallback-dir-arm>"],
      "available_archives": {
        "<pinned-dir-arm>/libmath.a": {
          "archive_format": "regular",
          "index_bytes": "synthetic-arm-libmath-archive-index-v1",
          "members": {
            "kernel_neon.o": {
              "storage": "embedded",
              "bytes": "synthetic-arm-kernel-neon-v1"
            },
            "fallback_scalar.o": {
              "storage": "embedded",
              "bytes": "synthetic-arm-fallback-scalar-v1"
            }
          }
        }
      },
      "link_map": {
        "selected": [
          {
            "archive_path": "<pinned-dir-arm>/libmath.a",
            "member": "kernel_neon.o"
          }
        ],
        "unused": [
          {
            "archive_path": "<pinned-dir-arm>/libmath.a",
            "member": "fallback_scalar.o"
          }
        ]
      },
      "expected_link_decision": "match",
      "expected_selected_archive": "<pinned-dir-arm>/libmath.a",
      "expected_selected_members": ["kernel_neon.o"],
      "expected_unused_members": ["fallback_scalar.o"],
      "expected_memory_hold": "hold"
    },
    "shadowed_earlier_dir": {
      "search_order": ["<override-dir-arm>", "<pinned-dir-arm>"],
      "available_archives": {
        "<override-dir-arm>/libmath.a": {
          "archive_format": "regular",
          "index_bytes": "synthetic-arm-shadow-libmath-index-v1",
          "members": {
            "kernel_neon.o": {
              "storage": "embedded",
              "bytes": "synthetic-arm-shadow-kernel-v1"
            },
            "fallback_scalar.o": {
              "storage": "embedded",
              "bytes": "synthetic-arm-fallback-scalar-v1"
            }
          }
        },
        "<pinned-dir-arm>/libmath.a": {
          "archive_format": "regular",
          "index_bytes": "synthetic-arm-libmath-archive-index-v1",
          "members": {
            "kernel_neon.o": {
              "storage": "embedded",
              "bytes": "synthetic-arm-kernel-neon-v1"
            },
            "fallback_scalar.o": {
              "storage": "embedded",
              "bytes": "synthetic-arm-fallback-scalar-v1"
            }
          }
        }
      },
      "link_map": {
        "selected": [
          {
            "archive_path": "<override-dir-arm>/libmath.a",
            "member": "kernel_neon.o"
          }
        ],
        "unused": [
          {
            "archive_path": "<override-dir-arm>/libmath.a",
            "member": "fallback_scalar.o"
          }
        ]
      },
      "expected_link_decision": "hold",
      "expected_reason": "archive_shadowed",
      "expected_selected_archive": "<override-dir-arm>/libmath.a",
      "expected_selected_members": ["kernel_neon.o"],
      "expected_unused_members": ["fallback_scalar.o"],
      "expected_memory_hold": "hold"
    },
    "thin_archive_changed_object": {
      "search_order": ["<thin-pinned-dir-arm>"],
      "thin_intended": {
        "archive_dir": "<thin-pinned-dir-arm>",
        "archive_format": "thin",
        "archive_index_sha256": "f33f9643af48582d3ce052b0963926d30738083eac31ccce3a5a5d712393cf1f",
        "selected_members": {
          "kernel_neon.o": "82c66b56c8a65c4ae79930075c82e223737868f5501cacbc7900037869b5d27f"
        },
        "unused_members": ["fallback_scalar.o"]
      },
      "available_archives": {
        "<thin-pinned-dir-arm>/libmath.a": {
          "archive_format": "thin",
          "index_bytes": "synthetic-arm-thin-libmath-index-v1",
          "members": {
            "kernel_neon.o": {
              "storage": "external_object",
              "object_ref": "<obj-dir-arm>/kernel_neon.o",
              "bytes": "synthetic-arm-thin-kernel-obj-v2-changed"
            },
            "fallback_scalar.o": {
              "storage": "external_object",
              "object_ref": "<obj-dir-arm>/fallback_scalar.o",
              "bytes": "synthetic-arm-fallback-scalar-v1"
            }
          }
        }
      },
      "link_map": {
        "selected": [
          {
            "archive_path": "<thin-pinned-dir-arm>/libmath.a",
            "member": "kernel_neon.o"
          }
        ],
        "unused": [
          {
            "archive_path": "<thin-pinned-dir-arm>/libmath.a",
            "member": "fallback_scalar.o"
          }
        ]
      },
      "expected_link_decision": "hold",
      "expected_reason": "member_digest_mismatch",
      "expected_index_matches": true,
      "expected_selected_archive": "<thin-pinned-dir-arm>/libmath.a",
      "expected_selected_members": ["kernel_neon.o"],
      "expected_unused_members": ["fallback_scalar.o"],
      "expected_memory_hold": "hold"
    },
    "missing_provenance": {
      "search_order": ["<pinned-dir-arm>"],
      "available_archives": {
        "<pinned-dir-arm>/libmath.a": {
          "archive_format": "regular",
          "index_bytes": "synthetic-arm-libmath-archive-index-v1",
          "members": {
            "kernel_neon.o": {
              "storage": "embedded",
              "bytes": "synthetic-arm-kernel-neon-v1"
            },
            "fallback_scalar.o": {
              "storage": "embedded",
              "bytes": "synthetic-arm-fallback-scalar-v1"
            }
          }
        }
      },
      "link_map": null,
      "expected_link_decision": "hold",
      "expected_reason": "missing_link_map",
      "expected_selected_archive": "<pinned-dir-arm>/libmath.a",
      "expected_memory_hold": "hold"
    }
  }
}
```

## Interpreting the outcomes

- **`matching_native`**: The first search directory matches the pinned
  directory, the link map records only the intended kernel member as
  `selected` and the scalar fallback as `unused`, and both index and selected
  member digests match. Static-link provenance is `match`. The separate memory
  hold remains `hold` for both inventories.
- **`shadowed_earlier_dir`**: The pinned archive still sits on disk in the
  second search directory, and the runtime library list is unchanged, but the
  linker picked the same-named archive from the earlier override directory.
  Hold because selection diverged from the pinned archive.
- **`thin_archive_changed_object`**: The thin archive index digest still
  matches its pin, which would fool an archive-index-only check. The
  referenced external object bytes differ from the pinned member digest, so
  hold.
- **`missing_provenance`**: No link map is recorded. Even though the pinned
  archive is present and the runtime libraries are listed, member selection
  cannot be established, so hold.
