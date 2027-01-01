import copy
import json
import pathlib
import re
import subprocess
import unittest


SKILL_DIR = pathlib.Path(__file__).resolve().parents[1] / "device-lab"
REPO_ROOT = SKILL_DIR.parents[2]
DOC_PATH = SKILL_DIR / "STRATA_WRITES.md"
MODELS_PATH = SKILL_DIR / "MODELS.md"
ROLES = ("build_outputs", "temporary_files", "caches", "logs")


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON member: {key}")
        result[key] = value
    return result


def _json_blocks(markdown, heading):
    if heading not in markdown:
        raise AssertionError(f"missing heading: {heading}")
    section = markdown.split(heading, 1)[1].split("\n## ", 1)[0]
    blocks = re.findall(r"```json\s*([\s\S]*?)\s*```", section)
    return section, [json.loads(block, object_pairs_hook=_unique_object) for block in blocks]


def _normalize_components(components):
    if not isinstance(components, list) or not components:
        raise ValueError("path components must be a non-empty list")
    parts = []
    for part in components:
        if not isinstance(part, str) or not part:
            raise ValueError(f"invalid path component: {part!r}")
        if "/" in part or "\\" in part:
            raise ValueError(f"component must not contain separators: {part!r}")
        if part == ".":
            continue
        if part == "..":
            if len(parts) <= 1:
                raise ValueError(f"path traversal above synthetic root: {components!r}")
            parts.pop()
        else:
            parts.append(part)
    if not parts:
        raise ValueError(f"normalized path is empty: {components!r}")
    return tuple(parts)


def _is_prefix(prefix, path):
    return len(prefix) <= len(path) and path[:len(prefix)] == prefix


def _resolve_canonical(components, alias_table, max_hops=16):
    current = _normalize_components(components)
    seen = set()
    for _ in range(max_hops):
        if current in seen:
            raise ValueError(f"alias cycle detected at {current!r}")
        seen.add(current)
        matched = None
        for src in sorted(alias_table, key=len, reverse=True):
            if _is_prefix(src, current):
                matched = src
                break
        if matched is None:
            return current
        current = _normalize_components(list(alias_table[matched]) + list(current[len(matched):]))
    raise ValueError(f"alias resolution exceeded {max_hops} hops at {current!r}")


def _longest_mount(path, mounts):
    best = None
    for mount in mounts:
        prefix = mount["prefix"]
        if _is_prefix(prefix, path):
            if best is None or len(prefix) > len(best["prefix"]):
                best = mount
    return best


def _evaluate_write_case(case, mounts_raw, aliases_raw):
    mounts = []
    for entry in mounts_raw:
        mounts.append({
            "id": entry["id"],
            "prefix": _normalize_components(entry["components"]),
            "declared_permission": entry["declared_permission"],
            "pinned_bundle": bool(entry["pinned_bundle"]),
            "free_bytes": entry["free_bytes"],
        })

    alias_table = {
        _normalize_components(entry["from_components"]): _normalize_components(entry["to_components"])
        for entry in aliases_raw
    }

    blocks = set()
    holds = set()
    resolved_active = {}
    space_usage_by_mount = {}
    declared_permissions = {}

    for role in ROLES:
        spec = case["destinations"][role]
        state = spec["state"]
        if state == "verified_disabled":
            evidence_ref = spec.get("evidence_ref")
            if not isinstance(evidence_ref, str) or not evidence_ref.strip():
                holds.add("missing_disabled_evidence")
            continue
        if state == "unknown_default":
            holds.add("unknown_default")
            continue
        if state != "configured":
            raise ValueError(f"unknown destination state for {role}: {state!r}")

        canonical = _resolve_canonical(spec["components"], alias_table)
        resolved_active[role] = canonical
        mount = _longest_mount(canonical, mounts)
        if mount is None:
            holds.add("unknown_permission")
            declared_permissions[role] = "unknown"
            continue

        declared_permissions[role] = mount["declared_permission"]
        if mount["pinned_bundle"]:
            blocks.add("inside_pinned_bundle")
        perm = mount["declared_permission"]
        if perm == "read_only":
            blocks.add("read_only_target")
        elif perm == "shared_writable":
            blocks.add("shared_destination")
        elif perm == "unknown":
            holds.add("unknown_permission")
        elif perm != "private_writable":
            raise ValueError(f"unknown declared permission: {perm!r}")

        req = spec["required_bytes"]
        if type(req) is not int or req < 0:
            raise ValueError(f"invalid required_bytes for {role}: {req!r}")
        space_usage_by_mount[mount["id"]] = space_usage_by_mount.get(mount["id"], 0) + req
        free = mount["free_bytes"]
        if free is None:
            holds.add("unknown_space")
        elif type(free) is not int or free < 0:
            raise ValueError(f"invalid free_bytes for mount {mount['id']}: {free!r}")

    mounts_by_id = {m["id"]: m for m in mounts}
    for mount_id, needed in space_usage_by_mount.items():
        free = mounts_by_id[mount_id]["free_bytes"]
        if free is not None and free < needed:
            blocks.add("insufficient_space")

    active_items = list(resolved_active.items())
    collisions = []
    for index, (role_a, path_a) in enumerate(active_items):
        for role_b, path_b in active_items[index + 1:]:
            if path_a == path_b or _is_prefix(path_a, path_b) or _is_prefix(path_b, path_a):
                collisions.append((role_a, role_b))
    if collisions:
        blocks.add("destination_collision")

    if blocks:
        decision = "block"
    elif holds:
        decision = "hold"
    else:
        decision = "allow_write_layout"

    return {
        "decision": decision,
        "reasons": sorted(blocks | holds),
        "blocks": sorted(blocks),
        "holds": sorted(holds),
        "resolved_active": {role: list(path) for role, path in resolved_active.items()},
        "collisions": sorted(tuple(sorted(pair)) for pair in collisions),
        "declared_permissions": declared_permissions,
    }


def _evaluate_closeout_case(case):
    if case["identity_and_stop_verified"] is not True:
        return "hold_preserve_all"
    if case["shared_destination_involved"]:
        return "hold_operator_reconciliation"
    return "remove_disposable_only"


class StrataWritesTests(unittest.TestCase):
    def _load_doc(self):
        return DOC_PATH.read_text(encoding="utf-8")

    def _load_models_inventories(self):
        models = MODELS_PATH.read_text(encoding="utf-8")
        dry_run = models.split("### Offline synthetic hardware dry run", 1)[1].split("\n### ", 1)[0]
        blocks = re.findall(r"```json\s*([\s\S]*?)\s*```", dry_run)
        self.assertEqual(len(blocks), 2)
        parsed = [json.loads(block, object_pairs_hook=_unique_object) for block in blocks]
        return {item["platform"]["architecture"]: item for item in parsed}

    def test_archive_allowlists_have_matching_literal_entries(self):
        gitignore = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
        gitattributes = (REPO_ROOT / ".gitattributes").read_text(encoding="utf-8").splitlines()
        paths = (
            "openclaw/skills/device-lab/STRATA_WRITES.md",
            "openclaw/skills/tests/test_strata_writes.py",
        )
        for path in paths:
            with self.subTest(path=path):
                self.assertIn(f"!/{path}", gitignore)
                self.assertIn(f"/{path} -export-ignore", gitattributes)
                if (REPO_ROOT / ".git").exists():
                    ignored = subprocess.run(
                        ["git", "check-ignore", "--no-index", path],
                        cwd=REPO_ROOT,
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    self.assertEqual(ignored.returncode, 1, ignored.stdout + ignored.stderr)
                    exported = subprocess.run(
                        ["git", "check-attr", "export-ignore", "--", path],
                        cwd=REPO_ROOT,
                        capture_output=True,
                        text=True,
                        check=True,
                    )
                    self.assertEqual(exported.stdout.strip(), f"{path}: export-ignore: unset")

    def test_companion_references_both_published_synthetic_inventories(self):
        doc = self._load_doc()
        models_inventories = self._load_models_inventories()
        _, blocks = _json_blocks(doc, "## Synthetic path map and inventory walkthrough")
        self.assertEqual(len(blocks), 1)
        data = blocks[0]
        documented = data["inventories"]
        self.assertEqual(set(documented), {"x86_64", "aarch64"})
        for arch, model_inv in models_inventories.items():
            with self.subTest(architecture=arch):
                entry = documented[arch]
                self.assertEqual(entry["architecture"], model_inv["platform"]["architecture"])
                self.assertIs(entry["supported"], model_inv["platform"]["supported"])
                self.assertEqual(entry["cpu_features"], model_inv["cpu"]["features"])
                self.assertIsNone(entry["effective_available_bytes"])
                self.assertIsNone(model_inv["memory"]["effective_available_bytes"])
                self.assertEqual(entry["gpu_backend_status"], model_inv["gpu"]["backend_status"])
                self.assertEqual(entry["gpu_backend_status"], "not_checked")
                self.assertTrue(entry["prior_hold"])

        walked_inventories = {case["inventory"] for case in data["cases"].values()}
        self.assertEqual(walked_inventories, {"x86_64", "aarch64"})

    def test_recompute_all_write_cases_from_synthetic_components(self):
        doc = self._load_doc()
        _, blocks = _json_blocks(doc, "## Synthetic path map and inventory walkthrough")
        self.assertEqual(len(blocks), 1)
        data = copy.deepcopy(blocks[0])
        snapshot = copy.deepcopy(data)

        expected_cases = {
            "x86_default_in_bundle",
            "aarch64_shared_log",
            "x86_unknown_default",
            "aarch64_aliased_collision",
            "x86_corrected_private",
            "aarch64_corrected_private",
            "x86_insufficient_space",
        }
        self.assertEqual(set(data["cases"]), expected_cases)

        results = {}
        for name, case in data["cases"].items():
            with self.subTest(case=name):
                self.assertEqual(set(case["destinations"]), set(ROLES))
                self.assertTrue(case["prior_models_hold_preserved"])
                result = _evaluate_write_case(case, data["mounts"], data["aliases"])
                results[name] = result
                self.assertEqual(case["expected_decision"], result["decision"])
                self.assertEqual(sorted(case["expected_reasons"]), result["reasons"])

        # No mutation of inputs during recomputation.
        self.assertEqual(data, snapshot)

        # Writable default inside pinned bundle blocks even with ample free space.
        bundle_case = data["cases"]["x86_default_in_bundle"]
        bundle_mount = next(m for m in data["mounts"] if m["id"] == "model_bundle_ro")
        self.assertTrue(bundle_mount["pinned_bundle"])
        self.assertEqual(bundle_mount["declared_permission"], "read_only")
        self.assertGreater(bundle_mount["free_bytes"], bundle_case["destinations"]["logs"]["required_bytes"])
        self.assertIn("inside_pinned_bundle", results["x86_default_in_bundle"]["blocks"])
        self.assertIn("read_only_target", results["x86_default_in_bundle"]["blocks"])

        # Shared log destination blocks even with ample free space.
        shared_case = data["cases"]["aarch64_shared_log"]
        shared_mount = next(m for m in data["mounts"] if m["id"] == "shared_logs")
        self.assertEqual(shared_mount["declared_permission"], "shared_writable")
        self.assertGreater(shared_mount["free_bytes"], shared_case["destinations"]["logs"]["required_bytes"])
        self.assertIn("shared_destination", results["aarch64_shared_log"]["blocks"])

        # Verified disabled is distinct from unknown default.
        self.assertEqual(
            data["cases"]["x86_corrected_private"]["destinations"]["caches"]["state"],
            "verified_disabled",
        )
        self.assertEqual(
            data["cases"]["x86_unknown_default"]["destinations"]["caches"]["state"],
            "unknown_default",
        )
        self.assertEqual(results["x86_unknown_default"]["decision"], "hold")
        self.assertEqual(results["x86_unknown_default"]["holds"], ["unknown_default"])
        self.assertEqual(results["x86_corrected_private"]["decision"], "allow_write_layout")
        self.assertEqual(results["aarch64_corrected_private"]["decision"], "allow_write_layout")

        # Two distinct raw path component lists resolve to the same canonical location.
        collision_case = data["cases"]["aarch64_aliased_collision"]
        raw_temp = collision_case["destinations"]["temporary_files"]["components"]
        raw_logs = collision_case["destinations"]["logs"]["components"]
        self.assertNotEqual(raw_temp, raw_logs)
        self.assertEqual(
            results["aarch64_aliased_collision"]["resolved_active"]["temporary_files"],
            results["aarch64_aliased_collision"]["resolved_active"]["logs"],
        )
        self.assertIn(("logs", "temporary_files"), results["aarch64_aliased_collision"]["collisions"])
        self.assertIn("destination_collision", results["aarch64_aliased_collision"]["blocks"])

        # Space check still blocks an otherwise clean private layout when free < required.
        self.assertEqual(results["x86_insufficient_space"]["blocks"], ["insufficient_space"])

    def test_negative_boundary_mutations_are_rejected(self):
        doc = self._load_doc()
        _, blocks = _json_blocks(doc, "## Synthetic path map and inventory walkthrough")
        data = blocks[0]
        clean = copy.deepcopy(data["cases"]["aarch64_corrected_private"])
        self.assertEqual(_evaluate_write_case(clean, data["mounts"], data["aliases"])["decision"], "allow_write_layout")

        # Missing evidence_ref on verified_disabled must hold.
        missing_evidence = copy.deepcopy(clean)
        missing_evidence["destinations"]["caches"] = {"state": "verified_disabled", "evidence_ref": ""}
        res = _evaluate_write_case(missing_evidence, data["mounts"], data["aliases"])
        self.assertEqual(res["decision"], "hold")
        self.assertIn("missing_disabled_evidence", res["holds"])

        # Parent-child nesting between two active roles must block as collision.
        nested = copy.deepcopy(clean)
        nested["destinations"]["logs"]["components"] = nested["destinations"]["caches"]["components"] + ["nested"]
        res = _evaluate_write_case(nested, data["mounts"], data["aliases"])
        self.assertEqual(res["decision"], "block")
        self.assertIn("destination_collision", res["blocks"])

        # Alias cycle must fail loudly instead of silently succeeding.
        cyclic_aliases = [
            {"from_components": ["<synthetic-root>", "loop-a"], "to_components": ["<synthetic-root>", "loop-b"]},
            {"from_components": ["<synthetic-root>", "loop-b"], "to_components": ["<synthetic-root>", "loop-a"]},
        ]
        cyclic_case = copy.deepcopy(clean)
        cyclic_case["destinations"]["logs"]["components"] = ["<synthetic-root>", "loop-a", "run.log"]
        with self.assertRaises(ValueError):
            _evaluate_write_case(cyclic_case, data["mounts"], cyclic_aliases)

    def test_closeout_preserves_preexisting_and_pinned_inputs(self):
        doc = self._load_doc()
        _, blocks = _json_blocks(doc, "## Closeout preserving pre-existing files and pinned inputs")
        self.assertEqual(len(blocks), 1)
        closeout = blocks[0]

        categories = closeout["cleanup_categories"]
        self.assertEqual(
            set(categories),
            {"disposable_run_files", "pinned_inputs", "pre_existing_operator_data", "unresolved_evidence"},
        )
        self.assertTrue(all(isinstance(v, list) and v for v in categories.values()))

        cases = closeout["cases"]
        self.assertEqual(
            set(cases),
            {"verified_closeout", "unresolved_closeout", "shared_destination_cleanup_refused"},
        )
        for name, case in cases.items():
            with self.subTest(case=name):
                self.assertEqual(case["expected_action"], _evaluate_closeout_case(case))
                self.assertTrue(case["preserve_pinned_inputs"])
                self.assertTrue(case["preserve_pre_existing_operator_data"])

        self.assertEqual(cases["verified_closeout"]["expected_action"], "remove_disposable_only")
        self.assertEqual(cases["unresolved_closeout"]["expected_action"], "hold_preserve_all")
        self.assertEqual(
            cases["shared_destination_cleanup_refused"]["expected_action"],
            "hold_operator_reconciliation",
        )

    def test_leaves_runtime_defaults_and_options_for_local_verification(self):
        doc = self._load_doc()
        normalized = " ".join(doc.split()).lower()
        for phrase in (
            "local verification",
            "verified disabled",
            "unknown default",
            "no host",
            "read-only",
            "pre-existing",
            "pinned",
        ):
            self.assertIn(phrase, normalized)
        self.assertNotIn("/home/", doc)
        self.assertNotIn("localhost", normalized)
        self.assertNotIn("127.0.0.1", doc)
        self.assertNotRegex(doc, r"(?i)\b(close[sd]?|fix(e[sd])?|resolve[sd]?) +#[0-9]")


if __name__ == "__main__":
    unittest.main()
