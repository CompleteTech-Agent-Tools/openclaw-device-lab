import hashlib
import json
import pathlib
import re
import unittest


REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
SKILL_DIR = REPO_ROOT / "openclaw" / "skills" / "device-lab"
COMPANION_PATH = SKILL_DIR / "STRATA_STATIC_LINK.md"
MODELS_PATH = SKILL_DIR / "MODELS.md"


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON member: {key}")
        result[key] = value
    return result


def _extract_json_blocks(markdown_text):
    pattern = re.compile(r"```json\s*\n(.*?)\n```", re.DOTALL)
    return [
        json.loads(match.group(1), object_pairs_hook=_unique_object)
        for match in pattern.finditer(markdown_text)
    ]


def _sha256_text(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _resolve_archive(archive_name, search_order, available_archives):
    for directory in search_order:
        candidate = f"{directory}/{archive_name}"
        if candidate in available_archives:
            return candidate
    return None


def _evaluate_static_link(archive_name, intended, case, memory_hold):
    resolved_archive = _resolve_archive(
        archive_name, case["search_order"], case["available_archives"]
    )
    mem_status = "hold" if memory_hold["effective_available_bytes"] is None else "check"
    if resolved_archive is None:
        return {
            "decision": "hold",
            "reason": "archive_missing",
            "selected_archive": None,
            "index_matches": False,
            "selected_members": [],
            "unused_members": [],
            "memory_hold": mem_status,
        }

    archive_data = case["available_archives"][resolved_archive]
    index_matches = (
        _sha256_text(archive_data["index_bytes"]) == intended["archive_index_sha256"]
    )

    link_map = case["link_map"]
    if not isinstance(link_map, dict) or not link_map.get("selected"):
        return {
            "decision": "hold",
            "reason": "missing_link_map",
            "selected_archive": resolved_archive,
            "index_matches": index_matches,
            "selected_members": [],
            "unused_members": [],
            "memory_hold": mem_status,
        }

    selected_entries = link_map["selected"]
    unused_entries = link_map.get("unused", [])
    selected_members = [entry["member"] for entry in selected_entries]
    unused_members = [entry["member"] for entry in unused_entries]

    if set(selected_members) & set(unused_members):
        return {
            "decision": "hold",
            "reason": "member_classification_conflict",
            "selected_archive": resolved_archive,
            "index_matches": index_matches,
            "selected_members": selected_members,
            "unused_members": unused_members,
            "memory_hold": mem_status,
        }

    for entry in selected_entries:
        if entry["archive_path"] != resolved_archive:
            return {
                "decision": "hold",
                "reason": "link_map_archive_mismatch",
                "selected_archive": resolved_archive,
                "index_matches": index_matches,
                "selected_members": selected_members,
                "unused_members": unused_members,
                "memory_hold": mem_status,
            }

    expected_archive = f"{intended['archive_dir']}/{archive_name}"
    if resolved_archive != expected_archive:
        return {
            "decision": "hold",
            "reason": "archive_shadowed",
            "selected_archive": resolved_archive,
            "index_matches": index_matches,
            "selected_members": selected_members,
            "unused_members": unused_members,
            "memory_hold": mem_status,
        }

    if not index_matches:
        return {
            "decision": "hold",
            "reason": "archive_index_mismatch",
            "selected_archive": resolved_archive,
            "index_matches": False,
            "selected_members": selected_members,
            "unused_members": unused_members,
            "memory_hold": mem_status,
        }

    for member in selected_members:
        expected_digest = intended["selected_members"].get(member)
        member_record = archive_data["members"].get(member)
        if expected_digest is None or member_record is None:
            return {
                "decision": "hold",
                "reason": "member_missing_pin",
                "selected_archive": resolved_archive,
                "index_matches": index_matches,
                "selected_members": selected_members,
                "unused_members": unused_members,
                "memory_hold": mem_status,
            }
        if _sha256_text(member_record["bytes"]) != expected_digest:
            return {
                "decision": "hold",
                "reason": "member_digest_mismatch",
                "selected_archive": resolved_archive,
                "index_matches": index_matches,
                "selected_members": selected_members,
                "unused_members": unused_members,
                "memory_hold": mem_status,
            }

    if set(selected_members) != set(intended["selected_members"]):
        return {
            "decision": "hold",
            "reason": "selected_member_set_mismatch",
            "selected_archive": resolved_archive,
            "index_matches": index_matches,
            "selected_members": selected_members,
            "unused_members": unused_members,
            "memory_hold": mem_status,
        }

    return {
        "decision": "match",
        "reason": None,
        "selected_archive": resolved_archive,
        "index_matches": index_matches,
        "selected_members": selected_members,
        "unused_members": unused_members,
        "memory_hold": mem_status,
    }


class StrataStaticLinkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.companion_text = COMPANION_PATH.read_text(encoding="utf-8")
        cls.models_text = MODELS_PATH.read_text(encoding="utf-8")
        cls.walkthroughs = _extract_json_blocks(cls.companion_text)

    def test_allowlisted_for_tracking_and_source_export(self):
        gitignore = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
        gitattributes = (
            (REPO_ROOT / ".gitattributes").read_text(encoding="utf-8").splitlines()
        )
        for rel in (
            "openclaw/skills/device-lab/STRATA_STATIC_LINK.md",
            "openclaw/skills/tests/test_strata_static_link.py",
        ):
            self.assertIn(f"!/{rel}", gitignore)
            self.assertIn(f"/{rel} -export-ignore", gitattributes)

    def test_links_back_to_models_strata_worksheet(self):
        self.assertIn("(MODELS.md#strata-preparation-worksheet)", self.companion_text)
        self.assertIn("## Strata preparation worksheet", self.models_text)

    def test_states_offline_synthetic_boundaries(self):
        lower = self.companion_text.lower()
        self.assertIn("invented synthetic placeholders", lower)
        self.assertIn("invokes no", lower)
        self.assertIn("no claim that upstream strata", lower)

    def test_worked_walkthroughs_match_models_inventories(self):
        self.assertEqual(len(self.walkthroughs), 2)
        by_ref = {block["inventory_ref"]: block for block in self.walkthroughs}
        self.assertEqual(set(by_ref), {"x86_64-synthetic", "aarch64-synthetic"})

        models_blocks = _extract_json_blocks(self.models_text)
        x86_inv = next(
            b
            for b in models_blocks
            if isinstance(b, dict)
            and b.get("platform", {}).get("architecture") == "x86_64"
        )
        arm_inv = next(
            b
            for b in models_blocks
            if isinstance(b, dict)
            and b.get("platform", {}).get("architecture") == "aarch64"
        )

        self.assertEqual(
            by_ref["x86_64-synthetic"]["platform"]["cpu_features"],
            x86_inv["cpu"]["features"],
        )
        self.assertEqual(
            by_ref["x86_64-synthetic"]["memory_hold"]["effective_available_bytes"],
            x86_inv["memory"]["effective_available_bytes"],
        )
        self.assertEqual(
            by_ref["aarch64-synthetic"]["platform"]["cpu_features"],
            arm_inv["cpu"]["features"],
        )
        self.assertEqual(
            by_ref["aarch64-synthetic"]["memory_hold"]["effective_available_bytes"],
            arm_inv["memory"]["effective_available_bytes"],
        )
        self.assertEqual(
            by_ref["aarch64-synthetic"]["memory_hold"]["cgroup_status"],
            arm_inv["memory"]["cgroup_status"],
        )

    def test_all_worked_cases_independently_verified(self):
        for block in self.walkthroughs:
            ref = block["inventory_ref"]
            archive_name = block["intended"]["archive_name"]
            memory_hold = block["memory_hold"]
            self.assertEqual(memory_hold["status"], "hold")
            self.assertIsNone(memory_hold["effective_available_bytes"])

            expected_cases = {
                "matching_native",
                "shadowed_earlier_dir",
                "thin_archive_changed_object",
                "missing_provenance",
            }
            self.assertEqual(set(block["cases"]), expected_cases)

            for case_name, case in block["cases"].items():
                with self.subTest(inventory=ref, case=case_name):
                    intended = case.get("thin_intended", block["intended"])
                    result = _evaluate_static_link(
                        archive_name, intended, case, memory_hold
                    )
                    self.assertEqual(
                        result["decision"], case["expected_link_decision"]
                    )
                    self.assertEqual(
                        result["selected_archive"], case["expected_selected_archive"]
                    )
                    self.assertEqual(
                        result["memory_hold"], case["expected_memory_hold"]
                    )
                    if "expected_reason" in case:
                        self.assertEqual(result["reason"], case["expected_reason"])
                    if "expected_index_matches" in case:
                        self.assertEqual(
                            result["index_matches"], case["expected_index_matches"]
                        )
                    if "expected_selected_members" in case:
                        self.assertEqual(
                            result["selected_members"],
                            case["expected_selected_members"],
                        )
                    if "expected_unused_members" in case:
                        self.assertEqual(
                            result["unused_members"], case["expected_unused_members"]
                        )
                        self.assertFalse(
                            set(result["selected_members"])
                            & set(result["unused_members"])
                        )

    def test_evaluator_refuses_corrupt_or_incomplete_inputs(self):
        x86 = self.walkthroughs[0]
        base_case = json.loads(json.dumps(x86["cases"]["matching_native"]))
        intended = x86["intended"]
        archive_name = intended["archive_name"]
        mem_hold = x86["memory_hold"]

        # Empty selected list in link map -> hold as missing_link_map
        empty_map = json.loads(json.dumps(base_case))
        empty_map["link_map"]["selected"] = []
        self.assertEqual(
            _evaluate_static_link(archive_name, intended, empty_map, mem_hold)["reason"],
            "missing_link_map",
        )

        # Member listed as both selected and unused -> hold
        conflict = json.loads(json.dumps(base_case))
        conflict["link_map"]["unused"].append(conflict["link_map"]["selected"][0])
        self.assertEqual(
            _evaluate_static_link(archive_name, intended, conflict, mem_hold)["reason"],
            "member_classification_conflict",
        )

        # Changed archive index bytes -> hold
        bad_index = json.loads(json.dumps(base_case))
        bad_index["available_archives"]["<pinned-dir-x86>/libmath.a"][
            "index_bytes"
        ] = "tampered-index"
        res = _evaluate_static_link(archive_name, intended, bad_index, mem_hold)
        self.assertEqual(res["decision"], "hold")
        self.assertEqual(res["reason"], "archive_index_mismatch")
        self.assertFalse(res["index_matches"])

        # Link map points to an archive different from search_order resolution -> hold
        wrong_map_arch = json.loads(json.dumps(base_case))
        wrong_map_arch["link_map"]["selected"][0]["archive_path"] = (
            "<other-dir-x86>/libmath.a"
        )
        self.assertEqual(
            _evaluate_static_link(archive_name, intended, wrong_map_arch, mem_hold)[
                "reason"
            ],
            "link_map_archive_mismatch",
        )

        # Missing archive in search_order -> hold
        missing_arch = json.loads(json.dumps(base_case))
        missing_arch["search_order"] = ["<empty-dir-x86>"]
        self.assertEqual(
            _evaluate_static_link(archive_name, intended, missing_arch, mem_hold)[
                "reason"
            ],
            "archive_missing",
        )


if __name__ == "__main__":
    unittest.main()
