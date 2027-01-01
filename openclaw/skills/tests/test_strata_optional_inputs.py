import copy
import hashlib
import json
import pathlib
import re
import unittest


SKILL_DIR = pathlib.Path(__file__).resolve().parents[1] / "device-lab"
COMPANION = SKILL_DIR / "STRATA_OPTIONAL_INPUTS.md"
MODELS = SKILL_DIR / "MODELS.md"


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON member: {key}")
        result[key] = value
    return result


def _json_block_under(text, heading):
    assert heading in text, f"missing heading: {heading}"
    section = text.split(heading, 1)[1].split("\n## ", 1)[0]
    blocks = re.findall(r"```json\s*([\s\S]*?)\s*```", section)
    assert len(blocks) == 1, f"expected 1 json block under {heading}, got {len(blocks)}"
    return json.loads(blocks[0], object_pairs_hook=_unique_object)


def _sha256_text(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _models_inventories():
    text = MODELS.read_text(encoding="utf-8")
    section = text.split("### Offline synthetic hardware dry run", 1)[1].split("\n### ", 1)[0]
    blocks = re.findall(r"```json\s*([\s\S]*?)\s*```", section)
    assert len(blocks) == 2
    x86 = json.loads(blocks[0], object_pairs_hook=_unique_object)
    arm = json.loads(blocks[1], object_pairs_hook=_unique_object)
    return {"x86_64": x86, "aarch64": arm}


def _evaluate_optional_inputs(fixed_baseline, intended_optional, inventories, case):
    """Independently derive comparison outcome from a worked record."""
    findings = []

    if case["fixed_inputs"] != fixed_baseline:
        return "invalid", "stop", [{"code": "fixed_inputs_changed", "id": None}], []

    for item in fixed_baseline["required_inputs"]:
        if _sha256_text(item["bytes"]) != item["sha256"]:
            return "invalid", "stop", [{"code": "required_digest_mismatch", "id": item["id"]}], []

    intended_by_id = {}
    for entry in intended_optional:
        cid = entry["id"]
        if cid in intended_by_id:
            findings.append({"code": "duplicate_intended_entry", "id": cid})
        else:
            intended_by_id[cid] = entry
    if findings:
        return "invalid", "stop", findings, list(inventories[case["inventory_ref"]]["preserved_holds"])

    observed_by_id = {}
    for entry in case["observed_optional"]:
        cid = entry["id"]
        if cid in observed_by_id:
            findings.append({"code": "duplicate_entry", "id": cid})
        else:
            observed_by_id[cid] = entry
    if findings:
        return "invalid", "stop", findings, list(inventories[case["inventory_ref"]]["preserved_holds"])

    unknown_found = False
    if not case["report_complete"]:
        unknown_found = True
        findings.append({"code": "incomplete_report", "id": None})

    for cid in sorted(set(intended_by_id) | set(observed_by_id)):
        intended = intended_by_id.get(cid)
        observed = observed_by_id.get(cid)

        if observed is None:
            unknown_found = True
            findings.append({"code": "missing_discovery_entry", "id": cid})
            continue

        state = observed["state"]
        if state not in ("enabled", "absent", "unknown"):
            return "invalid", "stop", [{"code": "invalid_state", "id": cid}], list(
                inventories[case["inventory_ref"]]["preserved_holds"]
            )

        if state == "unknown":
            unknown_found = True
            findings.append({"code": "unknown_component_state", "id": cid})
            continue

        if intended is None:
            if state == "enabled":
                findings.append({"code": "unexpected_component", "id": cid})
            continue

        if intended["intent"] == "excluded":
            if state == "enabled":
                findings.append({"code": "excluded_component_enabled", "id": cid})
            continue

        if intended["intent"] == "enabled":
            if state == "absent":
                findings.append({"code": "missing_intended", "id": cid})
                continue
            digest = _sha256_text(observed["bytes"])
            if digest != observed["record_sha256"]:
                findings.append({"code": "corrupt_record_digest", "id": cid})
            elif observed["revision"] != intended["revision"] or digest != intended["sha256"]:
                findings.append({"code": "revision_or_digest_mismatch", "id": cid})

    preserved_holds = list(inventories[case["inventory_ref"]]["preserved_holds"])
    mismatch_codes = {
        "unexpected_component",
        "excluded_component_enabled",
        "missing_intended",
        "corrupt_record_digest",
        "revision_or_digest_mismatch",
    }
    if any(f["code"] in mismatch_codes for f in findings):
        return "mismatch", "stop", findings, preserved_holds
    if unknown_found:
        return "incomplete", "hold", findings, preserved_holds
    return "match", "pass", [], preserved_holds


class StrataOptionalInputsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.doc_text = COMPANION.read_text(encoding="utf-8")
        cls.inv_block = _json_block_under(cls.doc_text, "## Reused synthetic inventory examples")
        cls.worked = _json_block_under(cls.doc_text, "## Worked optional-input comparison")
        cls.models_inv = _models_inventories()

    def test_reuses_exact_models_inventories_and_preserves_holds(self):
        inventories = self.inv_block["inventories"]
        self.assertEqual(set(inventories), {"x86_64", "aarch64"})
        for name in ("x86_64", "aarch64"):
            self.assertEqual(inventories[name]["inventory"], self.models_inv[name])
            self.assertEqual(inventories[name]["provisional_target"], name)
        self.assertEqual(inventories["x86_64"]["preserved_holds"], ["memory_budget_unknown"])
        self.assertEqual(
            inventories["aarch64"]["preserved_holds"],
            ["memory_budget_unknown", "accelerator_placement_unknown"],
        )

    def test_all_worked_cases_match_independent_derivation(self):
        inventories = self.inv_block["inventories"]
        fixed = self.worked["fixed_inputs"]
        intended = self.worked["intended_optional"]
        cases = self.worked["cases"]

        expected_case_names = {
            "matching",
            "reordered_match",
            "unexpected_local_component",
            "missing_intended_component",
            "different_revision",
            "incomplete_discovery_report",
            "duplicate_entry",
        }
        self.assertEqual(set(cases), expected_case_names)

        for name, case in cases.items():
            with self.subTest(case=name):
                outcome, status, findings, holds = _evaluate_optional_inputs(
                    fixed, intended, inventories, case
                )
                self.assertEqual(outcome, case["expected_outcome"])
                self.assertEqual(status, case["expected_status"])
                self.assertEqual(findings, case["expected_findings"])
                self.assertEqual(holds, case["preserved_holds"])
                self.assertEqual(case["fixed_inputs"], fixed)

    def test_reordered_match_uses_same_set_as_matching(self):
        matching = self.worked["cases"]["matching"]["observed_optional"]
        reordered = self.worked["cases"]["reordered_match"]["observed_optional"]
        self.assertNotEqual([x["id"] for x in matching], [x["id"] for x in reordered])
        self.assertEqual(
            {x["id"]: x for x in matching},
            {x["id"]: x for x in reordered},
        )

    def test_unknown_is_never_treated_as_confirmed_absence(self):
        inventories = self.inv_block["inventories"]
        fixed = self.worked["fixed_inputs"]
        intended = self.worked["intended_optional"]
        case = copy.deepcopy(self.worked["cases"]["matching"])
        case["observed_optional"][2]["state"] = "unknown"
        outcome, status, findings, holds = _evaluate_optional_inputs(
            fixed, intended, inventories, case
        )
        self.assertEqual(outcome, "incomplete")
        self.assertEqual(status, "hold")
        self.assertEqual(findings, [{"code": "unknown_component_state", "id": "<optional-component-c>"}])
        self.assertEqual(holds, ["memory_budget_unknown"])

    def test_duplicate_intended_entry_is_rejected(self):
        inventories = self.inv_block["inventories"]
        fixed = self.worked["fixed_inputs"]
        intended = copy.deepcopy(self.worked["intended_optional"])
        intended.append(copy.deepcopy(intended[0]))
        case = self.worked["cases"]["matching"]
        outcome, status, findings, _ = _evaluate_optional_inputs(
            fixed, intended, inventories, case
        )
        self.assertEqual(outcome, "invalid")
        self.assertEqual(status, "stop")
        self.assertEqual(findings, [{"code": "duplicate_intended_entry", "id": "<optional-component-a>"}])

    def test_changed_fixed_input_invalidates_comparison(self):
        inventories = self.inv_block["inventories"]
        fixed = self.worked["fixed_inputs"]
        intended = self.worked["intended_optional"]
        case = copy.deepcopy(self.worked["cases"]["matching"])
        case["fixed_inputs"]["toolchain"] = "<synthetic-toolchain-r2>"
        outcome, status, findings, _ = _evaluate_optional_inputs(
            fixed, intended, inventories, case
        )
        self.assertEqual(outcome, "invalid")
        self.assertEqual(status, "stop")
        self.assertEqual(findings, [{"code": "fixed_inputs_changed", "id": None}])

    def test_excluded_component_enabled_is_rejected(self):
        inventories = self.inv_block["inventories"]
        fixed = self.worked["fixed_inputs"]
        intended = self.worked["intended_optional"]
        case = copy.deepcopy(self.worked["cases"]["matching"])
        case["observed_optional"][2] = {
            "id": "<optional-component-c>",
            "state": "enabled",
            "revision": "<synthetic-opt-c-r1>",
            "bytes": "synthetic-opt-c-r1",
            "record_sha256": _sha256_text("synthetic-opt-c-r1"),
        }
        outcome, status, findings, holds = _evaluate_optional_inputs(
            fixed, intended, inventories, case
        )
        self.assertEqual(outcome, "mismatch")
        self.assertEqual(status, "stop")
        self.assertEqual(findings, [{"code": "excluded_component_enabled", "id": "<optional-component-c>"}])
        self.assertEqual(holds, ["memory_budget_unknown"])

    def test_archive_lists_contain_literal_entries(self):
        repo_root = pathlib.Path(__file__).resolve().parents[3]
        gitignore = (repo_root / ".gitignore").read_text(encoding="utf-8")
        gitattributes = (repo_root / ".gitattributes").read_text(encoding="utf-8")
        for line in (
            "!/openclaw/skills/device-lab/STRATA_OPTIONAL_INPUTS.md",
            "!/openclaw/skills/tests/test_strata_optional_inputs.py",
        ):
            self.assertIn(line, gitignore.splitlines())
        for line in (
            "/openclaw/skills/device-lab/STRATA_OPTIONAL_INPUTS.md -export-ignore",
            "/openclaw/skills/tests/test_strata_optional_inputs.py -export-ignore",
        ):
            self.assertIn(line, gitattributes.splitlines())

    def test_companion_uses_placeholders_only_and_disclaims_support(self):
        lower = self.doc_text.lower()
        self.assertIn("synthetic placeholders only", lower)
        self.assertIn("does not claim platform or target support", lower)
        self.assertIn("never treat `unknown` as `absent`", lower)
        self.assertNotIn("/home/", self.doc_text)


if __name__ == "__main__":
    unittest.main()
