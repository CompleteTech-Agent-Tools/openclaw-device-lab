import copy
import json
import pathlib
import re
import subprocess
import unittest


SKILL_DIR = pathlib.Path(__file__).resolve().parents[1] / "device-lab"
DOC_PATH = SKILL_DIR / "STRATA_POSITION_SETTINGS.md"
MODELS_PATH = SKILL_DIR / "MODELS.md"

POSITION_KEYS = (
    "scheme",
    "native_context_tokens",
    "rope_freq_base",
    "scaling_method",
    "scaling_factor",
)
ALLOWED_INVENTORIES = {
    "<synthetic-x86-inventory>",
    "<synthetic-arm-inventory>",
}
PLACEHOLDER_RE = re.compile(r"^<[^<>\s]+>$")


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON member: {key}")
        result[key] = value
    return result


def _is_placeholder(value):
    return isinstance(value, str) and bool(PLACEHOLDER_RE.match(value))


def _is_complete_position_settings(record):
    if not isinstance(record, dict):
        return False
    for key in POSITION_KEYS:
        if key not in record or record[key] is None:
            return False
    return True


def _settings_equal(expected, actual):
    for key in POSITION_KEYS:
        left = expected[key]
        right = actual[key]
        if key in ("rope_freq_base", "scaling_factor"):
            if type(left) not in (int, float) or type(right) not in (int, float):
                return False
            if float(left) != float(right):
                return False
        else:
            if type(left) is not type(right) or left != right:
                return False
    return True


def evaluate_position_case(pinned, case):
    """Recompute (decision, reason) strictly from the case inputs."""
    metadata = case.get("model_metadata")
    override = case.get("local_override")
    effective = case.get("effective_reported")
    intended_build_id = case.get("intended_build_id")
    requested_tokens = case.get("requested_context_tokens")

    if not _is_complete_position_settings(metadata):
        return ("hold", "missing_model_metadata")

    if not isinstance(override, dict):
        return ("hold", "unknown_override_status")
    override_status = override.get("status")
    if override_status == "unknown":
        return ("hold", "unknown_override_status")
    if override_status == "documented_absent":
        if not _is_placeholder(override.get("record_ref")) or override.get("settings") is not None:
            return ("hold", "invalid_override_record")
    elif override_status == "present":
        if not _is_placeholder(override.get("record_ref")) or not _is_complete_position_settings(
            override.get("settings")
        ):
            return ("hold", "invalid_override_record")
    else:
        return ("hold", "unknown_override_status")

    if effective is None or not isinstance(effective, dict):
        return ("hold", "missing_effective_evidence")
    if effective.get("build_id") != intended_build_id:
        return ("hold", "effective_report_build_mismatch")
    if not _is_complete_position_settings(effective):
        return ("hold", "missing_effective_evidence")

    reported_tokens = effective.get("reported_context_tokens")
    if type(reported_tokens) is not int or reported_tokens <= 0:
        return ("hold", "missing_effective_evidence")
    if type(requested_tokens) is not int or reported_tokens != requested_tokens:
        return ("hold", "context_count_mismatch")

    if not _settings_equal(pinned, metadata):
        return ("hold", "position_setting_mismatch")
    if override_status == "present" and not _settings_equal(pinned, override["settings"]):
        return ("hold", "position_setting_mismatch")
    if not _settings_equal(pinned, effective):
        return ("hold", "position_setting_mismatch")

    return ("match", "all_sources_match_native_window")


class StrataPositionSettingsDocTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.doc_text = DOC_PATH.read_text(encoding="utf-8")
        blocks = re.findall(r"```json\s*([\s\S]*?)\s*```", cls.doc_text)
        if len(blocks) != 1:
            raise AssertionError(f"expected exactly 1 JSON block, found {len(blocks)}")
        cls.data = json.loads(blocks[0], object_pairs_hook=_unique_object)

    def test_companion_links_to_models_context_ceiling_section(self):
        models_text = MODELS_PATH.read_text(encoding="utf-8")
        self.assertIn("### Worked context ceiling reconciliation", models_text)
        self.assertIn("MODELS.md#worked-context-ceiling-reconciliation", self.doc_text)
        self.assertIn("no claim", self.doc_text.lower())
        self.assertIn("documented_absent", self.doc_text)
        self.assertIn("unknown", self.doc_text)

    def test_top_level_schema_and_placeholders(self):
        self.assertEqual(
            set(self.data),
            {"schema", "intended_build_id", "pinned_position_settings", "cases"},
        )
        self.assertEqual(
            self.data["schema"],
            "device-lab/strata-position-settings-worksheet/1",
        )
        self.assertTrue(_is_placeholder(self.data["intended_build_id"]))

        pinned = self.data["pinned_position_settings"]
        self.assertEqual(set(pinned), {"record_ref", *POSITION_KEYS})
        self.assertTrue(_is_placeholder(pinned["record_ref"]))
        self.assertTrue(_is_placeholder(pinned["scheme"]))
        self.assertEqual(pinned["native_context_tokens"], 8192)
        self.assertEqual(pinned["scaling_method"], "none")
        self.assertEqual(pinned["scaling_factor"], 1.0)

    def test_all_cases_recompute_to_documented_outcomes(self):
        pinned = self.data["pinned_position_settings"]
        cases = self.data["cases"]
        expected_case_names = {
            "x86_matching_native_window",
            "arm_matching_native_window",
            "x86_changed_scaling_same_8192",
            "arm_changed_scaling_same_8192",
            "x86_missing_effective_evidence",
            "arm_unknown_override_status",
            "x86_reduced_window_cannot_prove_settings",
            "arm_reduced_window_missing_effective_settings",
            "x86_effective_report_from_other_build",
        }
        self.assertEqual(set(cases), expected_case_names)

        for name, case in cases.items():
            with self.subTest(case=name):
                self.assertIn(case["inventory"], ALLOWED_INVENTORIES)
                self.assertTrue(_is_placeholder(case["intended_build_id"]))
                self.assertEqual(
                    case["hardware_gate_status"],
                    "still_subject_to_models_md_hold",
                )
                decision, reason = evaluate_position_case(pinned, case)
                self.assertEqual(decision, case["expected_position_decision"])
                self.assertEqual(reason, case["expected_reason"])

    def test_both_inventories_cover_match_scaled_and_missing(self):
        cases = self.data["cases"]
        for prefix, inv in (
            ("x86", "<synthetic-x86-inventory>"),
            ("arm", "<synthetic-arm-inventory>"),
        ):
            self.assertEqual(cases[f"{prefix}_matching_native_window"]["inventory"], inv)
            self.assertEqual(
                cases[f"{prefix}_matching_native_window"]["expected_position_decision"],
                "match",
            )
            scaled = cases[f"{prefix}_changed_scaling_same_8192"]
            self.assertEqual(scaled["inventory"], inv)
            self.assertEqual(scaled["requested_context_tokens"], 8192)
            self.assertEqual(scaled["effective_reported"]["reported_context_tokens"], 8192)
            self.assertNotEqual(
                scaled["effective_reported"]["scaling_factor"],
                self.data["pinned_position_settings"]["scaling_factor"],
            )
            self.assertEqual(scaled["expected_position_decision"], "hold")

        self.assertEqual(
            cases["x86_missing_effective_evidence"]["expected_position_decision"],
            "hold",
        )
        self.assertIsNone(cases["x86_missing_effective_evidence"]["effective_reported"])

        arm_unknown = cases["arm_unknown_override_status"]
        self.assertEqual(arm_unknown["local_override"]["status"], "unknown")
        self.assertIsNone(arm_unknown["local_override"]["record_ref"])
        self.assertEqual(arm_unknown["expected_position_decision"], "hold")

    def test_reducing_requested_window_cannot_establish_loaded_settings(self):
        pinned = self.data["pinned_position_settings"]
        scaled_4096 = self.data["cases"]["x86_reduced_window_cannot_prove_settings"]
        self.assertEqual(scaled_4096["requested_context_tokens"], 4096)
        self.assertEqual(scaled_4096["effective_reported"]["reported_context_tokens"], 4096)
        self.assertEqual(evaluate_position_case(pinned, scaled_4096), ("hold", "position_setting_mismatch"))

        window_only_4096 = self.data["cases"]["arm_reduced_window_missing_effective_settings"]
        self.assertEqual(window_only_4096["requested_context_tokens"], 4096)
        self.assertEqual(window_only_4096["effective_reported"]["reported_context_tokens"], 4096)
        self.assertEqual(
            evaluate_position_case(pinned, window_only_4096),
            ("hold", "missing_effective_evidence"),
        )

    def test_documented_absence_differs_from_unknown_override(self):
        pinned = self.data["pinned_position_settings"]
        base = copy.deepcopy(self.data["cases"]["x86_matching_native_window"])
        self.assertEqual(base["local_override"]["status"], "documented_absent")
        self.assertEqual(evaluate_position_case(pinned, base), ("match", "all_sources_match_native_window"))

        unknown_case = copy.deepcopy(base)
        unknown_case["local_override"] = {"status": "unknown", "record_ref": None, "settings": None}
        self.assertEqual(evaluate_position_case(pinned, unknown_case), ("hold", "unknown_override_status"))

        missing_ref = copy.deepcopy(base)
        missing_ref["local_override"]["record_ref"] = None
        self.assertEqual(evaluate_position_case(pinned, missing_ref), ("hold", "invalid_override_record"))

    def test_evaluator_rejects_freq_base_and_context_mismatch(self):
        pinned = self.data["pinned_position_settings"]
        base = copy.deepcopy(self.data["cases"]["x86_matching_native_window"])

        bad_base = copy.deepcopy(base)
        bad_base["effective_reported"]["rope_freq_base"] = 500000
        self.assertEqual(evaluate_position_case(pinned, bad_base), ("hold", "position_setting_mismatch"))

        bad_build = copy.deepcopy(base)
        bad_build["effective_reported"]["build_id"] = "<synthetic-other-build>"
        self.assertEqual(evaluate_position_case(pinned, bad_build), ("hold", "effective_report_build_mismatch"))

        bad_ctx = copy.deepcopy(base)
        bad_ctx["effective_reported"]["reported_context_tokens"] = 4096
        self.assertEqual(evaluate_position_case(pinned, bad_ctx), ("hold", "context_count_mismatch"))

        missing_meta = copy.deepcopy(base)
        missing_meta["model_metadata"] = None
        self.assertEqual(evaluate_position_case(pinned, missing_meta), ("hold", "missing_model_metadata"))

    def test_no_private_paths_or_secrets_in_doc(self):
        self.assertNotIn("/home/", self.doc_text)
        self.assertNotIn("/Users/", self.doc_text)
        self.assertNotIn("http://", self.doc_text)
        self.assertNotIn("https://", self.doc_text)

    def test_new_paths_remain_export_ignored_until_reviewed(self):
        repo = SKILL_DIR.parents[2]
        if not (repo / ".git").exists():
            self.skipTest("not a git checkout")
        for rel in (
            "openclaw/skills/device-lab/STRATA_POSITION_SETTINGS.md",
            "openclaw/skills/tests/test_strata_position_settings.py",
        ):
            exported = subprocess.run(
                ["git", "check-attr", "export-ignore", "--", rel],
                cwd=repo,
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertEqual(exported.stdout.strip(), f"{rel}: export-ignore: set")


if __name__ == "__main__":
    unittest.main()
