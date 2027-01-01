import json
import pathlib
import re
import subprocess
import unittest


REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
SKILL_DIR = REPO_ROOT / "openclaw" / "skills" / "device-lab"
COMPANION_DOC = SKILL_DIR / "STRATA_CACHE_FORMATS.md"
MODELS_DOC = SKILL_DIR / "MODELS.md"


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON member: {key}")
        result[key] = value
    return result


def _load_single_json_block(text):
    blocks = re.findall(r"```json\s*([\s\S]*?)\s*```", text)
    if len(blocks) != 1:
        raise AssertionError(f"expected exactly 1 json block, found {len(blocks)}")
    return json.loads(blocks[0], object_pairs_hook=_unique_object)


def _parse_summary_table(text):
    rows = {}
    for line in text.splitlines():
        if not line.startswith("| `"):
            continue
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if len(cells) != 9:
            raise AssertionError(f"unexpected table column count ({len(cells)}): {line}")
        name = cells[0].strip("`")
        rows[name] = {
            "pinned": cells[1],
            "observed": cells[2],
            "context_cache_bytes": None if cells[3] == "`null`" else int(cells[3]),
            "total_required_bytes": None if cells[4] == "`null`" else int(cells[4]),
            "available_bytes": None if cells[5] == "`null`" else int(cells[5]),
            "margin_bytes": None if cells[6] == "`null`" else int(cells[6]),
            "decision": cells[7].strip("`"),
            "reasons": [] if cells[8] == "none" else [r.strip().strip("`") for r in cells[8].split(",")],
        }
    return rows


def _evaluate_case(case, fixed, widths):
    reasons = []
    pinned = case["pinned"]
    observed = case["observed"]

    if observed["key_format"] is None or observed["value_format"] is None:
        reasons.append("missing_effective_format_evidence")
        key_bytes = None
        value_bytes = None
        context_cache_bytes = None
        total_required_bytes = None
    else:
        if (
            observed["key_format"] != pinned["key_format"]
            or observed["value_format"] != pinned["value_format"]
        ):
            reasons.append("format_pin_disagreement")
        key_width = widths[observed["key_format"]]
        value_width = widths[observed["value_format"]]
        factor = case["layers"] * fixed["slots"] * fixed["positions"]
        key_bytes = factor * case["key_elements_per_layer"] * key_width
        value_bytes = factor * case["value_elements_per_layer"] * value_width
        context_cache_bytes = key_bytes + value_bytes
        components = case["components_bytes"]
        total_required_bytes = (
            components["weights_bytes"]
            + components["runtime_bytes"]
            + context_cache_bytes
            + components["other_allocations_bytes"]
            + components["reserve_bytes"]
        )

    available = case["available_bytes"]
    if available is None:
        reasons.append("unknown_effective_capacity")
        margin_bytes = None
    elif total_required_bytes is None:
        margin_bytes = None
    else:
        margin_bytes = available - total_required_bytes
        if margin_bytes < 0:
            reasons.append("capacity_shortfall")

    decision = "fit" if not reasons else "hold"
    return {
        "key_bytes": key_bytes,
        "value_bytes": value_bytes,
        "context_cache_bytes": context_cache_bytes,
        "total_required_bytes": total_required_bytes,
        "margin_bytes": margin_bytes,
        "decision": decision,
        "reasons": reasons,
    }


class StrataCacheFormatsTests(unittest.TestCase):
    def setUp(self):
        self.text = COMPANION_DOC.read_text(encoding="utf-8")
        self.data = _load_single_json_block(self.text)
        self.table = _parse_summary_table(self.text)

    def test_inventory_profiles_match_models_and_keep_unknown_limits(self):
        models_text = MODELS_DOC.read_text(encoding="utf-8")
        dry_run = models_text.split("### Offline synthetic hardware dry run", 1)[1].split("\n### ", 1)[0]
        blocks = re.findall(r"```json\s*([\s\S]*?)\s*```", dry_run)
        self.assertEqual(len(blocks), 2)
        expected_x86 = json.loads(blocks[0], object_pairs_hook=_unique_object)
        expected_arm = json.loads(blocks[1], object_pairs_hook=_unique_object)

        profiles = self.data["inventory_profiles"]
        self.assertEqual(set(profiles), {"x86_64", "aarch64"})

        x86 = dict(profiles["x86_64"])
        self.assertEqual(x86.pop("capacity_decision"), "hold")
        self.assertEqual(x86, expected_x86)
        self.assertIsNone(x86["memory"]["effective_available_bytes"])
        self.assertIsNone(x86["cpu"]["quota_cores"])

        arm = dict(profiles["aarch64"])
        self.assertEqual(arm.pop("capacity_decision"), "hold")
        self.assertEqual(arm, expected_arm)
        self.assertIsNone(arm["memory"]["effective_available_bytes"])
        self.assertIsNone(arm["memory"]["total_bytes"])
        self.assertEqual(arm["memory"]["cgroup_status"], "unknown")

    def test_recomputed_bytes_and_decisions_match_json_and_table(self):
        fixed = self.data["fixed_parameters"]
        self.assertEqual(fixed, {"slots": 1, "positions": 8192, "gib_bytes": 1073741824})
        widths = self.data["format_widths_bytes"]
        cases = self.data["cases"]

        expected_cases = {
            "exact_fit_asymmetric",
            "wider_value_breaks_exact_fit",
            "one_byte_shortfall",
            "missing_value_format_sufficient_memory",
            "missing_key_format_sufficient_memory",
            "pin_disagreement_sufficient_memory",
            "unknown_effective_capacity",
        }
        self.assertEqual(set(cases), expected_cases)
        self.assertEqual(set(self.table), expected_cases)

        for name, case in cases.items():
            with self.subTest(case=name):
                self.assertIn(case["inventory_profile"], self.data["inventory_profiles"])
                self.assertNotEqual(
                    case["key_elements_per_layer"],
                    case["value_elements_per_layer"],
                )
                self.assertEqual(
                    set(case["components_bytes"]),
                    {"weights_bytes", "runtime_bytes", "other_allocations_bytes", "reserve_bytes"},
                )
                computed = _evaluate_case(case, fixed, widths)
                self.assertEqual(computed["key_bytes"], case["key_bytes"])
                self.assertEqual(computed["value_bytes"], case["value_bytes"])
                self.assertEqual(computed["context_cache_bytes"], case["context_cache_bytes"])
                self.assertEqual(computed["total_required_bytes"], case["total_required_bytes"])
                self.assertEqual(computed["margin_bytes"], case["margin_bytes"])
                self.assertEqual(computed["decision"], case["expected_decision"])
                self.assertEqual(computed["reasons"], case["expected_reasons"])

                row = self.table[name]
                self.assertEqual(row["context_cache_bytes"], computed["context_cache_bytes"])
                self.assertEqual(row["total_required_bytes"], computed["total_required_bytes"])
                self.assertEqual(row["available_bytes"], case["available_bytes"])
                self.assertEqual(row["margin_bytes"], computed["margin_bytes"])
                self.assertEqual(row["decision"], computed["decision"])
                self.assertEqual(row["reasons"], computed["reasons"])

    def test_asymmetric_exact_fit_and_wider_value_and_one_byte_shortfall(self):
        cases = self.data["cases"]
        exact = cases["exact_fit_asymmetric"]
        wider = cases["wider_value_breaks_exact_fit"]
        short = cases["one_byte_shortfall"]

        self.assertEqual(exact["expected_decision"], "fit")
        self.assertEqual(exact["margin_bytes"], 0)
        self.assertEqual(exact["context_cache_bytes"], 1073741824)
        self.assertEqual(exact["total_required_bytes"], 6442450944)

        self.assertEqual(wider["components_bytes"], exact["components_bytes"])
        self.assertEqual(wider["pinned"], exact["pinned"])
        self.assertEqual(wider["available_bytes"], exact["available_bytes"])
        self.assertEqual(wider["expected_decision"], "hold")
        self.assertEqual(wider["margin_bytes"], -268435456)
        self.assertEqual(
            wider["expected_reasons"],
            ["format_pin_disagreement", "capacity_shortfall"],
        )

        self.assertEqual(short["available_bytes"], exact["total_required_bytes"] - 1)
        self.assertEqual(short["margin_bytes"], -1)
        self.assertEqual(short["expected_decision"], "hold")
        self.assertEqual(short["expected_reasons"], ["capacity_shortfall"])

    def test_missing_evidence_and_pin_disagreement_hold_even_with_headroom(self):
        cases = self.data["cases"]
        for name, expected_reason in (
            ("missing_value_format_sufficient_memory", "missing_effective_format_evidence"),
            ("missing_key_format_sufficient_memory", "missing_effective_format_evidence"),
            ("pin_disagreement_sufficient_memory", "format_pin_disagreement"),
        ):
            with self.subTest(case=name):
                case = cases[name]
                self.assertEqual(case["available_bytes"], 8589934592)
                self.assertEqual(case["expected_decision"], "hold")
                self.assertEqual(case["expected_reasons"], [expected_reason])

    def test_new_files_are_included_in_source_archives(self):
        if not (REPO_ROOT / ".git").exists():
            self.skipTest("not a git checkout")
        for rel_path in (
            "openclaw/skills/device-lab/STRATA_CACHE_FORMATS.md",
            "openclaw/skills/tests/test_strata_cache_formats.py",
        ):
            with self.subTest(path=rel_path):
                ignored = subprocess.run(
                    ["git", "check-ignore", "--no-index", rel_path],
                    cwd=REPO_ROOT,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(ignored.returncode, 1, ignored.stdout + ignored.stderr)

                exported = subprocess.run(
                    ["git", "check-attr", "export-ignore", "--", rel_path],
                    cwd=REPO_ROOT,
                    capture_output=True,
                    text=True,
                    check=True,
                )
                self.assertEqual(exported.stdout.strip(), f"{rel_path}: export-ignore: unset")


if __name__ == "__main__":
    unittest.main()
