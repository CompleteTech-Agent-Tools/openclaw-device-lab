import copy
import hashlib
import json
import pathlib
import re
import sys
import unittest


SKILL_DIR = pathlib.Path(__file__).resolve().parents[1] / "device-lab"
DOC_PATH = SKILL_DIR / "STRATA_RETENTION.md"

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
sys.path.insert(0, str(SKILL_DIR / "scripts"))
from test_hardware import Fake
import hardware


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _load_section_json(text, heading):
    if heading not in text:
        raise AssertionError(f"missing heading: {heading}")
    section = text.split(heading, 1)[1].split("\n## ", 1)[0]
    blocks = re.findall(r"```json\s*([\s\S]*?)\s*```", section)
    if len(blocks) != 1:
        raise AssertionError(f"expected 1 JSON block under {heading}, found {len(blocks)}")
    return json.loads(blocks[0], object_pairs_hook=_unique_object)


def _evaluate_retention_case(case):
    rendered = case["body_input_tokens"] + case["special_tokens"]
    total = rendered + case["output_allowance_tokens"]
    intended = case["intended"]
    effective = case["effective"]
    headroom = effective["context_tokens"] - total
    evidence = case["policy_evidence_status"]
    policy = effective["retention_policy"]
    reject = effective["reject_overlong_input"]

    if evidence != "verified":
        dropped = None
        retained = None
    elif policy == "full_history_control":
        dropped = 0
        if reject is not True:
            retained = None if total <= effective["context_tokens"] else False
        else:
            retained = total <= effective["context_tokens"]
    elif policy in ("silent_prefix_discard", "sliding_window_shift"):
        overflow = max(0, total - effective["context_tokens"])
        dropped = overflow
        retained = overflow == 0
    else:
        raise ValueError(f"unknown synthetic policy: {policy}")

    if evidence != "verified":
        decision = "hold"
    elif intended != effective:
        decision = "hold"
    elif reject is not True:
        decision = "hold"
    elif policy != "full_history_control":
        decision = "hold"
    elif total > effective["context_tokens"]:
        decision = "reject_overlong"
    else:
        decision = "allow_hypothetical_retention"

    return {
        "rendered_input_tokens": rendered,
        "total_required_tokens": total,
        "headroom_tokens": headroom,
        "dropped_earliest_tokens": dropped,
        "earliest_input_retained": retained,
        "expected_decision": decision,
    }


def _make_x86_probe():
    intel = Fake()
    intel.files["/proc/cpuinfo"] = "\n\n".join(
        f"processor: {number}\nflags: sse4_2 avx2"
        for number in range(4)
    )
    return hardware.probe(intel)


def _make_arm_probe():
    arm = Fake()
    arm.architecture = lambda: "aarch64"
    arm.files["/proc/cpuinfo"] = "\n\n".join(
        f"processor: {number}\nFeatures: neon asimd"
        for number in range(4)
    )
    arm.files["/proc/meminfo"] = PermissionError()
    arm.files["/cg/tenant/job/memory.max"] = PermissionError()
    arm.files["/cg/tenant/memory.max"] = PermissionError()
    arm.files["/cg/memory.max"] = PermissionError()
    arm.dirs["/sys/bus/pci/devices"] = ["0000:00:02.0"]
    arm.files["/sys/bus/pci/devices/0000:00:02.0/vendor"] = "0x8086"
    arm.files["/sys/bus/pci/devices/0000:00:02.0/class"] = "0x030000"
    arm.dirs["/sys/class/drm"] = ["card0"]
    arm.files["/sys/class/drm/card0/device/vendor"] = "0x8086"
    return hardware.probe(arm)


class StrataRetentionDocTests(unittest.TestCase):
    def setUp(self):
        self.text = DOC_PATH.read_text(encoding="utf-8")

    def test_companion_scope_and_worksheet_link(self):
        self.assertIn("](MODELS.md#strata-preparation-worksheet)", self.text)
        normalized = " ".join(self.text.split()).lower()
        for phrase in (
            "source-only offline rehearsal",
            "sends no prompts",
            "invents no strata flags",
            "archive rules",
            "8192",
        ):
            self.assertIn(phrase, normalized)

    def test_synthetic_inventories_match_probe_and_keep_capacity_holds_separate(self):
        data = _load_section_json(self.text, "## Synthetic hardware inventories and capacity holds")
        self.assertEqual(set(data), {"inventories"})
        inventories = data["inventories"]
        self.assertEqual(set(inventories), {"x86_64", "aarch64"})

        x86_probe = _make_x86_probe()
        arm_probe = _make_arm_probe()

        x86 = inventories["x86_64"]
        self.assertEqual(x86["inventory_id"], "<synthetic-x86-inventory>")
        self.assertEqual(x86["provisional_target"], "x86_64")
        self.assertEqual(x86["capacity_hold"], "hold")
        self.assertEqual(x86["probe"]["os"], x86_probe["platform"]["os"])
        self.assertEqual(x86["probe"]["architecture"], x86_probe["platform"]["architecture"])
        self.assertEqual(x86["probe"]["supported"], x86_probe["platform"]["supported"])
        self.assertEqual(x86["probe"]["affinity_count"], x86_probe["cpu"]["affinity_count"])
        self.assertEqual(x86["probe"]["features"], x86_probe["cpu"]["features"])
        self.assertIsNone(x86["probe"]["effective_available_bytes"])
        self.assertEqual(x86["probe"]["effective_available_bytes"], x86_probe["memory"]["effective_available_bytes"])
        self.assertEqual(x86["probe"]["cgroup_status"], x86_probe["memory"]["cgroup_status"])
        self.assertEqual(x86["probe"]["gpu_pci_status"], x86_probe["gpu"]["pci"]["status"])
        self.assertEqual(x86["probe"]["gpu_drm_status"], x86_probe["gpu"]["drm"]["status"])
        self.assertEqual(x86["probe"]["gpu_backend_status"], x86_probe["gpu"]["backend_status"])

        arm = inventories["aarch64"]
        self.assertEqual(arm["inventory_id"], "<synthetic-arm-inventory>")
        self.assertEqual(arm["provisional_target"], "aarch64")
        self.assertEqual(arm["capacity_hold"], "hold")
        self.assertEqual(arm["probe"]["os"], arm_probe["platform"]["os"])
        self.assertEqual(arm["probe"]["architecture"], arm_probe["platform"]["architecture"])
        self.assertEqual(arm["probe"]["supported"], arm_probe["platform"]["supported"])
        self.assertEqual(arm["probe"]["affinity_count"], arm_probe["cpu"]["affinity_count"])
        self.assertEqual(arm["probe"]["features"], arm_probe["cpu"]["features"])
        self.assertIsNone(arm["probe"]["effective_available_bytes"])
        self.assertEqual(arm["probe"]["effective_available_bytes"], arm_probe["memory"]["effective_available_bytes"])
        self.assertEqual(arm["probe"]["cgroup_status"], arm_probe["memory"]["cgroup_status"])
        self.assertEqual(arm["probe"]["gpu_pci_intel_count"], arm_probe["gpu"]["pci"]["counts"]["intel"])
        self.assertEqual(arm["probe"]["gpu_drm_intel_count"], arm_probe["gpu"]["drm"]["counts"]["intel"])
        self.assertEqual(arm["probe"]["gpu_backend_status"], arm_probe["gpu"]["backend_status"])

        for key, inv in inventories.items():
            with self.subTest(inventory=key):
                ev = inv["hypothetical_operator_evidence"]
                self.assertEqual(ev["status"], "hypothetical-separate-from-inventory")
                self.assertAlmostEqual(sum(ev["components_gib"].values()), ev["affordable_per_slot_gib"])
                self.assertEqual(ev["affordable_per_slot_gib"], 6.0)
                self.assertEqual(ev["affordable_per_slot_tokens"], 8192)
                self.assertEqual(inv["capacity_hold"], "hold")

    def test_placeholder_pinned_records_recompute_sha256(self):
        data = _load_section_json(self.text, "## Placeholder pinned records")
        self.assertEqual(set(data), {"pinned_records"})
        records = data["pinned_records"]
        self.assertEqual(set(records), {"build", "model", "tokenizer", "quantization", "template"})
        self.assertRegex(records["quantization"], r"^<[^>]+synthetic[^>]*>$")

        for name in ("build", "model", "tokenizer", "template"):
            with self.subTest(record=name):
                rec = records[name]
                actual = hashlib.sha256(rec["bytes_utf8"].encode("utf-8")).hexdigest()
                self.assertEqual(rec["sha256"], actual)
                self.assertRegex(rec["sha256"], r"^[0-9a-f]{64}$")
                if name == "build":
                    self.assertRegex(rec["source_revision"], r"^<synthetic-[^>]+>$")
                    self.assertRegex(rec["build_id"], r"^<synthetic-[^>]+>$")
                    self.assertRegex(rec["output_ref"], r"^<synthetic-[^>]+>$")
                else:
                    self.assertRegex(rec["revision"], r"^<synthetic-[^>]+>$")

    def test_worked_retention_cases_match_independent_derivation(self):
        data = _load_section_json(self.text, "## Worked retention cases")
        self.assertEqual(set(data), {"cases"})
        cases = data["cases"]

        expected_case_names = {
            "exact_8192_fit_control",
            "one_past_boundary_full_history_reject",
            "one_past_boundary_silent_prefix_discard",
            "one_past_boundary_sliding_window_shift",
            "unverified_full_history_control",
            "intended_effective_context_mismatch",
            "missing_overlong_rejection_flag",
            "special_tokens_push_over_boundary",
        }
        self.assertEqual(set(cases), expected_case_names)

        seen_inventories = set()
        for name, case in cases.items():
            with self.subTest(case=name):
                self.assertIn(case["inventory"], {"x86_64", "aarch64"})
                seen_inventories.add(case["inventory"])
                self.assertEqual(case["inventory_capacity_hold"], "hold")
                derived = _evaluate_retention_case(case)
                for field, value in derived.items():
                    self.assertEqual(case[field], value, f"{name}: {field}")

        self.assertEqual(seen_inventories, {"x86_64", "aarch64"})

        # Spot-check key boundary assertions explicitly.
        exact = cases["exact_8192_fit_control"]
        self.assertEqual(exact["total_required_tokens"], 8192)
        self.assertEqual(exact["headroom_tokens"], 0)
        self.assertEqual(exact["expected_decision"], "allow_hypothetical_retention")
        self.assertTrue(exact["earliest_input_retained"])

        reject = cases["one_past_boundary_full_history_reject"]
        self.assertEqual(reject["total_required_tokens"], 8193)
        self.assertEqual(reject["headroom_tokens"], -1)
        self.assertEqual(reject["dropped_earliest_tokens"], 0)
        self.assertFalse(reject["earliest_input_retained"])
        self.assertEqual(reject["expected_decision"], "reject_overlong")

        discard = cases["one_past_boundary_silent_prefix_discard"]
        self.assertEqual(discard["total_required_tokens"], 8193)
        self.assertEqual(discard["dropped_earliest_tokens"], 1)
        self.assertFalse(discard["earliest_input_retained"])
        self.assertEqual(discard["expected_decision"], "hold")

        shift = cases["one_past_boundary_sliding_window_shift"]
        self.assertEqual(shift["output_allowance_tokens"], 1025)
        self.assertEqual(shift["total_required_tokens"], 8193)
        self.assertEqual(shift["dropped_earliest_tokens"], 1)
        self.assertFalse(shift["earliest_input_retained"])
        self.assertEqual(shift["expected_decision"], "hold")

        unverified = cases["unverified_full_history_control"]
        self.assertEqual(unverified["policy_evidence_status"], "missing")
        self.assertIsNone(unverified["dropped_earliest_tokens"])
        self.assertIsNone(unverified["earliest_input_retained"])
        self.assertEqual(unverified["expected_decision"], "hold")

        mismatch = cases["intended_effective_context_mismatch"]
        self.assertNotEqual(mismatch["intended"]["context_tokens"], mismatch["effective"]["context_tokens"])
        self.assertEqual(mismatch["expected_decision"], "hold")

        no_reject = cases["missing_overlong_rejection_flag"]
        self.assertIs(no_reject["effective"]["reject_overlong_input"], False)
        self.assertIsNone(no_reject["earliest_input_retained"])
        self.assertEqual(no_reject["expected_decision"], "hold")

        special = cases["special_tokens_push_over_boundary"]
        self.assertLessEqual(special["body_input_tokens"] + special["output_allowance_tokens"], 8192)
        self.assertGreater(special["total_required_tokens"], 8192)
        self.assertEqual(special["expected_decision"], "reject_overlong")

    def test_evaluator_denies_every_boundary_violation(self):
        base = {
            "body_input_tokens": 7100,
            "special_tokens": 68,
            "output_allowance_tokens": 1024,
            "intended": {
                "context_tokens": 8192,
                "retention_policy": "full_history_control",
                "reject_overlong_input": True,
            },
            "effective": {
                "context_tokens": 8192,
                "retention_policy": "full_history_control",
                "reject_overlong_input": True,
            },
            "policy_evidence_status": "verified",
        }
        self.assertEqual(_evaluate_retention_case(base)["expected_decision"], "allow_hypothetical_retention")

        unverified = copy.deepcopy(base)
        unverified["policy_evidence_status"] = "unknown"
        res = _evaluate_retention_case(unverified)
        self.assertEqual(res["expected_decision"], "hold")
        self.assertIsNone(res["earliest_input_retained"])

        bad_policy = copy.deepcopy(base)
        bad_policy["effective"]["retention_policy"] = "silent_prefix_discard"
        self.assertEqual(_evaluate_retention_case(bad_policy)["expected_decision"], "hold")

        no_reject = copy.deepcopy(base)
        no_reject["effective"]["reject_overlong_input"] = False
        self.assertEqual(_evaluate_retention_case(no_reject)["expected_decision"], "hold")

        one_over = copy.deepcopy(base)
        one_over["special_tokens"] += 1
        res = _evaluate_retention_case(one_over)
        self.assertEqual(res["expected_decision"], "reject_overlong")
        self.assertEqual(res["dropped_earliest_tokens"], 0)
        self.assertFalse(res["earliest_input_retained"])

        unknown_policy = copy.deepcopy(base)
        unknown_policy["effective"]["retention_policy"] = "invented_policy"
        with self.assertRaises(ValueError):
            _evaluate_retention_case(unknown_policy)


if __name__ == "__main__":
    unittest.main()
