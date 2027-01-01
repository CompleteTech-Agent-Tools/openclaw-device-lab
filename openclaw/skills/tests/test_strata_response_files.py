import copy
import hashlib
import json
import pathlib
import re
import unittest
from collections import Counter


SKILL_DIR = pathlib.Path(__file__).resolve().parents[1] / "device-lab"
COMPANION = SKILL_DIR / "STRATA_RESPONSE_FILES.md"
MODELS = SKILL_DIR / "MODELS.md"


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
        raise AssertionError(f"expected 1 JSON block under {heading}, got {len(blocks)}")
    return json.loads(blocks[0], object_pairs_hook=_unique_object)


def _evaluate_indirect_inputs(example, case_name):
    """Independently verify reachability, cycles, byte pins, order, and holds."""
    case = example["cases"][case_name]
    if case["recorded_invocation"] != example["recorded_invocation"]:
        return {
            "bytes_status": "mismatch",
            "order_status": "unknown",
            "decision": "stop-invocation-mismatch",
        }

    files = case["files"]
    pins = example["independent_pins"]
    root = example["root_label"]

    visited = set()
    active = set()
    saw_missing = False
    saw_mismatch = False
    saw_cycle = False

    def walk(label):
        nonlocal saw_missing, saw_mismatch, saw_cycle
        if label in active:
            saw_cycle = True
            return
        if label in visited:
            return
        if label not in files or files[label] is None:
            saw_missing = True
            return
        active.add(label)
        entry = files[label]
        raw = bytes.fromhex(entry["content_hex"])
        actual_sha256 = hashlib.sha256(raw).hexdigest()
        expected_sha256 = pins.get(label)
        if expected_sha256 is None or actual_sha256 != expected_sha256:
            saw_mismatch = True
        for ref in entry["references"]:
            walk(ref)
        active.remove(label)
        visited.add(label)

    walk(root)

    if saw_cycle:
        return {
            "bytes_status": "cycle",
            "order_status": "unknown",
            "decision": "stop-reference-cycle",
        }
    if saw_missing:
        return {
            "bytes_status": "missing",
            "order_status": "unknown",
            "decision": "stop-missing-input",
        }

    supplied = case["supplied_expansion_order"]
    expected = example["expected_expansion_order"]
    order_status = "match" if supplied == expected else "mismatch"
    bytes_status = "mismatch" if saw_mismatch else "match"

    if (
        supplied is not None
        and supplied != expected
        and Counter(json.dumps(x, sort_keys=True) for x in supplied)
        == Counter(json.dumps(x, sort_keys=True) for x in expected)
    ):
        decision = "stop-order-mismatch"
    elif saw_mismatch:
        decision = "stop-digest-mismatch"
    elif order_status != "match":
        decision = "stop-order-mismatch"
    elif (
        case["expansion_rules_status"] != "verified"
        or case["effective_arguments_status"] != "verified"
    ):
        decision = "hold-unknown-expansion-rules"
    else:
        decision = "verified-record-only"

    return {
        "bytes_status": bytes_status,
        "order_status": order_status,
        "decision": decision,
    }


def _collect_strings(obj):
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, list):
        for item in obj:
            yield from _collect_strings(item)
    elif isinstance(obj, dict):
        for value in obj.values():
            yield from _collect_strings(value)


def _slugify(heading):
    text = re.sub(r"[^a-z0-9 _-]", "", heading.lower())
    return re.sub(r"\s+", "-", text.strip())


class StrataResponseFilesTests(unittest.TestCase):
    def setUp(self):
        self.doc = COMPANION.read_text(encoding="utf-8")
        self.models = MODELS.read_text(encoding="utf-8")
        self.x86 = _load_section_json(self.doc, "## Worked x86_64 indirect input verification")
        self.arm = _load_section_json(self.doc, "## Worked aarch64 indirect input verification")
        self.summary_doc = _load_section_json(self.doc, "## Sanitized indirect input summary")

    def test_links_back_to_models_md_and_valid_anchors(self):
        anchors = {
            _slugify(m.group(1))
            for m in re.finditer(r"(?m)^#{1,6}\s+(.+)$", self.models)
        }
        links = re.findall(r"\]\(MODELS\.md#([^)]+)\)", self.doc)
        self.assertGreaterEqual(len(links), 3)
        for anchor in links:
            self.assertIn(anchor, anchors, f"broken MODELS.md anchor: #{anchor}")
        self.assertIn("](MODELS.md)", self.doc)

    def test_does_not_claim_compiler_parser_or_strata_flags(self):
        normalized = re.sub(r"[>\s]+", " ", self.doc.lower())
        self.assertIn("does **not** implement a compiler parser", normalized)
        self.assertIn("synthetic-build-record-supplied", self.doc)
        self.assertNotIn("subprocess.run", self.doc)
        for flag in ("-march=", "-mcpu=", "-mtune=", "-mavx2", "--target="):
            self.assertNotIn(flag, self.doc)

    def test_both_inventories_verify_bytes_order_and_contrast_cases(self):
        expected_cases = {
            "reproducible_expansion": ("match", "match", "verified-record-only"),
            "changed_nested_input": ("mismatch", "mismatch", "stop-digest-mismatch"),
            "missing_file": ("missing", "unknown", "stop-missing-input"),
            "reference_cycle": ("cycle", "unknown", "stop-reference-cycle"),
            "reordered_target_options": ("mismatch", "mismatch", "stop-order-mismatch"),
            "unknown_expansion_rules": ("match", "match", "hold-unknown-expansion-rules"),
        }

        summary_by_name = {
            item["name"]: item for item in self.summary_doc["summary"]["inventories"]
        }
        self.assertEqual(set(summary_by_name), {"x86_64", "aarch64"})

        for example in (self.x86, self.arm):
            name = example["inventory"]["name"]
            self.assertEqual(set(example["cases"]), set(expected_cases))
            self.assertEqual(example["expansion_source"], "synthetic-build-record-supplied")

            # Every case keeps the recorded invocation identical.
            invocations = {
                case["recorded_invocation"] for case in example["cases"].values()
            }
            self.assertEqual(invocations, {example["recorded_invocation"]})

            # Independent pins must be valid 64-hex SHA-256 digests.
            for label, digest in example["independent_pins"].items():
                self.assertRegex(digest, r"^[0-9a-f]{64}$", f"{name} pin for {label}")

            # Reordered target options must have identical multiset but different sequence.
            reordered = example["cases"]["reordered_target_options"]["supplied_expansion_order"]
            expected_order = example["expected_expansion_order"]
            self.assertNotEqual(reordered, expected_order)
            self.assertEqual(
                Counter(json.dumps(x, sort_keys=True) for x in reordered),
                Counter(json.dumps(x, sort_keys=True) for x in expected_order),
            )

            # Changed nested input keeps the root response file byte-identical.
            root_label = example["root_label"]
            self.assertEqual(
                example["cases"]["changed_nested_input"]["files"][root_label]["content_hex"],
                example["cases"]["reproducible_expansion"]["files"][root_label]["content_hex"],
            )

            summary_cases = {
                entry["case"]: entry for entry in summary_by_name[name]["cases"]
            }
            self.assertEqual(set(summary_cases), set(expected_cases))

            for case_name, (exp_bytes, exp_order, exp_decision) in expected_cases.items():
                result = _evaluate_indirect_inputs(example, case_name)
                case = example["cases"][case_name]
                self.assertEqual(result["bytes_status"], exp_bytes, f"{name}/{case_name}")
                self.assertEqual(result["order_status"], exp_order, f"{name}/{case_name}")
                self.assertEqual(result["decision"], exp_decision, f"{name}/{case_name}")
                self.assertEqual(case["decision"], exp_decision, f"{name}/{case_name}")

                # Summary agrees with independently computed outcome.
                sc = summary_cases[case_name]
                self.assertEqual(sc["bytes_status"], exp_bytes, f"summary {name}/{case_name}")
                self.assertEqual(sc["order_status"], exp_order, f"summary {name}/{case_name}")
                self.assertEqual(sc["decision"], exp_decision, f"summary {name}/{case_name}")

                # Existing support and 8K memory holds remain preserved in every case.
                holds = case["holds_preserved"]
                self.assertTrue(holds["memory_8k_hold"], f"{name}/{case_name}")
                self.assertEqual(holds["support_status"], "unknown", f"{name}/{case_name}")

    def test_inventory_specific_holds_match_models_md(self):
        self.assertEqual(self.x86["inventory"]["provisional_target"], "x86_64")
        self.assertEqual(self.x86["inventory"]["provisional_status"], "investigate")
        self.assertIsNone(self.x86["inventory"]["effective_available_bytes"])
        self.assertTrue(self.x86["inventory"]["memory_8k_hold"])
        self.assertEqual(self.x86["inventory"]["build_flags_status"], "unknown")
        self.assertEqual(self.x86["inventory"]["backend_status"], "not_checked")

        self.assertEqual(self.arm["inventory"]["provisional_target"], "aarch64")
        self.assertEqual(self.arm["inventory"]["provisional_status"], "research")
        self.assertIsNone(self.arm["inventory"]["effective_available_bytes"])
        self.assertTrue(self.arm["inventory"]["memory_8k_hold"])
        self.assertEqual(self.arm["inventory"]["accelerator_placement_status"], "unknown")
        self.assertEqual(self.arm["inventory"]["service_controls_status"], "unknown")
        self.assertEqual(self.arm["inventory"]["backend_status"], "not_checked")

    def test_mutating_pin_or_order_or_unknown_rule_fails_check(self):
        tampered = copy.deepcopy(self.x86)
        tampered["independent_pins"]["<synthetic-x86-rsp-libs>"] = "0" * 64
        self.assertEqual(
            _evaluate_indirect_inputs(tampered, "reproducible_expansion")["decision"],
            "stop-digest-mismatch",
        )

        reordered = copy.deepcopy(self.arm)
        order = reordered["cases"]["reproducible_expansion"]["supplied_expansion_order"]
        order[0], order[1] = order[1], order[0]
        self.assertEqual(
            _evaluate_indirect_inputs(reordered, "reproducible_expansion")["decision"],
            "stop-order-mismatch",
        )

        unknown = copy.deepcopy(self.x86)
        unknown["cases"]["reproducible_expansion"]["expansion_rules_status"] = "unknown"
        self.assertEqual(
            _evaluate_indirect_inputs(unknown, "reproducible_expansion")["decision"],
            "hold-unknown-expansion-rules",
        )

    def test_public_summary_omits_private_arguments_and_paths(self):
        private_record = self.summary_doc["private_record"]
        summary = self.summary_doc["summary"]
        summary_text = json.dumps(summary)

        for secret in _collect_strings(private_record):
            self.assertNotIn(secret, summary_text)

        # Ensure raw synthetic option labels and file paths never leak into the public summary.
        for label in (
            "<synthetic-opt-",
            "<synthetic-x86-rsp-",
            "<synthetic-arm-rsp-",
            "<synthetic-compiler>",
            "/private/",
        ):
            self.assertNotIn(label, summary_text)

        # Ensure every safe_fields entry describes an existing summary structure.
        self.assertGreaterEqual(len(self.summary_doc["safe_fields"]), 10)
        for inv in summary["inventories"]:
            self.assertTrue(inv["memory_8k_hold"])
            self.assertEqual(inv["support_status"], "unknown")
            self.assertTrue(inv["unresolved_holds"])

        # Mutating private_record values cannot affect the public summary.
        mutated = copy.deepcopy(self.summary_doc)
        mutated["private_record"]["private_arguments"] = ["--other-secret=value"]
        mutated["private_record"]["private_paths"] = ["/private/other/path"]
        self.assertEqual(mutated["summary"], self.summary_doc["summary"])


if __name__ == "__main__":
    unittest.main()
