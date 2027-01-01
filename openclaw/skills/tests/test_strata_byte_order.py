import copy
import json
from pathlib import Path
import re
import struct
import unittest


SKILL_DIR = Path(__file__).resolve().parent.parent / "device-lab"
BYTE_ORDER_DOC = SKILL_DIR / "STRATA_BYTE_ORDER.md"
MODELS_DOC = SKILL_DIR / "MODELS.md"


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _extract_json_block(markdown, heading):
    assert heading in markdown, f"missing heading: {heading}"
    section = markdown.split(heading, 1)[1].split("\n## ", 1)[0]
    blocks = re.findall(r"```json\s*([\s\S]*?)\s*```", section)
    assert len(blocks) == 1, f"expected 1 JSON block under {heading}, got {len(blocks)}"
    return json.loads(blocks[0], object_pairs_hook=_unique_object)


def _evaluate_byte_order(case):
    target = case["target_byte_order"]
    executable = case["executable_byte_order"]
    model = case["model_byte_order"]
    model_status = case["model_metadata_status"]
    accepted = case["loader_accepted_byte_orders"]
    loader_status = case["loader_capability_status"]

    if (
        target not in ("little", "big")
        or executable not in ("little", "big")
        or model not in ("little", "big")
        or model_status != "declared"
        or loader_status != "declared"
        or not isinstance(accepted, list)
        or not accepted
        or any(entry not in ("little", "big") for entry in accepted)
    ):
        byte_order_decision = "hold"
    elif executable != target:
        byte_order_decision = "stop"
    elif model not in accepted:
        byte_order_decision = "stop"
    else:
        byte_order_decision = "byte-order-match"

    overall_decision = (
        "hold"
        if byte_order_decision != "byte-order-match"
        or case["other_worksheet_holds"] != "cleared"
        else "allow"
    )
    return byte_order_decision, overall_decision


class StrataByteOrderTests(unittest.TestCase):
    def test_synthetic_multibyte_sentinel_is_host_independent(self):
        doc = BYTE_ORDER_DOC.read_text(encoding="utf-8")
        sentinel = _extract_json_block(doc, "## Synthetic multibyte sentinel")

        self.assertEqual(sentinel["width_bits"], 32)
        self.assertIs(sentinel["signed"], False)
        raw = bytes.fromhex(sentinel["bytes_hex"])
        self.assertEqual(len(raw), 4)

        big_value = int.from_bytes(raw, byteorder="big", signed=False)
        little_value = int.from_bytes(raw, byteorder="little", signed=False)

        self.assertEqual(big_value, struct.unpack(">I", raw)[0])
        self.assertEqual(little_value, struct.unpack("<I", raw)[0])
        self.assertNotEqual(big_value, little_value)

        self.assertEqual(sentinel["expected_values"]["big"], big_value)
        self.assertEqual(sentinel["expected_values"]["little"], little_value)
        self.assertEqual(sentinel["expected_hex"]["big"], f"0x{big_value:08x}")
        self.assertEqual(sentinel["expected_hex"]["little"], f"0x{little_value:08x}")

    def test_inventories_match_models_dry_run_without_implying_byte_order(self):
        doc = BYTE_ORDER_DOC.read_text(encoding="utf-8")
        models = MODELS_DOC.read_text(encoding="utf-8")
        data = _extract_json_block(doc, "## Worked byte-order decisions")

        dry_run = models.split("### Offline synthetic hardware dry run", 1)[1].split(
            "\n### ", 1
        )[0]
        inventory_blocks = re.findall(r"```json\s*([\s\S]*?)\s*```", dry_run)
        self.assertEqual(len(inventory_blocks), 2)
        parsed = [json.loads(block, object_pairs_hook=_unique_object) for block in inventory_blocks]
        by_arch = {item["platform"]["architecture"]: item for item in parsed}

        self.assertEqual(set(data["inventories"]), {"synthetic-x86_64", "synthetic-aarch64"})
        for inv_name, inv in data["inventories"].items():
            with self.subTest(inventory=inv_name):
                source = by_arch[inv["architecture"]]
                self.assertEqual(inv["cpu_flags"], source["cpu"]["features"])
                self.assertNotIn("byte_order", source["platform"])
                self.assertNotIn("endianness", source["platform"])
                self.assertEqual(source["gpu"]["backend_status"], "not_checked")
                self.assertIsNone(source["memory"]["effective_available_bytes"])
                self.assertTrue(inv["worksheet_holds"])

    def test_worked_decisions_and_boundaries(self):
        doc = BYTE_ORDER_DOC.read_text(encoding="utf-8")
        data = _extract_json_block(doc, "## Worked byte-order decisions")
        inventories = data["inventories"]
        cases = data["cases"]

        expected_cases = {
            "matching": ("byte-order-match", "hold"),
            "mismatched_executable": ("stop", "hold"),
            "opposite_order_data_with_loader_support": ("byte-order-match", "hold"),
            "opposite_order_data_without_loader_support": ("stop", "hold"),
            "unavailable_metadata": ("hold", "hold"),
        }
        self.assertEqual(set(cases), set(expected_cases))

        for name, (expected_bo, expected_overall) in expected_cases.items():
            with self.subTest(case=name):
                case = cases[name]
                inv = inventories[case["inventory"]]
                self.assertEqual(case["displayed_architecture"], inv["architecture"])
                self.assertEqual(case["displayed_cpu_flags"], inv["cpu_flags"])
                self.assertRegex(case["pinned_build"], r"^<synthetic-[^>]+>$")
                self.assertEqual(case["other_worksheet_holds"], "in_force")
                self.assertEqual(case["byte_order_decision"], expected_bo)
                self.assertEqual(case["overall_decision"], expected_overall)
                self.assertEqual(_evaluate_byte_order(case), (expected_bo, expected_overall))

        # Opposite-order cases must differ only in explicit loader support.
        with_support = cases["opposite_order_data_with_loader_support"]
        without_support = cases["opposite_order_data_without_loader_support"]
        self.assertNotEqual(with_support["model_byte_order"], with_support["target_byte_order"])
        self.assertIn(with_support["model_byte_order"], with_support["loader_accepted_byte_orders"])
        self.assertNotIn(
            without_support["model_byte_order"],
            without_support["loader_accepted_byte_orders"],
        )

        # Executable mismatch case must differ from target byte order.
        mismatch = cases["mismatched_executable"]
        self.assertNotEqual(mismatch["executable_byte_order"], mismatch["target_byte_order"])

        # Unavailable metadata case must not supply a model byte order.
        unavailable = cases["unavailable_metadata"]
        self.assertIsNone(unavailable["model_byte_order"])
        self.assertEqual(unavailable["model_metadata_status"], "unavailable")

        # Negative mutations: removing any required declaration must hold.
        matching = cases["matching"]
        for field, bad_value in (
            ("target_byte_order", None),
            ("executable_byte_order", None),
            ("model_byte_order", None),
            ("model_metadata_status", "unavailable"),
            ("loader_capability_status", "unavailable"),
            ("loader_accepted_byte_orders", []),
            ("loader_accepted_byte_orders", None),
        ):
            mutated = copy.deepcopy(matching)
            mutated[field] = bad_value
            bo, overall = _evaluate_byte_order(mutated)
            self.assertEqual(bo, "hold", f"expected hold when {field}={bad_value!r}")
            self.assertEqual(overall, "hold")

    def test_placeholders_and_scope_limits_are_documented(self):
        doc = BYTE_ORDER_DOC.read_text(encoding="utf-8")
        normalized = " ".join(doc.split()).lower()
        for phrase in (
            "<pinned-build-revision>",
            "<target-byte-order>",
            "<executable-byte-order>",
            "<model-byte-order-record>",
            "<loader-accepted-byte-orders>",
            "does **not** assert upstream strata support",
            "convert real weights",
            "run binaries",
            "probe hardware",
            "models.md#strata-preparation-worksheet",
            "worksheet holds remain in force",
        ):
            self.assertIn(phrase, normalized)


if __name__ == "__main__":
    unittest.main()
