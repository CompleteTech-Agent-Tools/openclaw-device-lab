import json
import pathlib
import re
import subprocess
import sys
import unittest


SKILL_DIR = pathlib.Path(__file__).resolve().parents[1] / "device-lab"
DOC_PATH = SKILL_DIR / "STRATA_CACHE_GEOMETRY.md"
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
sys.path.insert(0, str(SKILL_DIR / "scripts"))
from test_hardware import Fake
import hardware


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON member: {key}")
        result[key] = value
    return result


def _section_json(text, heading):
    self_check = f"## {heading}"
    if self_check not in text:
        raise AssertionError(f"missing heading: {self_check}")
    section = text.split(self_check, 1)[1].split("\n## ", 1)[0]
    blocks = re.findall(r"```json\s*([\s\S]*?)\s*```", section)
    if len(blocks) != 1:
        raise AssertionError(f"expected 1 JSON block under {self_check}, found {len(blocks)}")
    return json.loads(blocks[0], object_pairs_hook=_unique_object)


def _positive_int(value):
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _compute_payload_bytes(spec, text_slots, context_tokens, fixed_bytes_per_element):
    if spec.get("layout") != "dense_kv":
        return None
    bpe = spec.get("bytes_per_element")
    if not _positive_int(bpe) or bpe != fixed_bytes_per_element:
        return None
    total_layers = spec.get("total_layers")
    groups = spec.get("layer_groups")
    if not _positive_int(total_layers) or not isinstance(groups, list) or not groups:
        return None
    layer_sum = 0
    total_bytes = 0
    per_group = {}
    for group in groups:
        if not isinstance(group, dict):
            return None
        group_id = group.get("group_id")
        layer_count = group.get("layer_count")
        k_heads = group.get("key_heads")
        v_heads = group.get("value_heads")
        k_width = group.get("key_head_width")
        v_width = group.get("value_head_width")
        if not isinstance(group_id, str) or not group_id:
            return None
        if not all(_positive_int(x) for x in (layer_count, k_heads, v_heads, k_width, v_width)):
            return None
        elements_per_token = (k_heads * k_width) + (v_heads * v_width)
        layer_bytes = text_slots * context_tokens * elements_per_token * bpe
        group_bytes = layer_count * layer_bytes
        per_group[group_id] = group_bytes
        layer_sum += layer_count
        total_bytes += group_bytes
    if layer_sum != total_layers:
        return None
    return total_bytes, per_group


def _decide_fit(non_context_bytes, payload_bytes, available_bytes):
    if payload_bytes is None or available_bytes is None:
        return "unknown"
    if not isinstance(available_bytes, int) or isinstance(available_bytes, bool):
        return "unknown"
    return "fit" if non_context_bytes + payload_bytes <= available_bytes else "shortfall"


def _synthetic_inventories():
    intel = Fake()
    intel.files["/proc/cpuinfo"] = "\n\n".join(
        f"processor: {number}\nflags: sse4_2 avx2"
        for number in range(4)
    )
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
    return {"x86_64": hardware.probe(intel), "aarch64": hardware.probe(arm)}


class StrataCacheGeometryTest(unittest.TestCase):
    def setUp(self):
        self.doc = DOC_PATH.read_text(encoding="utf-8")
        self.baseline = _section_json(self.doc, "Fixed baseline and synthetic inventories")
        self.control = self.baseline["control"]
        self.budget = self.baseline["baseline_budget_bytes"]
        self.text_slots = self.control["text_slots"]
        self.context_tokens = self.control["context_tokens"]
        self.bpe = self.control["bytes_per_element"]
        self.non_context = self.budget["non_context_bytes"]

    def test_baseline_controls_and_synthetic_inventory_holds(self):
        self.assertEqual(self.control["bind_scope"], "loopback")
        self.assertEqual(self.text_slots, 1)
        self.assertEqual(self.context_tokens, 8192)
        self.assertIs(self.control["drafting"], False)
        self.assertEqual(self.bpe, 2)

        computed_non_context = (
            self.budget["weights"]
            + self.budget["runtime"]
            + self.budget["other_allocations"]
            + self.budget["reserve"]
        )
        self.assertEqual(computed_non_context, self.non_context)
        self.assertEqual(
            computed_non_context + self.budget["assumed_context"],
            self.budget["total_requirement_bytes"],
        )

        probed = _synthetic_inventories()
        published = self.baseline["synthetic_inventories"]
        self.assertEqual(set(published), {"x86_64", "aarch64"})
        for name, probe in probed.items():
            with self.subTest(inventory=name):
                entry = published[name]
                self.assertEqual(entry["platform"], probe["platform"])
                for key, value in entry["memory"].items():
                    self.assertEqual(value, probe["memory"][key])
                self.assertIsNone(probe["memory"]["effective_available_bytes"])
                self.assertEqual(entry["inventory_decision"], "hold")
                self.assertEqual(entry["fit_decision"], "unknown")
                self.assertEqual(
                    _decide_fit(self.non_context, self.budget["assumed_context"],
                                entry["memory"]["effective_available_bytes"]),
                    "unknown",
                )

    def test_uniform_example_and_query_head_mistake(self):
        uniform = _section_json(self.doc, "Worked example: uniform layers")
        self.assertEqual(uniform["bytes_per_element"], self.bpe)
        computed = _compute_payload_bytes(
            uniform, self.text_slots, self.context_tokens, self.bpe
        )
        self.assertIsNotNone(computed)
        payload_bytes, _ = computed
        self.assertEqual(payload_bytes, uniform["expected_payload_bytes"])
        self.assertEqual(payload_bytes, self.budget["assumed_context"])
        self.assertIs(uniform["matches_assumed_context"], True)
        self.assertEqual(
            self.non_context + payload_bytes,
            uniform["expected_total_requirement_bytes"],
        )
        decision = _decide_fit(
            self.non_context, payload_bytes, uniform["hypothetical_available_bytes"]
        )
        self.assertEqual(decision, uniform["expected_decision"])
        self.assertEqual(decision, "fit")

        mistake = uniform["mistakes"]["using_query_heads"]
        group = uniform["layer_groups"][0]
        wrong_heads = mistake["assumed_head_count_per_side"]
        self.assertEqual(wrong_heads, group["query_heads"])
        self.assertNotEqual(wrong_heads, group["key_heads"])
        wrong_spec = {
            "layout": uniform["layout"],
            "bytes_per_element": uniform["bytes_per_element"],
            "total_layers": uniform["total_layers"],
            "layer_groups": [
                {
                    "group_id": "query_heads_mistake",
                    "layer_count": group["layer_count"],
                    "key_heads": wrong_heads,
                    "value_heads": wrong_heads,
                    "key_head_width": group["key_head_width"],
                    "value_head_width": group["value_head_width"],
                }
            ],
        }
        wrong_payload, _ = _compute_payload_bytes(
            wrong_spec, self.text_slots, self.context_tokens, self.bpe
        )
        self.assertEqual(wrong_payload, mistake["expected_payload_bytes"])
        self.assertEqual(
            self.non_context + wrong_payload,
            mistake["expected_total_requirement_bytes"],
        )
        wrong_decision = _decide_fit(
            self.non_context, wrong_payload, mistake["hypothetical_available_bytes"]
        )
        self.assertEqual(wrong_decision, mistake["expected_decision"])
        self.assertEqual(wrong_decision, "shortfall")
        self.assertNotEqual(wrong_decision, decision)
        self.assertIs(mistake["changes_fit_decision"], True)

    def test_grouped_example_and_representative_layer_mistakes(self):
        grouped = _section_json(self.doc, "Worked example: distinct layer groups")
        self.assertEqual(grouped["bytes_per_element"], self.bpe)
        computed = _compute_payload_bytes(
            grouped, self.text_slots, self.context_tokens, self.bpe
        )
        self.assertIsNotNone(computed)
        payload_bytes, per_group = computed
        self.assertEqual(per_group, grouped["expected_group_payload_bytes"])
        self.assertEqual(payload_bytes, grouped["expected_payload_bytes"])
        self.assertNotEqual(payload_bytes, self.budget["assumed_context"])
        self.assertIs(grouped["matches_assumed_context"], False)
        self.assertEqual(
            self.non_context + payload_bytes,
            grouped["expected_total_requirement_bytes"],
        )
        decision = _decide_fit(
            self.non_context, payload_bytes, grouped["hypothetical_available_bytes"]
        )
        self.assertEqual(decision, grouped["expected_decision"])
        self.assertEqual(decision, "fit")

        groups_by_id = {g["group_id"]: g for g in grouped["layer_groups"]}
        heavy = groups_by_id["heavy_asymmetric_layers"]
        self.assertNotEqual(heavy["key_head_width"], heavy["value_head_width"])

        for mistake_name in ("repeat_heavy_group_all_layers", "repeat_light_group_all_layers"):
            with self.subTest(mistake=mistake_name):
                mistake = grouped["mistakes"][mistake_name]
                rep = groups_by_id[mistake["representative_group_id"]]
                wrong_spec = {
                    "layout": grouped["layout"],
                    "bytes_per_element": grouped["bytes_per_element"],
                    "total_layers": grouped["total_layers"],
                    "layer_groups": [
                        {
                            "group_id": rep["group_id"],
                            "layer_count": grouped["total_layers"],
                            "key_heads": rep["key_heads"],
                            "value_heads": rep["value_heads"],
                            "key_head_width": rep["key_head_width"],
                            "value_head_width": rep["value_head_width"],
                        }
                    ],
                }
                wrong_payload, _ = _compute_payload_bytes(
                    wrong_spec, self.text_slots, self.context_tokens, self.bpe
                )
                self.assertEqual(wrong_payload, mistake["expected_payload_bytes"])
                self.assertEqual(
                    self.non_context + wrong_payload,
                    mistake["expected_total_requirement_bytes"],
                )
                budget_bytes = mistake["hypothetical_available_bytes"]
                true_decision = _decide_fit(self.non_context, payload_bytes, budget_bytes)
                wrong_decision = _decide_fit(self.non_context, wrong_payload, budget_bytes)
                self.assertEqual(wrong_decision, mistake["expected_decision"])
                self.assertNotEqual(wrong_decision, true_decision)
                self.assertIs(mistake["changes_fit_decision"], True)

    def test_unknown_geometry_and_unsupported_layouts_stay_unknown(self):
        section = _section_json(self.doc, "Unknown geometry and unsupported layouts")
        cases = section["cases"]
        self.assertGreaterEqual(len(cases), 6)
        for name, spec in cases.items():
            with self.subTest(case=name):
                computed = _compute_payload_bytes(
                    spec, self.text_slots, self.context_tokens, self.bpe
                )
                self.assertIsNone(computed)
                self.assertEqual(
                    _decide_fit(self.non_context, None, spec["hypothetical_available_bytes"]),
                    spec["expected_decision"],
                )
                self.assertEqual(spec["expected_decision"], "unknown")

    def test_doc_distinguishes_lower_bound_and_avoids_private_paths(self):
        lower = self.doc.lower()
        self.assertIn("lower bound", lower)
        self.assertIn("not", lower)
        self.assertIn("measured capacity", lower)
        self.assertNotIn("/home/", self.doc)
        self.assertNotIn("http://", self.doc)
        self.assertNotIn("https://", self.doc)

    def test_guide_and_test_are_registered_in_source_allowlists(self):
        repo = SKILL_DIR.parents[2]
        if not (repo / ".git").exists():
            self.skipTest("not a git checkout")

        for path in (
            "openclaw/skills/device-lab/STRATA_CACHE_GEOMETRY.md",
            "openclaw/skills/tests/test_strata_cache_geometry.py",
        ):
            with self.subTest(path=path):
                ignored = subprocess.run(
                    ["git", "check-ignore", "--no-index", path], cwd=repo,
                    capture_output=True, text=True, check=False)
                self.assertEqual(ignored.returncode, 1, ignored.stdout + ignored.stderr)

                exported = subprocess.run(
                    ["git", "check-attr", "export-ignore", "--", path], cwd=repo,
                    capture_output=True, text=True, check=True)
                self.assertEqual(exported.stdout.strip(), f"{path}: export-ignore: unset")


if __name__ == "__main__":
    unittest.main()
