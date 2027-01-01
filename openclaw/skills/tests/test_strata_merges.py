import hashlib
import json
import pathlib
import re
import subprocess
import unittest


SKILL_DIR = pathlib.Path(__file__).resolve().parents[1] / "device-lab"
REPO_ROOT = SKILL_DIR.parents[2]


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON member: {key}")
        result[key] = value
    return result


def _section_json(text, heading):
    marker = f"## {heading}"
    if marker not in text:
        raise AssertionError(f"missing heading: {marker}")
    section = text.split(marker, 1)[1].split("\n## ", 1)[0]
    blocks = re.findall(r"```json\s*([\s\S]*?)\s*```", section)
    if len(blocks) != 1:
        raise AssertionError(f"expected 1 JSON block under {marker}, got {len(blocks)}")
    return json.loads(blocks[0], object_pairs_hook=_unique_object)


def _sha256_utf8(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _run_bpe(initial_symbols, merge_rules, vocab):
    """Apply ranked BPE merge pairs deterministically and record each step."""
    symbols = list(initial_symbols)
    steps = [list(symbols)]
    ranks = {(left, right): rank for rank, (left, right) in enumerate(merge_rules)}
    while True:
        best_rank = None
        best_pair = None
        for idx in range(len(symbols) - 1):
            pair = (symbols[idx], symbols[idx + 1])
            rank = ranks.get(pair)
            if rank is not None and (best_rank is None or rank < best_rank):
                best_rank = rank
                best_pair = pair
        if best_pair is None:
            break
        merged = []
        idx = 0
        while idx < len(symbols):
            if (
                idx < len(symbols) - 1
                and (symbols[idx], symbols[idx + 1]) == best_pair
            ):
                merged.append(best_pair[0] + best_pair[1])
                idx += 2
            else:
                merged.append(symbols[idx])
                idx += 1
        symbols = merged
        steps.append(list(symbols))
    token_ids = [vocab[sym] for sym in symbols]
    return steps, symbols, token_ids, len(token_ids)


def _decide_pin(case, intended):
    if (
        case["merge_revision"] is None
        or case["merge_rules"] is None
        or case["merge_text"] is None
        or case["merge_rules_sha256"] is None
    ):
        return "unknown", "hold"
    if (
        case["normalization_rule"] == intended["normalization_rule"]
        and case["vocabulary_sha256"] == intended["vocabulary_sha256"]
        and case["merge_revision"] == intended["merge_revision"]
        and case["merge_rules"] == intended["merge_rules"]
        and case["merge_text"] == intended["merge_text"]
        and case["merge_rules_sha256"] == intended["merge_rules_sha256"]
    ):
        return "match", "allow_tokenization"
    return "mismatch", "hold"


class StrataMergesWorksheetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.doc_text = (SKILL_DIR / "STRATA_MERGES.md").read_text(encoding="utf-8")
        cls.models_text = (SKILL_DIR / "MODELS.md").read_text(encoding="utf-8")
        cls.fixture = _section_json(cls.doc_text, "Toy BPE fixture and independent pins")
        cls.cases = _section_json(cls.doc_text, "Worked merge-priority cases")["cases"]
        cls.hardware = _section_json(
            cls.doc_text, "Synthetic hardware dry-run walkthrough"
        )["hardware_checks"]

    def test_fixture_pins_and_inputs_recompute(self):
        norm = self.fixture["normalization"]
        self.assertEqual(norm["sha256"], _sha256_utf8(norm["rule"]))

        vocab = self.fixture["vocabulary"]
        canonical = json.dumps(vocab["entries"], sort_keys=True, separators=(",", ":"))
        self.assertEqual(vocab["canonical_json"], canonical)
        self.assertEqual(vocab["sha256"], _sha256_utf8(canonical))

        intended = self.fixture["intended"]
        self.assertEqual(intended["normalization_rule"], norm["rule"])
        self.assertEqual(intended["normalization_sha256"], norm["sha256"])
        self.assertEqual(intended["vocabulary_sha256"], vocab["sha256"])
        rendered_merges = "".join(f"{left} {right}\n" for left, right in intended["merge_rules"])
        self.assertEqual(intended["merge_text"], rendered_merges)
        self.assertEqual(intended["merge_rules_sha256"], _sha256_utf8(rendered_merges))

        for name, spec in self.fixture["inputs"].items():
            with self.subTest(input=name):
                raw = spec["text"].encode("utf-8")
                self.assertEqual(spec["utf8_hex"], raw.hex())
                self.assertEqual(spec["sha256"], hashlib.sha256(raw).hexdigest())
                self.assertEqual(spec["initial_symbols"], list(spec["text"]))

    def test_cases_recompute_merges_pins_and_decisions(self):
        intended = self.fixture["intended"]
        vocab = self.fixture["vocabulary"]["entries"]
        inputs = self.fixture["inputs"]

        expected_names = {
            "exact_match",
            "reversed_priority",
            "missing_priority",
            "control_unaffected",
        }
        self.assertEqual(set(self.cases), expected_names)

        for name, case in self.cases.items():
            with self.subTest(case=name):
                self.assertEqual(case["normalization_rule"], intended["normalization_rule"])
                self.assertEqual(case["vocabulary_sha256"], intended["vocabulary_sha256"])

                pin_status, decision = _decide_pin(case, intended)
                self.assertEqual(case["pin_status"], pin_status)
                self.assertEqual(case["tokenization_decision"], decision)

                if case["merge_rules"] is None:
                    self.assertEqual(pin_status, "unknown")
                    self.assertEqual(decision, "hold")
                    self.assertIsNone(case["intermediate_symbols"])
                    self.assertIsNone(case["final_symbols"])
                    self.assertIsNone(case["token_ids"])
                    self.assertIsNone(case["token_count"])
                else:
                    rendered = "".join(f"{l} {r}\n" for l, r in case["merge_rules"])
                    self.assertEqual(case["merge_text"], rendered)
                    self.assertEqual(case["merge_rules_sha256"], _sha256_utf8(rendered))

                    spec = inputs[case["input"]]
                    steps, final_syms, token_ids, count = _run_bpe(
                        spec["initial_symbols"], case["merge_rules"], vocab
                    )
                    self.assertEqual(case["intermediate_symbols"], steps)
                    self.assertEqual(case["final_symbols"], final_syms)
                    self.assertEqual(case["token_ids"], token_ids)
                    self.assertEqual(case["token_count"], count)

        exact = self.cases["exact_match"]
        reversed_case = self.cases["reversed_priority"]
        self.assertEqual(exact["token_count"], reversed_case["token_count"])
        self.assertNotEqual(exact["final_symbols"], reversed_case["final_symbols"])
        self.assertNotEqual(exact["token_ids"], reversed_case["token_ids"])
        self.assertEqual(exact["tokenization_decision"], "allow_tokenization")
        self.assertEqual(reversed_case["tokenization_decision"], "hold")

        # Confirm control string produces identical output under both merge orders
        control_spec = inputs["control"]
        control_exact = _run_bpe(
            control_spec["initial_symbols"], exact["merge_rules"], vocab
        )
        control_rev = _run_bpe(
            control_spec["initial_symbols"], reversed_case["merge_rules"], vocab
        )
        self.assertEqual(control_exact[1:], control_rev[1:])
        self.assertEqual(self.cases["control_unaffected"]["tokenization_decision"], "hold")

    def test_tampered_case_is_held(self):
        intended = self.fixture["intended"]
        tampered = dict(self.cases["exact_match"])
        tampered["merge_rules_sha256"] = "0" * 64
        self.assertEqual(_decide_pin(tampered, intended), ("mismatch", "hold"))

        missing = dict(self.cases["exact_match"])
        missing["merge_rules"] = None
        self.assertEqual(_decide_pin(missing, intended), ("unknown", "hold"))

    def test_both_synthetic_hardware_examples_match_models_md(self):
        dry_run = self.models_text.split("### Offline synthetic hardware dry run", 1)[1]
        dry_run = dry_run.split("\n### ", 1)[0]
        blocks = re.findall(r"```json\s*([\s\S]*?)\s*```", dry_run)
        self.assertEqual(len(blocks), 2)
        models_inventories = {
            item["platform"]["architecture"]: item
            for item in (json.loads(b, object_pairs_hook=_unique_object) for b in blocks)
        }
        self.assertEqual(set(models_inventories), {"x86_64", "aarch64"})
        self.assertEqual({entry["inventory"] for entry in self.hardware}, {"x86_64", "aarch64"})

        for entry in self.hardware:
            arch = entry["architecture"]
            with self.subTest(architecture=arch):
                published = models_inventories[arch]
                self.assertEqual(entry["os"], published["platform"]["os"])
                self.assertEqual(entry["cpu_features"], published["cpu"]["features"])
                self.assertEqual(
                    entry["effective_available_bytes"],
                    published["memory"]["effective_available_bytes"],
                )
                self.assertEqual(
                    entry["gpu_backend_status"], published["gpu"]["backend_status"]
                )
                self.assertEqual(set(entry["cases"]), set(self.cases))
                for case_name, result in entry["cases"].items():
                    self.assertEqual(
                        result["tokenization_decision"],
                        self.cases[case_name]["tokenization_decision"],
                        case_name,
                    )
                    self.assertEqual(result["prompt_use_decision"], "hold", case_name)
                    self.assertTrue(result["open_prerequisites"], case_name)

    def test_disclaimer_avoids_universal_algorithm_claim(self):
        normalized = " ".join(self.doc_text.split()).lower()
        self.assertIn("does **not** claim that strata uses this algorithm universally", normalized)
        self.assertIn("does not run any tokenizer package", normalized)
        self.assertIn("does not fetch artifacts", normalized)
        self.assertIn("does not change the device lab skill", normalized)

    def test_new_paths_are_registered_in_source_lists(self):
        if not (REPO_ROOT / ".git").exists():
            self.skipTest("not a git checkout")
        for rel_path in (
            "openclaw/skills/device-lab/STRATA_MERGES.md",
            "openclaw/skills/tests/test_strata_merges.py",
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
