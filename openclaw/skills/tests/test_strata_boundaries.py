import json
import pathlib
import re
import subprocess
import unittest
import unicodedata


SKILL_DIR = pathlib.Path(__file__).resolve().parents[1] / "device-lab"
DOC_PATH = SKILL_DIR / "STRATA_BOUNDARIES.md"
MODELS_PATH = SKILL_DIR / "MODELS.md"


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON member: {key}")
        result[key] = value
    return result


def _load_section_json(markdown, heading):
    assert heading in markdown, f"missing heading: {heading}"
    section = markdown.split(heading, 1)[1].split("\n## ", 1)[0]
    blocks = re.findall(r"```json\s*([\s\S]*?)\s*```", section)
    assert len(blocks) == 1, f"expected 1 JSON block under {heading}, got {len(blocks)}"
    return json.loads(blocks[0], object_pairs_hook=_unique_object), section


def _split_and_merge(text, pattern, merges, vocab):
    """Pure-Python toy pre-splitter and within-piece merger for test verification."""
    pieces = re.findall(pattern, text)
    if "".join(pieces) != text:
        raise AssertionError(f"pattern {pattern!r} failed to reconstruct {text!r}")

    piece_records = []
    token_records = []
    byte_pos = 0
    for piece in pieces:
        piece_bytes = piece.encode("utf-8")
        piece_start = byte_pos
        piece_end = byte_pos + len(piece_bytes)
        piece_records.append({
            "text": piece,
            "byte_start": piece_start,
            "byte_end": piece_end,
            "utf8_hex": piece_bytes.hex(),
        })

        syms = list(piece)
        for left, right, merged in merges:
            out = []
            idx = 0
            while idx < len(syms):
                if idx + 1 < len(syms) and syms[idx] == left and syms[idx + 1] == right:
                    out.append(merged)
                    idx += 2
                else:
                    out.append(syms[idx])
                    idx += 1
            syms = out

        tok_pos = piece_start
        for sym in syms:
            sym_bytes = sym.encode("utf-8")
            tok_start = tok_pos
            tok_end = tok_pos + len(sym_bytes)
            if sym not in vocab:
                raise AssertionError(f"merged symbol {sym!r} missing from toy vocabulary")
            token_records.append({
                "text": sym,
                "id": vocab[sym],
                "byte_start": tok_start,
                "byte_end": tok_end,
            })
            tok_pos = tok_end
        if tok_pos != piece_end:
            raise AssertionError("token spans did not match enclosing piece span")
        byte_pos = piece_end

    return piece_records, token_records


def _assert_exact_utf8_coverage(raw_bytes, spans, label):
    """Verify contiguous, gap-free, overlap-free half-open UTF-8 byte coverage."""
    cursor = 0
    for index, span in enumerate(spans):
        start = span["byte_start"]
        end = span["byte_end"]
        assert type(start) is int and type(end) is int, f"{label}[{index}]: non-int range"
        assert start == cursor, f"{label}[{index}]: expected start {cursor}, got {start}"
        assert end > start, f"{label}[{index}]: empty or reversed range [{start}, {end})"
        assert end <= len(raw_bytes), f"{label}[{index}]: end {end} past {len(raw_bytes)}"
        decoded = raw_bytes[start:end].decode("utf-8")
        assert decoded == span["text"], (
            f"{label}[{index}]: bytes {raw_bytes[start:end]!r} decode to {decoded!r}, "
            f"expected {span['text']!r}"
        )
        cursor = end
    assert cursor == len(raw_bytes), f"{label}: trailing uncovered bytes {cursor} != {len(raw_bytes)}"


class StrataBoundariesTests(unittest.TestCase):
    def setUp(self):
        self.doc = DOC_PATH.read_text(encoding="utf-8")
        self.models = MODELS_PATH.read_text(encoding="utf-8")

    def test_toy_splitting_examples_reconstruct_with_exact_utf8_coverage(self):
        example, _ = _load_section_json(self.doc, "## Worked toy splitting comparison")
        self.assertEqual(set(example), {
            "rendered_string",
            "utf8_byte_length",
            "code_point_length",
            "normalization",
            "vocabulary",
            "merge_priorities",
            "pinned_rule_id",
            "context_budget",
            "rules",
        })

        text = example["rendered_string"]
        raw = text.encode("utf-8")
        self.assertEqual(unicodedata.normalize("NFC", text), text)
        self.assertEqual(example["normalization"], "<synthetic-norm-nfc>")
        self.assertEqual(len(raw), example["utf8_byte_length"])
        self.assertEqual(len(text), example["code_point_length"])

        # Must exercise both a multibyte UTF-8 character and repeated spaces.
        self.assertTrue(any(len(ch.encode("utf-8")) > 1 for ch in text),
                        "rendered_string must contain a multibyte UTF-8 character")
        self.assertIn("  ", text, "rendered_string must contain repeated spaces")
        self.assertEqual(text, "café,  hi!")
        self.assertEqual(len(raw), 11)
        self.assertEqual(len(text), 10)
        # Verify exact bytes of the multibyte character and repeated spaces.
        self.assertEqual(raw[3:5].decode("utf-8"), "é")
        self.assertEqual(raw[3:5].hex(), "c3a9")
        self.assertEqual(raw[6:8].decode("utf-8"), "  ")

        vocab = example["vocabulary"]
        self.assertIs(type(vocab), dict)
        self.assertEqual(len(set(vocab.values())), len(vocab))

        merges = [tuple(entry) for entry in example["merge_priorities"]]
        self.assertTrue(all(len(entry) == 3 for entry in merges))

        budget = example["context_budget"]
        self.assertEqual(set(budget), {
            "context_window_tokens",
            "reserved_output_tokens",
            "available_input_tokens",
        })
        self.assertEqual(
            budget["context_window_tokens"] - budget["reserved_output_tokens"],
            budget["available_input_tokens"],
        )

        rules = example["rules"]
        expected_rules = {
            "attach_leading_space",
            "attach_trailing_space",
            "separate_all_classes",
            "isolate_spaces_attach_punct",
            "missing_rule",
        }
        self.assertEqual(set(rules), expected_rules)
        self.assertEqual(example["pinned_rule_id"], "attach_leading_space")

        pinned_tokens = None
        reconstructed_by_rule = {}
        for rule_id, spec in rules.items():
            with self.subTest(rule=rule_id):
                if spec["pattern"] is None:
                    self.assertEqual(rule_id, "missing_rule")
                    self.assertIsNone(spec["pieces"])
                    self.assertIsNone(spec["tokens"])
                    self.assertIsNone(spec["token_count"])
                    self.assertIsNone(spec["remaining_context_tokens"])
                    self.assertEqual(spec["compatibility"], "unknown")
                    continue

                pieces, tokens = _split_and_merge(text, spec["pattern"], merges, vocab)
                _assert_exact_utf8_coverage(raw, pieces, f"{rule_id}.pieces")
                _assert_exact_utf8_coverage(raw, tokens, f"{rule_id}.tokens")

                self.assertEqual(spec["pieces"], pieces)
                self.assertEqual(spec["tokens"], tokens)
                self.assertEqual(spec["token_count"], len(tokens))
                self.assertEqual(
                    spec["remaining_context_tokens"],
                    budget["available_input_tokens"] - len(tokens),
                )
                reconstructed_by_rule[rule_id] = tokens
                if rule_id == example["pinned_rule_id"]:
                    pinned_tokens = tokens

        self.assertIsNotNone(pinned_tokens)
        pinned_ids = [tok["id"] for tok in pinned_tokens]

        # Pinned matches itself.
        self.assertEqual(rules["attach_leading_space"]["compatibility"], "match")

        # Equal token count mismatch: same length, same remaining context,
        # but different token IDs and byte boundaries.
        trailing = rules["attach_trailing_space"]
        self.assertEqual(trailing["compatibility"], "mismatch")
        self.assertEqual(trailing["token_count"], len(pinned_tokens))
        self.assertEqual(
            trailing["remaining_context_tokens"],
            rules["attach_leading_space"]["remaining_context_tokens"],
        )
        self.assertNotEqual([tok["id"] for tok in trailing["tokens"]], pinned_ids)
        self.assertNotEqual(
            [(tok["byte_start"], tok["byte_end"]) for tok in trailing["tokens"]],
            [(tok["byte_start"], tok["byte_end"]) for tok in pinned_tokens],
        )

        # Length mismatches in both directions shift remaining context.
        separate = rules["separate_all_classes"]
        self.assertEqual(separate["compatibility"], "mismatch")
        self.assertEqual(separate["token_count"], len(pinned_tokens) + 1)
        self.assertEqual(
            separate["remaining_context_tokens"],
            rules["attach_leading_space"]["remaining_context_tokens"] - 1,
        )

        isolate = rules["isolate_spaces_attach_punct"]
        self.assertEqual(isolate["compatibility"], "mismatch")
        self.assertEqual(isolate["token_count"], len(pinned_tokens) - 1)
        self.assertEqual(
            isolate["remaining_context_tokens"],
            rules["attach_leading_space"]["remaining_context_tokens"] + 1,
        )

        # Missing rule leaves compatibility unknown.
        self.assertEqual(rules["missing_rule"]["compatibility"], "unknown")

    def test_coverage_validator_rejects_gaps_and_overlaps(self):
        raw = "café,  hi!".encode("utf-8")
        # Gap between [0, 5) and [6, 11).
        with self.assertRaises(AssertionError):
            _assert_exact_utf8_coverage(raw, [
                {"text": "café", "byte_start": 0, "byte_end": 5},
                {"text": "  hi!", "byte_start": 6, "byte_end": 11},
            ], "gap")
        # Overlap between [0, 6) and [5, 11).
        with self.assertRaises(AssertionError):
            _assert_exact_utf8_coverage(raw, [
                {"text": "café,", "byte_start": 0, "byte_end": 6},
                {"text": ",  hi!", "byte_start": 5, "byte_end": 11},
            ], "overlap")
        # Trailing uncovered byte.
        with self.assertRaises(AssertionError):
            _assert_exact_utf8_coverage(raw, [
                {"text": "café,  hi", "byte_start": 0, "byte_end": 10},
            ], "trailing")
        # Split inside multibyte UTF-8 character 'é' (bytes 3 and 4).
        with self.assertRaises(UnicodeDecodeError):
            _assert_exact_utf8_coverage(raw, [
                {"text": "caf", "byte_start": 0, "byte_end": 4},
                {"text": ",  hi!", "byte_start": 4, "byte_end": 11},
            ], "mid_utf8")

    def test_inventory_comparisons_preserve_both_models_holds(self):
        data, _ = _load_section_json(self.doc, "## Synthetic inventory rule comparisons")
        self.assertEqual(set(data), {"inventories"})
        inventories = data["inventories"]
        self.assertEqual({item["architecture"] for item in inventories}, {"x86_64", "aarch64"})

        # Cross-check that both architectures match the two published dry-run
        # inventories in MODELS.md.
        dry_run = self.models.split("### Offline synthetic hardware dry run", 1)[1]
        dry_run = dry_run.split("\n### ", 1)[0]
        blocks = re.findall(r"```json\s*([\s\S]*?)\s*```", dry_run)
        self.assertEqual(len(blocks), 2)
        models_arches = {
            json.loads(block, object_pairs_hook=_unique_object)["platform"]["architecture"]
            for block in blocks
        }
        self.assertEqual(models_arches, {"x86_64", "aarch64"})

        expected_cases = {
            "matching_rule",
            "equal_count_mismatch",
            "different_length_mismatch",
            "missing_local_rule",
        }
        for entry in inventories:
            with self.subTest(architecture=entry["architecture"]):
                self.assertEqual(set(entry), {
                    "inventory",
                    "architecture",
                    "provisional_target",
                    "hardware_hold_in_force",
                    "earlier_hardware_hold",
                    "cases",
                })
                self.assertEqual(entry["provisional_target"], entry["architecture"])
                self.assertIs(entry["hardware_hold_in_force"], True)
                self.assertIn("hold", entry["earlier_hardware_hold"].lower())

                cases = entry["cases"]
                self.assertEqual(set(cases), expected_cases)
                for case_name, case in cases.items():
                    self.assertEqual(set(case), {
                        "pinned_rule",
                        "local_rule",
                        "rule_compatibility",
                        "token_count_equal",
                        "hardware_hold_in_force",
                        "overall_decision",
                    })
                    self.assertIs(case["hardware_hold_in_force"], True, case_name)
                    self.assertNotEqual(case["overall_decision"], "allow", case_name)
                    self.assertIn(case["overall_decision"], {"hold", "stop"}, case_name)

                self.assertEqual(cases["matching_rule"]["rule_compatibility"], "match")
                self.assertIs(cases["matching_rule"]["token_count_equal"], True)
                self.assertEqual(cases["matching_rule"]["overall_decision"], "hold")

                self.assertEqual(cases["equal_count_mismatch"]["rule_compatibility"], "mismatch")
                self.assertIs(cases["equal_count_mismatch"]["token_count_equal"], True)
                self.assertEqual(cases["equal_count_mismatch"]["overall_decision"], "stop")

                self.assertEqual(cases["different_length_mismatch"]["rule_compatibility"], "mismatch")
                self.assertIs(cases["different_length_mismatch"]["token_count_equal"], False)
                self.assertEqual(cases["different_length_mismatch"]["overall_decision"], "stop")

                self.assertEqual(cases["missing_local_rule"]["local_rule"], None)
                self.assertEqual(cases["missing_local_rule"]["rule_compatibility"], "unknown")
                self.assertIsNone(cases["missing_local_rule"]["token_count_equal"])
                self.assertEqual(cases["missing_local_rule"]["overall_decision"], "hold")

    def test_no_upstream_claims_or_live_references(self):
        lowered = self.doc.lower()
        for forbidden in ("http://", "https://", "/home/", "/root/", "bearer "):
            self.assertNotIn(forbidden, lowered)
        self.assertIn("does not claim upstream", lowered)
        self.assertIn("does not invoke a tokenizer", lowered)
        self.assertIn("does not fetch artifacts", lowered)
        self.assertIn("does not run a service", lowered)

    def test_companion_paths_are_in_download_allowlists(self):
        repo = SKILL_DIR.parents[2]
        if not (repo / ".git").exists():
            self.skipTest("not a git checkout")

        paths = (
            "openclaw/skills/device-lab/STRATA_BOUNDARIES.md",
            "openclaw/skills/tests/test_strata_boundaries.py",
        )
        for path in paths:
            with self.subTest(path=path):
                ignored = subprocess.run(
                    ["git", "check-ignore", "--no-index", path],
                    cwd=repo,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(ignored.returncode, 1, ignored.stdout + ignored.stderr)

                exported = subprocess.run(
                    ["git", "check-attr", "export-ignore", "--", path],
                    cwd=repo,
                    capture_output=True,
                    text=True,
                    check=True,
                )
                self.assertEqual(exported.stdout.strip(), f"{path}: export-ignore: unset")


if __name__ == "__main__":
    unittest.main()
