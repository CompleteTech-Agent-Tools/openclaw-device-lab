import hashlib
import json
import pathlib
import re
import subprocess
import tempfile
import unittest


SKILL_DIR = pathlib.Path(__file__).resolve().parents[1] / "device-lab"
DOC_PATH = SKILL_DIR / "STRATA_TRANSFER.md"


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON member: {key}")
        result[key] = value
    return result


def _json_section(markdown, heading):
    self_check = heading in markdown
    if not self_check:
        raise AssertionError(f"missing heading: {heading}")
    section = markdown.split(heading, 1)[1]
    section = re.split(r"\n#{2,3} ", section, maxsplit=1)[0]
    blocks = re.findall(r"```json\s*([\s\S]*?)\s*```", section)
    if len(blocks) != 1:
        raise AssertionError(f"expected 1 JSON block under {heading}, got {len(blocks)}")
    return json.loads(blocks[0], object_pairs_hook=_unique_object), section


def _validate_retained_list(bundle, piece_list):
    if not piece_list:
        return False, "empty_piece_list"
    expected_start = 0
    for expected_index, entry in enumerate(piece_list):
        if entry["index"] != expected_index:
            return False, "bad_index_order"
        if entry["revision"] != bundle["revision"]:
            return False, "mixed_revision"
        start = entry["start_byte"]
        end = entry["end_byte"]
        if start != expected_start or end <= start:
            return False, "bad_byte_range"
        if entry["length"] != end - start:
            return False, "bad_length"
        expected_start = end
    if expected_start != bundle["total_length"]:
        return False, "length_mismatch"
    return True, "ok"


def _evaluate_reassembly(bundle, retained_list, received_pieces, destination_free_bytes):
    ok, reason = _validate_retained_list(bundle, retained_list)
    if not ok:
        return "hold", reason, None

    if destination_free_bytes < bundle["total_length"]:
        return "hold", "insufficient_destination_capacity", None

    if len(received_pieces) < len(retained_list):
        indices = {p["index"] for p in received_pieces}
        if len(indices) < len(received_pieces):
            return "hold", "repeated_piece", None
        return "hold", "missing_piece", None

    seen = set()
    for piece in received_pieces:
        if piece["index"] in seen:
            return "hold", "repeated_piece", None
        seen.add(piece["index"])

    if len(received_pieces) != len(retained_list):
        return "hold", "unexpected_piece_count", None

    for expected, actual in zip(retained_list, received_pieces):
        if actual["index"] != expected["index"]:
            return "hold", "transposed_pieces", None
        if actual["revision"] != expected["revision"]:
            return "hold", "mixed_revision", None
        raw = bytes.fromhex(actual["bytes_hex"])
        actual_sha = hashlib.sha256(raw).hexdigest()
        if actual_sha != actual["sha256"]:
            return "hold", "corrupt_piece", None
        if actual["start_byte"] != expected["start_byte"] or actual["end_byte"] != expected["end_byte"]:
            return "hold", "interrupted_piece", None
        if len(raw) != expected["length"]:
            return "hold", "interrupted_piece", None
        if actual_sha != expected["sha256"]:
            return "hold", "piece_digest_mismatch", None

    reassembled = b"".join(bytes.fromhex(p["bytes_hex"]) for p in received_pieces)
    if len(reassembled) != bundle["total_length"]:
        return "reject", "final_length_mismatch", None
    if hashlib.sha256(reassembled).hexdigest() != bundle["original_pin_sha256"]:
        return "reject", "final_pin_mismatch", None

    return "accept", "ok", reassembled


class StrataTransferWorksheetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.doc = DOC_PATH.read_text(encoding="utf-8")
        cls.plan, cls.plan_section = _json_section(
            cls.doc, "### Worked placeholder bundle and route plan"
        )
        cls.cases_doc, cls.cases_section = _json_section(
            cls.doc, "## Worked failure and recovery cases"
        )
        cls.bundle = cls.plan["bundle"]
        cls.retained = cls.plan["retained_piece_list"]
        cls.cases = cls.cases_doc["cases"]

    def test_distinguishes_transport_pieces_from_model_shards(self):
        lower = self.doc.lower()
        self.assertIn("## transport pieces vs model shards", lower)
        self.assertIn("never pass transport pieces to a model loader", lower)
        self.assertIn("format-level model shards", lower)
        self.assertIn("[models.md](models.md#strata-preparation-worksheet)", lower)
        self.assertIn("no downloader", lower)
        self.assertIn("no real storage devices", lower)
        self.assertIn("no upstream strata support claims", lower)

    def test_route_plan_carries_one_bundle_across_both_inventories(self):
        bundle = self.bundle
        payload = bytes.fromhex(bundle["payload_hex"])
        self.assertEqual(len(payload), bundle["total_length"])
        self.assertEqual(hashlib.sha256(payload).hexdigest(), bundle["original_pin_sha256"])

        routes = self.plan["routes"]
        self.assertEqual(set(routes), {"direct_copy", "local_reassembly"})
        direct = routes["direct_copy"]
        reassembly = routes["local_reassembly"]

        self.assertEqual(direct["architecture"], "x86_64")
        self.assertEqual(direct["transfer_mode"], "direct_copy")
        self.assertFalse(direct["split_required"])
        self.assertGreaterEqual(direct["media_single_file_limit_bytes"], bundle["total_length"])
        self.assertEqual(direct["context_8k_decision"], "hold")

        self.assertEqual(reassembly["architecture"], "aarch64")
        self.assertEqual(reassembly["transfer_mode"], "local_reassembly")
        self.assertTrue(reassembly["split_required"])
        self.assertLess(reassembly["media_single_file_limit_bytes"], bundle["total_length"])
        self.assertEqual(reassembly["context_8k_decision"], "hold")

        ok, reason = _validate_retained_list(bundle, self.retained)
        self.assertTrue(ok, reason)
        for entry in self.retained:
            raw = bytes.fromhex(entry["bytes_hex"])
            self.assertEqual(raw, payload[entry["start_byte"]:entry["end_byte"]])
            self.assertEqual(len(raw), entry["length"])
            self.assertLessEqual(entry["length"], reassembly["media_single_file_limit_bytes"])
            self.assertEqual(hashlib.sha256(raw).hexdigest(), entry["sha256"])

    def test_direct_copy_and_local_reassembly_with_tiny_files(self):
        bundle = self.bundle
        expected_bytes = bytes.fromhex(bundle["payload_hex"])

        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            direct_case = self.cases["direct_copy_match"]
            direct_file = root / "direct.bin"
            direct_file.write_bytes(bytes.fromhex(direct_case["payload_hex"]))
            self.assertEqual(len(direct_file.read_bytes()), bundle["total_length"])
            self.assertEqual(
                hashlib.sha256(direct_file.read_bytes()).hexdigest(),
                bundle["original_pin_sha256"],
            )
            self.assertEqual(direct_case["expected_decision"], "accept")

            reasm_case = self.cases["reassembly_match"]
            part_dir = root / "parts"
            part_dir.mkdir()
            for piece in reasm_case["pieces"]:
                (part_dir / f"part-{piece['index']:03d}").write_bytes(
                    bytes.fromhex(piece["bytes_hex"])
                )
            decision, reason, result = _evaluate_reassembly(
                bundle,
                self.retained,
                reasm_case["pieces"],
                reasm_case["destination_free_bytes"],
            )
            self.assertEqual((decision, reason), ("accept", "ok"))
            self.assertEqual(result, expected_bytes)

    def test_missing_repeated_transposed_and_mixed_revision_pieces(self):
        for name in ("missing_piece", "repeated_piece", "transposed_pieces", "mixed_revision"):
            with self.subTest(case=name):
                case = self.cases[name]
                decision, reason, result = _evaluate_reassembly(
                    self.bundle,
                    self.retained,
                    case["pieces"],
                    case["destination_free_bytes"],
                )
                self.assertEqual(decision, case["expected_decision"])
                self.assertEqual(decision, "hold")
                self.assertEqual(reason, case["reason"])
                self.assertIsNone(result)

    def test_consistent_pieces_with_wrong_final_digest_are_rejected(self):
        case = self.cases["consistent_pieces_wrong_final_digest"]
        alt_list = case["alternate_piece_list"]
        ok, reason = _validate_retained_list(self.bundle, alt_list)
        self.assertTrue(ok, reason)

        # Pieces match the alternate list individually, yet the complete
        # artifact disagrees with the original build/model pin.
        decision, reason, result = _evaluate_reassembly(
            self.bundle,
            alt_list,
            case["pieces"],
            case["destination_free_bytes"],
        )
        self.assertEqual(decision, case["expected_decision"])
        self.assertEqual(decision, "reject")
        self.assertEqual(reason, case["reason"])
        self.assertIsNone(result)

        combined = b"".join(bytes.fromhex(p["bytes_hex"]) for p in case["pieces"])
        self.assertEqual(hashlib.sha256(combined).hexdigest(), case["reassembled_sha256"])
        self.assertNotEqual(case["reassembled_sha256"], self.bundle["original_pin_sha256"])

    def test_interrupted_transfer_keeps_verified_pieces_and_holds(self):
        case = self.cases["interrupted_transfer"]
        decision, reason, result = _evaluate_reassembly(
            self.bundle,
            self.retained,
            case["pieces"],
            case["destination_free_bytes"],
        )
        self.assertEqual(decision, case["expected_decision"])
        self.assertEqual(decision, "hold")
        self.assertEqual(reason, case["reason"])
        self.assertIsNone(result)
        self.assertEqual(case["verified_keep_indices"], [0, 1])
        self.assertEqual(case["incomplete_retry_indices"], [2])

    def test_replace_stale_piece_transitions_from_hold_to_accept(self):
        case = self.cases["replace_stale_piece"]
        before = [
            self.retained[0],
            case["stale_piece"],
            self.retained[2],
        ]
        decision, reason, result = _evaluate_reassembly(
            self.bundle, self.retained, before, case["destination_free_bytes"]
        )
        self.assertEqual(decision, case["expected_decision_before_replace"])
        self.assertEqual(decision, "hold")
        self.assertEqual(reason, "mixed_revision")
        self.assertIsNone(result)

        after = [
            self.retained[0],
            case["replacement_piece"],
            self.retained[2],
        ]
        decision, reason, result = _evaluate_reassembly(
            self.bundle, self.retained, after, case["destination_free_bytes"]
        )
        self.assertEqual(decision, case["expected_decision_after_replace"])
        self.assertEqual(decision, "accept")
        self.assertEqual(reason, "ok")
        self.assertEqual(result, bytes.fromhex(self.bundle["payload_hex"]))

    def test_destination_capacity_hold_prevents_write(self):
        case = self.cases["destination_capacity_hold"]
        self.assertEqual(case["required_result_bytes"], self.bundle["total_length"])
        self.assertEqual(case["required_with_coexisting_pieces_bytes"], self.bundle["total_length"] * 2)
        self.assertLess(case["destination_free_bytes"], case["required_result_bytes"])
        decision, reason, result = _evaluate_reassembly(
            self.bundle, self.retained, self.retained, case["destination_free_bytes"]
        )
        self.assertEqual(decision, case["expected_decision"])
        self.assertEqual(decision, "hold")
        self.assertEqual(reason, case["reason"])
        self.assertIsNone(result)

    def test_cleanup_section_preserves_evidence_and_pinned_inputs(self):
        self.assertIn("## Cleanup and closeout", self.doc)
        section = self.doc.split("## Cleanup and closeout", 1)[1].lower()
        for phrase in (
            "disposable staging",
            "retain intact as evidence",
            "never delete as transfer scratch",
            "preserve privately for operator reconciliation",
            "when ownership or disposition is unclear",
        ):
            self.assertIn(phrase, section)

    def test_files_are_not_ignored_or_excluded_from_archives(self):
        repo = SKILL_DIR.parents[2]
        if not (repo / ".git").exists():
            self.skipTest("not a git checkout")
        for rel in (
            "openclaw/skills/device-lab/STRATA_TRANSFER.md",
            "openclaw/skills/tests/test_strata_transfer.py",
        ):
            ignored = subprocess.run(
                ["git", "check-ignore", "--no-index", rel],
                cwd=repo,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(ignored.returncode, 1, ignored.stdout + ignored.stderr)
            exported = subprocess.run(
                ["git", "check-attr", "export-ignore", "--", rel],
                cwd=repo,
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertEqual(exported.stdout.strip(), f"{rel}: export-ignore: unset")
