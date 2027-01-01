"""Offline verification tests for STRATA_UNKNOWN_TOKENS.md."""

from __future__ import annotations

import json
import pathlib
import re
import unittest

SKILL_DIR = pathlib.Path(__file__).resolve().parents[1] / "device-lab"
DOC_PATH = SKILL_DIR / "STRATA_UNKNOWN_TOKENS.md"


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate key: {key}")
        result[key] = value
    return result


def _section_json(text: str, heading: str) -> dict:
    marker = f"## {heading}"
    if marker not in text:
        raise AssertionError(f"missing section: {marker}")
    section = text.split(marker, 1)[1].split("\n## ", 1)[0]
    blocks = re.findall(r"```json\s*([\s\S]*?)\s*```", section)
    if len(blocks) != 1:
        raise AssertionError(f"expected 1 JSON block in {marker}, found {len(blocks)}")
    return json.loads(blocks[0], object_pairs_hook=_unique_object)


def _utf8_hex(text: str) -> list[str]:
    return [f"0x{byte:02X}" for byte in text.encode("utf-8")]


def _evaluate_policy(
    text: str,
    ordinary_vocab: dict[str, int],
    byte_vocab: dict[str, int],
    unknown_id: int,
    policy: str,
    present_bytes: set[str],
) -> dict:
    ids: list[int] = []
    missing_bytes: list[str] = []
    saw_oov = False

    for ch in text:
        if ch in ordinary_vocab:
            ids.append(ordinary_vocab[ch])
            continue
        saw_oov = True
        if policy == "complete_byte_fallback":
            for b in _utf8_hex(ch):
                if b not in present_bytes or b not in byte_vocab:
                    missing_bytes.append(b)
                else:
                    ids.append(byte_vocab[b])
        elif policy == "missing_continuation_byte":
            for b in _utf8_hex(ch):
                if b not in present_bytes or b not in byte_vocab:
                    missing_bytes.append(b)
                else:
                    ids.append(byte_vocab[b])
        elif policy == "unknown_id_replacement":
            ids.append(unknown_id)
        elif policy == "silent_omission":
            continue
        elif policy == "explicit_rejection":
            return {"status": "rejected", "ids": None, "token_count": None}
        else:
            raise AssertionError(f"unknown policy: {policy}")

    if missing_bytes:
        return {
            "status": "hold_incomplete_byte_fallback",
            "ids": None,
            "token_count": None,
            "missing_bytes": missing_bytes,
        }
    if saw_oov and policy in {"unknown_id_replacement", "silent_omission"}:
        return {"status": "ok_with_loss", "ids": ids, "token_count": len(ids)}
    return {"status": "ok", "ids": ids, "token_count": len(ids)}


def _fit_decision(case: dict, limit_tokens: int) -> str:
    if case["policy_evidence"] is None:
        return "hold"
    prompt_tokens = case["baseline_prompt_tokens"] + (
        case["oov_two_byte_chars"] * case["extra_tokens_per_oov"]
    )
    total = prompt_tokens + case["output_allowance_tokens"]
    return "fit" if total <= limit_tokens else "reject_overlong"


class StrataUnknownTokensTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.doc = DOC_PATH.read_text(encoding="utf-8")

    def test_synthetic_inventories_keep_support_and_memory_unknown(self):
        data = _section_json(self.doc, "Synthetic inventory profiles")
        inventories = {item["name"]: item for item in data["inventories"]}
        self.assertEqual(set(inventories), {"x86_64", "aarch64"})

        x86 = inventories["x86_64"]
        self.assertEqual(x86["provisional_target"], "x86_64")
        self.assertEqual(x86["provisional_status"], "investigate")
        self.assertIsNone(x86["memory"]["effective_available_bytes"])
        self.assertEqual(x86["gpu"]["backend_status"], "not_checked")
        self.assertEqual(x86["build_support"], "unknown")
        self.assertEqual(x86["tokenizer_policy_evidence"], "unknown")
        self.assertEqual(x86["memory_fit_8k"], "hold")

        arm = inventories["aarch64"]
        self.assertEqual(arm["provisional_target"], "aarch64")
        self.assertEqual(arm["provisional_status"], "research")
        self.assertIsNone(arm["memory"]["total_bytes"])
        self.assertIsNone(arm["memory"]["available_bytes"])
        self.assertIsNone(arm["memory"]["effective_available_bytes"])
        self.assertEqual(arm["memory"]["cgroup_status"], "unknown")
        self.assertEqual(arm["gpu"]["pci"]["counts"]["intel"], 1)
        self.assertEqual(arm["gpu"]["drm"]["counts"]["intel"], 1)
        self.assertEqual(arm["gpu"]["backend_status"], "not_checked")
        self.assertEqual(arm["build_support"], "unknown")
        self.assertEqual(arm["tokenizer_policy_evidence"], "unknown")
        self.assertEqual(arm["memory_fit_8k"], "hold")

    def test_samples_have_expected_utf8_and_shared_leading_byte(self):
        tok = _section_json(self.doc, "Tiny invented tokenizer")
        samples = {item["label"]: item for item in tok["samples"]}
        self.assertEqual(
            set(samples),
            {"ordinary_ascii", "oov_e_acute", "oov_o_diaeresis"},
        )

        for sample in samples.values():
            derived_hex = _utf8_hex(sample["text"])
            self.assertEqual(sample["utf8_hex"], derived_hex)
            is_ascii = all(ord(ch) < 128 for ch in sample["text"])
            self.assertEqual(sample["ascii_only"], is_ascii)
            derived_oov = [ch for ch in sample["text"] if ch not in tok["ordinary_vocab"]]
            self.assertEqual(sample["oov_chars"], derived_oov)

        e_bytes = samples["oov_e_acute"]["utf8_hex"][-2:]
        o_bytes = samples["oov_o_diaeresis"]["utf8_hex"][-2:]
        self.assertNotEqual(samples["oov_e_acute"]["text"], samples["oov_o_diaeresis"]["text"])
        self.assertEqual(e_bytes[0], o_bytes[0])
        self.assertEqual(e_bytes[0], "0xC3")
        self.assertNotEqual(e_bytes[1], o_bytes[1])

    def test_policies_match_independent_derivation(self):
        tok = _section_json(self.doc, "Tiny invented tokenizer")
        comp = _section_json(self.doc, "Policy comparison")
        samples = {item["label"]: item for item in tok["samples"]}
        policies = comp["policies"]

        expected_policies = {
            "complete_byte_fallback",
            "missing_continuation_byte",
            "unknown_id_replacement",
            "silent_omission",
            "explicit_rejection",
        }
        self.assertEqual(set(policies), expected_policies)

        ascii_results = []
        for policy_name, spec in policies.items():
            present = set(spec["present_bytes"])
            for label, sample in samples.items():
                derived = _evaluate_policy(
                    text=sample["text"],
                    ordinary_vocab=tok["ordinary_vocab"],
                    byte_vocab=tok["byte_vocab"],
                    unknown_id=tok["unknown_id"],
                    policy=policy_name,
                    present_bytes=present,
                )
                with self.subTest(policy=policy_name, sample=label):
                    self.assertEqual(spec["results"][label], derived)
            ascii_results.append(spec["results"]["ordinary_ascii"])

        # Every policy passes identically on the ASCII-only sample.
        self.assertEqual(
            len({(r["status"], tuple(r["ids"]), r["token_count"]) for r in ascii_results}),
            1,
        )

        # Complete byte fallback keeps distinct OOV prompts distinct, but changes count.
        cbf = policies["complete_byte_fallback"]["results"]
        self.assertNotEqual(cbf["oov_e_acute"]["ids"], cbf["oov_o_diaeresis"]["ids"])
        self.assertGreater(cbf["oov_e_acute"]["token_count"], cbf["ordinary_ascii"]["token_count"])

        # Replacement and omission collide both distinct OOV prompts.
        for lossy in ("unknown_id_replacement", "silent_omission"):
            res = policies[lossy]["results"]
            self.assertEqual(res["oov_e_acute"]["ids"], res["oov_o_diaeresis"]["ids"])
            self.assertFalse(policies[lossy]["preserves_prompt_identity"])

        # Replacement hides the issue behind the same token count; omission shrinks it.
        self.assertEqual(
            policies["unknown_id_replacement"]["results"]["oov_e_acute"]["token_count"],
            policies["unknown_id_replacement"]["results"]["ordinary_ascii"]["token_count"],
        )
        self.assertLess(
            policies["silent_omission"]["results"]["oov_e_acute"]["token_count"],
            policies["silent_omission"]["results"]["ordinary_ascii"]["token_count"],
        )

        # Missing continuation byte holds instead of truncating to shared leading byte.
        mcb = policies["missing_continuation_byte"]["results"]
        self.assertEqual(mcb["oov_e_acute"]["status"], "hold_incomplete_byte_fallback")
        self.assertEqual(mcb["oov_o_diaeresis"]["status"], "hold_incomplete_byte_fallback")
        self.assertIsNone(mcb["oov_e_acute"]["ids"])
        self.assertIsNone(mcb["oov_o_diaeresis"]["ids"])

        # Explicit rejection refuses both OOV prompts with no substitute IDs.
        rej = policies["explicit_rejection"]["results"]
        self.assertEqual(rej["oov_e_acute"]["status"], "rejected")
        self.assertEqual(rej["oov_o_diaeresis"]["status"], "rejected")
        self.assertIsNone(rej["oov_e_acute"]["ids"])
        self.assertIsNone(rej["oov_o_diaeresis"]["ids"])

    def test_near_limit_fit_and_unavailable_policy_hold(self):
        fit = _section_json(self.doc, "Near-limit context fit including output allowance")
        limit = fit["context_limit_tokens"]
        self.assertEqual(limit, 8192)

        cases = fit["cases"]
        self.assertEqual(
            set(cases),
            {
                "ascii_baseline",
                "oov_byte_fallback_exact_fit",
                "oov_byte_fallback_overflow",
                "policy_unavailable",
            },
        )

        for name, case in cases.items():
            with self.subTest(case=name):
                self.assertEqual(case["decision"], _fit_decision(case, limit))
                if case["policy_evidence"] is None:
                    self.assertIsNone(case["extra_tokens_per_oov"])
                    self.assertIsNone(case["actual_prompt_tokens"])
                    self.assertIsNone(case["total_required_tokens"])
                    self.assertIsNone(case["margin_tokens"])
                    self.assertEqual(case["decision"], "hold")
                else:
                    expected_prompt = (
                        case["baseline_prompt_tokens"]
                        + case["oov_two_byte_chars"] * case["extra_tokens_per_oov"]
                    )
                    expected_total = expected_prompt + case["output_allowance_tokens"]
                    self.assertEqual(case["actual_prompt_tokens"], expected_prompt)
                    self.assertEqual(case["total_required_tokens"], expected_total)
                    self.assertEqual(case["margin_tokens"], limit - expected_total)

        self.assertEqual(cases["ascii_baseline"]["decision"], "fit")
        self.assertEqual(cases["oov_byte_fallback_exact_fit"]["decision"], "fit")
        self.assertEqual(cases["oov_byte_fallback_overflow"]["decision"], "reject_overlong")
        self.assertEqual(cases["oov_byte_fallback_overflow"]["margin_tokens"], -2)
        self.assertEqual(cases["policy_unavailable"]["decision"], "hold")

    def test_placeholders_only_no_secrets_or_real_paths(self):
        self.assertIn("<synthetic-tokenizer-u1>", self.doc)
        self.assertNotIn("/home/", self.doc)
        self.assertNotIn("/Users/", self.doc)
        self.assertNotRegex(self.doc, r"(?i)https?://")


if __name__ == "__main__":
    unittest.main()
