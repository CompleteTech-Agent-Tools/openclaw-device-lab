"""Wire encoding and duplicate-member rejection checks for baseline retrieval records."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys
import tracemalloc
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'device-lab' / 'scripts'))
import bench
import core
import protocol
import retrieval


def reverse_members(value):
    if type(value) is dict:
        return {k: reverse_members(v) for k, v in reversed(list(value.items()))}
    if type(value) is list:
        return [reverse_members(item) for item in value]
    return value


def escape_first_ascii(text):
    return f'\\u{ord(text[0]):04x}{text[1:]}'


def escape_last_ascii(text):
    return f'{text[:-1]}\\u{ord(text[-1]):04x}'


def replace_once(raw_text, target, replacement):
    count = raw_text.count(target)
    if count != 1:
        raise AssertionError(f'expected exactly 1 occurrence of {target!r}, found {count}')
    return raw_text.replace(target, replacement, 1)


def duplicate_key_pairs(raw_bytes):
    found = []

    def hook(items):
        seen = {}
        for key, _ in items:
            seen[key] = seen.get(key, 0) + 1
        dups = {k: v for k, v in seen.items() if v > 1}
        if dups:
            found.append(dups)
        return dict(items)

    json.loads(raw_bytes.decode('ascii'), object_pairs_hook=hook)
    return found


class RetrievalBaselineEncodingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        state = bench.initial_state()
        cls.record = bench.experiment('scan', BytesIO(b''), state)
        cls.raw = protocol.seal(cls.record)
        cls.raw_text = cls.raw.decode('ascii')
        cls.packet = json.loads(cls.raw_text)
        cls.record_digest = core.digest(cls.record)
        cls.baseline_sha = sha256(cls.raw).hexdigest()

    def assert_same_semantics(self, raw_bytes):
        self.assertLessEqual(len(raw_bytes), protocol.LIMITS['max_wire_bytes'])
        parsed = json.loads(raw_bytes.decode('ascii'))
        self.assertEqual(parsed, self.packet)
        self.assertTrue(protocol.exact(parsed['record'], self.record))
        self.assertEqual(parsed['record_sha256'], self.record_digest)
        self.assertEqual(core.digest(parsed['record']), self.record_digest)
        self.assertEqual(protocol.seal(parsed['record']), self.raw)

    def assert_rejected_before_entry(self, raw_bytes, expected_reason, expected_cause=None):
        self.assert_same_semantics(raw_bytes)
        with self.assertRaises(core.Invalid) as err:
            protocol.open_wire(raw_bytes)
        self.assertEqual(str(err.exception), expected_reason)
        if expected_cause is None:
            self.assertIsNone(err.exception.__cause__)
        else:
            self.assertIsInstance(err.exception.__cause__, core.Invalid)
            self.assertEqual(str(err.exception.__cause__), expected_cause)

        for plan in ('cached', 'index'):
            with self.subTest(plan=plan):
                state = bench.initial_state()
                with (
                    patch.object(protocol, 'validate_baseline',
                                 side_effect=AssertionError('validate_baseline entered')),
                    patch.object(bench, 'Control',
                                 side_effect=AssertionError('control entered')),
                    patch.object(retrieval.Cached, '__init__',
                                 side_effect=AssertionError('cached constructed')),
                    patch.object(retrieval.Index, '__init__',
                                 side_effect=AssertionError('index constructed')),
                ):
                    with self.assertRaises(core.Invalid) as run_err:
                        bench.experiment(plan, BytesIO(raw_bytes), state)
                self.assertEqual(str(run_err.exception), expected_reason)
                if expected_cause is None:
                    self.assertIsNone(run_err.exception.__cause__)
                else:
                    self.assertIsInstance(run_err.exception.__cause__, core.Invalid)
                    self.assertEqual(str(run_err.exception.__cause__), expected_cause)
                self.assertEqual(state['action'], 'none')
                self.assertEqual(state['restoration'], {
                    'status': 'not_activated',
                    'entry_sha256': None,
                    'readback_sha256': None,
                })
                self.assertEqual(state['cleanup'], 'released_no_persistence')
                self.assertFalse(tracemalloc.is_tracing())

    def test_valid_control_commits_exact_line_including_lf(self):
        self.assertTrue(self.raw.endswith(b'\n'))
        self.assertFalse(self.raw.endswith(b'\r\n'))
        self.assertEqual(protocol.open_wire(self.raw), self.record)
        self.assertEqual(protocol.seal(self.record), self.raw)
        without_lf_sha = sha256(self.raw[:-1]).hexdigest()
        crlf_sha = sha256(self.raw[:-1] + b'\r\n').hexdigest()
        self.assertNotEqual(self.baseline_sha, without_lf_sha)
        self.assertNotEqual(self.baseline_sha, crlf_sha)

        for plan in ('cached', 'index'):
            with self.subTest(plan=plan):
                state = bench.initial_state()
                comparison = bench.experiment(plan, BytesIO(self.raw), state)
                self.assertEqual(comparison['kind'], 'comparison')
                self.assertEqual(comparison['before']['binding']['treatment'], plan)
                self.assertEqual(comparison['before']['binding']['baseline_sha256'], self.baseline_sha)
                self.assertNotEqual(comparison['before']['binding']['baseline_sha256'], without_lf_sha)
                self.assertNotEqual(comparison['before']['binding']['baseline_sha256'], crlf_sha)
                self.assertEqual(comparison['action'], f'local_{plan}')
                self.assertEqual(comparison['restoration']['status'], 'match')
                self.assertEqual(comparison['authority'], 'none')
                self.assertEqual(comparison['confirmation'], 'not_verified')
                self.assertFalse(tracemalloc.is_tracing())
                self.assertEqual(protocol.open_wire(protocol.seal(comparison)), comparison)

    def test_non_canonical_wire_representations_rejected_before_entry(self):
        reordered = (json.dumps(reverse_members(self.packet), separators=(',', ':'),
                                ensure_ascii=True, allow_nan=False) + '\n').encode('ascii')

        binding_val = self.record['before']['binding']['treatment']
        escaped_key_text = replace_once(
            self.raw_text,
            f'"treatment":"{binding_val}"',
            f'"{escape_first_ascii("treatment")}":"{binding_val}"',
        ).encode('ascii')

        escaped_value_text = replace_once(
            self.raw_text,
            '"action":"local_scan"',
            f'"action":"{escape_last_ascii("local_scan")}"',
        ).encode('ascii')

        whitespace = (json.dumps(self.packet, sort_keys=True, separators=(', ', ': '),
                                 ensure_ascii=True, allow_nan=False) + '\n').encode('ascii')

        crlf = self.raw[:-1] + b'\r\n'

        combined_text = json.dumps(reverse_members(self.packet), separators=(', ', ': '),
                                   ensure_ascii=True, allow_nan=False)
        combined_text = replace_once(
            combined_text,
            f'"treatment": "{binding_val}"',
            f'"{escape_first_ascii("treatment")}": "{escape_last_ascii(binding_val)}"',
        )
        combined = (combined_text + '\r\n').encode('ascii')

        variants = {
            'reordered_nested_members': reordered,
            'escaped_ascii_key': escaped_key_text,
            'escaped_ascii_value': escaped_value_text,
            'alternate_whitespace': whitespace,
            'crlf': crlf,
            'combined': combined,
        }
        for name, variant in variants.items():
            with self.subTest(variant=name):
                self.assertNotEqual(variant, self.raw)
                self.assertNotEqual(sha256(variant).hexdigest(), self.baseline_sha)
                self.assert_rejected_before_entry(variant, 'baseline_seal_or_encoding')

    def test_deep_duplicate_members_rejected_before_entry(self):
        sample = self.record['after']['result']['samples'][0]
        binding = self.record['before']['binding']
        grading = self.record['grading']

        sample_target = json.dumps(sample, sort_keys=True, separators=(',', ':'), ensure_ascii=True)
        binding_target = json.dumps(binding, sort_keys=True, separators=(',', ':'), ensure_ascii=True)
        grading_target = json.dumps(grading, sort_keys=True, separators=(',', ':'), ensure_ascii=True)

        cases = [
            (
                'sample_literal',
                sample_target,
                'latency_ns',
                f'"latency_ns":{sample["latency_ns"]}',
            ),
            (
                'sample_escaped_key',
                sample_target,
                'latency_ns',
                f'"{escape_first_ascii("latency_ns")}":{sample["latency_ns"]}',
            ),
            (
                'binding_literal',
                binding_target,
                'treatment',
                f'"treatment":"{binding["treatment"]}"',
            ),
            (
                'binding_escaped_key_and_value',
                binding_target,
                'treatment',
                f'"{escape_first_ascii("treatment")}":"{escape_last_ascii(binding["treatment"])}"',
            ),
            (
                'grade_literal',
                grading_target,
                'verified_positive',
                f'"verified_positive":{grading["verified_positive"]}',
            ),
            (
                'grade_escaped_key',
                grading_target,
                'verified_positive',
                f'"{escape_first_ascii("verified_positive")}":{grading["verified_positive"]}',
            ),
        ]

        for name, target_obj, dup_key, dup_member in cases:
            with self.subTest(case=name):
                mutated_obj = f'{target_obj[:-1]},{dup_member}}}'
                variant = replace_once(self.raw_text, target_obj, mutated_obj).encode('ascii')
                self.assertEqual(duplicate_key_pairs(variant), [{dup_key: 2}])
                self.assert_rejected_before_entry(
                    variant, 'invalid_baseline_json', expected_cause='duplicate_member',
                )


if __name__ == '__main__':
    unittest.main()
