"""JSON encoding and dual byte-limit tests for the offline inference CLI.

All packets, markers and generated payloads in this file are synthetic.
"""
import json
from pathlib import Path
import subprocess
import sys
import unittest

from measurement import canonical, digest
from measurement.inference import LIMIT, VERDICT, verify
from measurement.tests.support import Synthetic
from measurement.tests.test_inference import fixture


MARKER = b'PRIVATE-MARKER-json-encoding-9f31'


def _cli_argv():
    root = Path(__file__).resolve().parents[2]
    return [
        sys.executable,
        '-IB',
        '-c',
        'import sys,runpy; sys.path.insert(0,sys.argv[1]); del sys.argv[1]; '
        'runpy.run_module("measurement.inference",run_name="__main__",alter_sys=True)',
        str(root),
    ]


def _reverse_keys(value):
    if isinstance(value, dict):
        return {k: _reverse_keys(value[k]) for k in reversed(list(value))}
    if isinstance(value, list):
        return [_reverse_keys(item) for item in value]
    return value


def _escape_ascii_string(text):
    return '"' + ''.join(f'\\u{ord(ch):04x}' if ord(ch) < 128 else ch for ch in text) + '"'


def _encode_json(value, *, escape_keys=False, escape_digests=False, indent=None, parent_key=None):
    if isinstance(value, dict):
        items = list(value.items())
        if not items:
            return '{}'
        parts = []
        sep = ':\n' if indent else ':'
        if indent:
            next_indent = indent + '  '
            for k, v in items:
                key_text = _escape_ascii_string(k) if escape_keys else json.dumps(k, ensure_ascii=True)
                val_text = _encode_json(
                    v, escape_keys=escape_keys, escape_digests=escape_digests,
                    indent=next_indent, parent_key=k,
                )
                parts.append(f'{next_indent}{key_text}: {val_text}')
            return '{\n' + ',\n'.join(parts) + '\n' + indent + '}'
        for k, v in items:
            key_text = _escape_ascii_string(k) if escape_keys else json.dumps(k, ensure_ascii=True)
            val_text = _encode_json(
                v, escape_keys=escape_keys, escape_digests=escape_digests,
                indent=None, parent_key=k,
            )
            parts.append(f'{key_text}{sep}{val_text}')
        return '{' + ','.join(parts) + '}'
    if isinstance(value, list):
        if not value:
            return '[]'
        if indent:
            next_indent = indent + '  '
            parts = [
                f'{next_indent}' + _encode_json(
                    item, escape_keys=escape_keys, escape_digests=escape_digests,
                    indent=next_indent, parent_key=parent_key,
                )
                for item in value
            ]
            return '[\n' + ',\n'.join(parts) + '\n' + indent + ']'
        return '[' + ','.join(
            _encode_json(
                item, escape_keys=escape_keys, escape_digests=escape_digests,
                indent=None, parent_key=parent_key,
            )
            for item in value
        ) + ']'
    if isinstance(value, str) and escape_digests and parent_key and parent_key.endswith('_sha256'):
        return _escape_ascii_string(value)
    return json.dumps(value, ensure_ascii=False)


def _pad_to_canonical_size(target_canonical_bytes, *, char='\u00e9'):
    """Build an invalid-shape JSON object with exact canonical ASCII length."""
    marker_text = MARKER.decode('ascii')
    base = {'private': marker_text, 'pad': ''}
    overhead = len(canonical(base))
    char_canonical_len = len(json.dumps(char, ensure_ascii=True).encode('ascii')) - 2
    remaining = target_canonical_bytes - overhead
    if remaining < 0:
        raise ValueError('target smaller than base object')
    count, extra_ascii = divmod(remaining, char_canonical_len)
    payload = {'private': marker_text, 'pad': (char * count) + ('a' * extra_ascii)}
    raw = json.dumps(payload, ensure_ascii=False, separators=(',', ':')).encode('utf-8')
    wire = canonical(payload)
    if len(wire) != target_canonical_bytes:
        raise AssertionError(f'expected canonical length {target_canonical_bytes}, got {len(wire)}')
    return raw, wire


class InferenceJsonEncodingTests(Synthetic):
    def _run_cli(self, payload, *, expected_code, expected_body, markers=(MARKER,)):
        child = subprocess.run(
            _cli_argv(),
            input=payload,
            cwd=self.area,
            capture_output=True,
            timeout=15,
        )
        self.assertEqual(child.returncode, expected_code)
        self.assertEqual(child.stderr, b'')
        self.assertTrue(child.stdout.endswith(b'\n'))
        self.assertEqual(child.stdout.count(b'\n'), 1)
        self.assertEqual(child.stdout, expected_body + b'\n')
        for marker in markers:
            self.assertNotIn(marker, child.stdout)
            self.assertNotIn(marker, child.stderr)
        self.assertEqual(list(self.area.iterdir()), [])
        return child

    def test_equivalent_utf8_encodings_match_canonical_verdict_and_baseline_seal(self):
        packet = fixture()
        reordered = _reverse_keys(packet)
        expected_verdict = verify(packet)
        expected_body = canonical(expected_verdict)
        expected_seal = digest(packet['baseline'])

        variants = [
            ('reordered members', _encode_json(reordered).encode('utf-8')),
            (
                'reordered with escaped ASCII keys',
                _encode_json(reordered, escape_keys=True).encode('utf-8'),
            ),
            (
                'reordered with escaped digest strings',
                _encode_json(reordered, escape_digests=True).encode('utf-8'),
            ),
            (
                'reordered with escaped keys, escaped digests, and whitespace',
                (
                    ' \t'
                    + _encode_json(
                        reordered, escape_keys=True, escape_digests=True, indent=''
                    )
                    + '\n'
                ).encode('utf-8'),
            ),
        ]

        for label, raw in variants:
            with self.subTest(variant=label):
                self.assertLessEqual(len(raw), LIMIT)
                decoded = json.loads(raw.decode('utf-8'))
                self.assertEqual(decoded, packet)
                self.assertEqual(digest(decoded['baseline']), expected_seal)
                self.assertEqual(decoded['candidate']['baseline_sha256'], expected_seal)
                self._run_cli(
                    raw,
                    expected_code=0,
                    expected_body=expected_body,
                    markers=(
                        expected_seal.encode('ascii'),
                        packet['capability']['machine_sha256'].encode('ascii'),
                    ),
                )

    def test_literal_and_escaped_duplicate_member_in_nested_sample_rejected(self):
        raw = canonical(fixture())
        needle = b'"latency_ns":250000000'
        self.assertEqual(raw.count(needle), 2)
        expected_error = canonical({'schema': VERDICT, 'error': 'duplicate_key'})

        cases = [
            (
                'literal then escaped with matching value',
                raw.replace(
                    needle,
                    b'"latency_ns":250000000,"\\u006catency_ns":250000000',
                    1,
                ),
            ),
            (
                'escaped then literal with matching value',
                raw.replace(
                    needle,
                    b'"\\u006catency_ns":250000000,"latency_ns":250000000',
                    1,
                ),
            ),
            (
                'literal then escaped with matching value and private marker sibling',
                raw.replace(
                    needle,
                    b'"latency_ns":250000000,"\\u006catency_ns":250000000,'
                    b'"private":"' + MARKER + b'"',
                    1,
                ),
            ),
        ]

        for label, payload in cases:
            with self.subTest(case=label):
                self.assertLessEqual(len(payload), LIMIT)
                self._run_cli(payload, expected_code=2, expected_body=expected_error)

    def test_oversized_raw_input_compacting_below_limit_rejected(self):
        packet = fixture()
        compact = canonical(packet)
        self.assertLess(len(compact), LIMIT)
        expected_verdict = canonical(verify(packet))
        expected_too_large = canonical({'schema': VERDICT, 'error': 'packet_too_large'})

        exact_limit = compact + b' ' * (LIMIT - len(compact))
        self.assertEqual(len(exact_limit), LIMIT)
        self._run_cli(exact_limit, expected_code=0, expected_body=expected_verdict)

        trailing_over = compact + b' ' * (LIMIT + 1 - len(compact))
        leading_over = (b' \n' * ((LIMIT + 1 - len(compact)) // 2)) + compact
        if len(leading_over) < LIMIT + 1:
            leading_over += b' ' * (LIMIT + 1 - len(leading_over))
        marker_obj = {'private': MARKER.decode('ascii')}
        marker_compact = canonical(marker_obj)
        marker_over = marker_compact + b' ' * (LIMIT + 1 - len(marker_compact))

        for label, payload in [
            ('trailing whitespace over LIMIT', trailing_over),
            ('leading whitespace over LIMIT', leading_over),
            ('private marker object padded over LIMIT', marker_over),
        ]:
            with self.subTest(case=label):
                self.assertEqual(len(payload), LIMIT + 1)
                self.assertLess(len(canonical(json.loads(payload.decode('utf-8')))), LIMIT)
                self._run_cli(payload, expected_code=2, expected_body=expected_too_large)

    def test_raw_utf8_within_limit_exceeding_canonical_ascii_limit_before_field_validation(self):
        expected_invalid_fields = canonical({'schema': VERDICT, 'error': 'invalid_fields'})
        expected_too_large = canonical({'schema': VERDICT, 'error': 'packet_too_large'})

        raw_at, wire_at = _pad_to_canonical_size(LIMIT, char='\u00e9')
        self.assertLess(len(raw_at), LIMIT)
        self.assertEqual(len(wire_at), LIMIT)
        self._run_cli(raw_at, expected_code=2, expected_body=expected_invalid_fields)

        raw_over_one, wire_over_one = _pad_to_canonical_size(LIMIT + 1, char='\u00e9')
        self.assertLess(len(raw_over_one), LIMIT)
        self.assertEqual(len(wire_over_one), LIMIT + 1)
        self._run_cli(raw_over_one, expected_code=2, expected_body=expected_too_large)

        raw_astral, wire_astral = _pad_to_canonical_size(LIMIT + 20, char='\U0001f600')
        self.assertLess(len(raw_astral), LIMIT)
        self.assertGreater(len(wire_astral), LIMIT)
        self._run_cli(raw_astral, expected_code=2, expected_body=expected_too_large)


if __name__ == '__main__':
    unittest.main()
