"""The documented demo entry point is a deterministic offline process."""

import json
from fractions import Fraction
import io
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from measurement import canonical

from . import demo
from .oracles import LANES, cases


ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN = {'transcript', 'journal', 'journal_id', 'path', 'nonce', 'digest',
             'record_hash', 'prompt', 'answer_key', 'measurement_id', 'run_id'}


def keys_in(value):
    if isinstance(value, dict):
        return set(value) | set().union(*(keys_in(v) for v in value.values()))
    if isinstance(value, list):
        return set().union(*(keys_in(v) for v in value))
    return set()


def copy_source(destination):
    shutil.copytree(ROOT, destination, ignore=shutil.ignore_patterns(
        '.git', '__pycache__', '.fixture-*'))


class DemoTests(unittest.TestCase):
    @staticmethod
    def _packet(kind, data, direct):
        if direct:
            return canonical({'tool': f'synthetic.{kind}',
                              'arguments': {'data': data}})
        return canonical({'data': data})

    def test_lookup_answers_are_unchanged_in_both_envelopes_and_fault_modes(self):
        # Derive expected answers from generated case data, independently of
        # the demo's retrieval sorting and recall lookup implementations.
        for split in ('development', 'confirmation'):
            for case in cases(split):
                if case.skill not in ('retrieval', 'recall'):
                    continue
                data = json.loads(case.data)
                if case.skill == 'retrieval':
                    note = max((row for row in data['notes']
                                if row['topic'] == data['topic']),
                               key=lambda row: row['revision'])
                    expected = {key: note[key] for key in ('source', 'value', 'revision')}
                else:
                    latest = {}
                    for key, value in data['stream']:
                        latest[key] = value
                    expected = [latest[key] for key in data['keys']]
                for lane, direct in zip(LANES, (True, False)):
                    packet = case.prompt(lane)
                    for faults in (False, True):
                        with self.subTest(split=split, skill=case.skill,
                                          variant=case.variant, direct=direct,
                                          faults=faults):
                            result = demo.scripted(packet, 0, faults=faults)
                            if (case.skill == 'recall' and not direct and faults
                                    and data['keys'][0] == 'south'):
                                self.assertIsNone(result['reply'])
                                continue
                            self.assertEqual(json.loads(result['reply']), {'answer': expected})

    def test_malformed_lookup_inputs_are_rejected_before_fault_injection(self):
        invalid = (
            ('recall', {'keys': ['alpha'], 'stream': []}),
            ('recall', {'keys': ['alpha'], 'stream': [['alpha']]}),
            ('recall', {'keys': ['missing'], 'stream': [['alpha', 1]]}),
            ('retrieval', {'topic': 'fern', 'notes': []}),
            ('retrieval', {'topic': 'fern', 'notes': [
                {'topic': 'fern', 'revision': True, 'source': 'secret-source', 'value': 1}]}),
            ('retrieval', {'topic': 'fern', 'notes': [
                {'topic': 'fern', 'revision': 1, 'source': 'one', 'value': 1,
                 'memo': 7}]}),
            ('retrieval', {'topic': 'fern', 'notes': [
                {'topic': 'fern', 'revision': 3, 'source': 'one', 'value': 1},
                {'topic': 'fern', 'revision': 3, 'source': 'two', 'value': 2}]}),
        )
        for kind, data in invalid:
            for direct in (True, False):
                for faults in (False, True):
                    packet = self._packet(kind, data, direct)
                    with self.subTest(kind=kind, direct=direct, faults=faults):
                        with self.assertRaises(ValueError) as raised:
                            demo.scripted(packet, 0, faults=faults)
                        self.assertEqual(str(raised.exception), 'invalid synthetic lookup input')

    def test_module_process_is_compact_clean_and_byte_deterministic(self):
        outputs = []
        with TemporaryDirectory() as scratch:
            for name in ('first', 'second'):
                source = Path(scratch, name)
                copy_source(source)
                result = subprocess.run(
                    [sys.executable, '-BEs', '-m', 'grading.demo'], cwd=source,
                    stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE, check=False)
                self.assertEqual(result.returncode, 0, result.stderr.decode(errors='replace'))
                self.assertEqual(result.stderr, b'')
                self.assertTrue(result.stdout.endswith(b'\n'))
                self.assertNotIn(b'\r', result.stdout)
                self.assertEqual(result.stdout.count(b'\n'), 1)
                body = result.stdout[:-1]
                report = json.loads(body)
                self.assertEqual(canonical(report), body)
                self.assertEqual(report['transport'], 'scripted_local')
                self.assertEqual(report['evidence'], 'simulated')
                self.assertIsNone(report['blind_model_selection'])
                self.assertIsNone(report['device_evidence'])
                self.assertEqual(report['live_measurements'],
                                 {'direct_tool': None, 'fresh_openclaw': None})
                self.assertIsNone(report['modalities']['native_support'])
                self.assertFalse(keys_in(report) & FORBIDDEN)
                for private_word in (b'transcript', b'journal', b'path', b'nonce'):
                    self.assertNotIn(private_word, body.lower())
                outputs.append(result.stdout)
        self.assertEqual(outputs[0], outputs[1])

    def test_documented_table_and_delta_match_emitted_lanes(self):
        with TemporaryDirectory() as scratch:
            source = Path(scratch, 'source')
            copy_source(source)
            result = subprocess.run([sys.executable, '-BEs', '-m', 'grading.demo'],
                                    cwd=source, stdin=subprocess.DEVNULL,
                                    stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                    check=False)
        self.assertEqual(result.returncode, 0, result.stderr.decode(errors='replace'))
        report = json.loads(result.stdout)
        direct, fresh = report['direct_tool'], report['fresh_openclaw']
        self.assertEqual((direct['verified_positive'], direct['cases']), (14, 16))
        self.assertEqual((direct['occupied_ns'], direct['vu_per_min_ratio']),
                         (16_000_000_000, [105, 2]))
        self.assertEqual((direct['correct_refusals'], direct['negative'],
                          direct['refusal_accuracy'], direct['unnecessary_refusals'],
                          direct['positive'], direct['unnecessary_refusal_rate'],
                          direct['false_actions'], direct['expired']),
                         (2, 2, [1, 1], 0, 14, [0, 1], 0, 0))
        self.assertEqual((fresh['verified_positive'], fresh['cases']), (9, 16))
        self.assertEqual((fresh['occupied_ns'], fresh['vu_per_min_ratio']),
                         (37_000_000_000, [540, 37]))
        self.assertEqual((fresh['correct_refusals'], fresh['negative'],
                          fresh['refusal_accuracy'], fresh['unnecessary_refusals'],
                          fresh['positive'], fresh['unnecessary_refusal_rate'],
                          fresh['false_actions'], fresh['expired']),
                         (1, 2, [1, 2], 1, 14, [1, 14], 3, 2))
        self.assertEqual(report['fresh_minus_direct_vu_per_min_ratio'], [-2805, 74])
        direct_rate = Fraction(direct['verified_positive'] * 60_000_000_000,
                               direct['occupied_ns'])
        fresh_rate = Fraction(fresh['verified_positive'] * 60_000_000_000,
                              fresh['occupied_ns'])
        self.assertEqual(direct_rate, Fraction(*direct['vu_per_min_ratio']))
        self.assertEqual(fresh_rate, Fraction(*fresh['vu_per_min_ratio']))
        self.assertEqual(fresh_rate - direct_rate,
                         Fraction(*report['fresh_minus_direct_vu_per_min_ratio']))
        self.assertEqual((direct['verdict'], fresh['verdict']), ('pass', 'fail'))
        self.assertEqual(fresh['expired_before_call'], 1)
        self.assertEqual(fresh['state_mismatches'], 1)

    def test_failure_after_journal_creation_cleans_owned_directory_and_stdout(self):
        created = []
        real_create = demo.Journal.create

        def capture_create(root, name):
            journal = real_create(root, name)
            created.append(Path(root))
            return journal

        with TemporaryDirectory() as owned:
            fixture_parent = Path(owned, 'grading')
            fixture_parent.mkdir()
            stdout = io.BytesIO()
            with patch.object(demo.Journal, 'create', side_effect=capture_create), \
                    patch.object(demo, 'exercise', side_effect=RuntimeError('controlled')):
                with patch.object(demo, '__file__', str(fixture_parent / 'demo.py')), \
                        patch.object(demo.sys, 'stdout') as stream:
                    stream.buffer = stdout
                    with self.assertRaisesRegex(RuntimeError, 'controlled'):
                        demo.main()
            self.assertEqual(stdout.getvalue(), b'')
            self.assertEqual(len(created), 1)
            self.assertEqual(created[0].parent, fixture_parent)
            self.assertFalse(created[0].exists())


if __name__ == '__main__':
    unittest.main()
