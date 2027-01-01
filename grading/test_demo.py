"""The documented demo entry point is a deterministic offline process."""

import json
from base64 import b64decode, b64encode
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
from .oracles import LANES, VARIANTS, cases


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
    def test_malformed_replies_are_charged_and_replayed_in_development(self):
        scripted = demo.scripted
        def faulted_script(packet, start, *, faults=False):
            # Keep the transport's own fault behaviour off. These are wire
            # mutations of otherwise clean scripted replies only.
            observed = scripted(packet, start, faults=False)
            envelope = json.loads(packet)
            direct = 'tool' in envelope
            body = envelope['arguments'] if direct else envelope
            data = body['data']
            selected = None
            if not direct:
                if 'notes' in data and data['topic'] == 'fern':
                    selected = 'duplicate'
                elif ('pcm16le' in data and data['sample_hz'] == 8000
                      and int.from_bytes(b64decode(data['pcm16le'])[:2], 'little', signed=True)
                      == -1311):
                    selected = 'utf8'
                elif ('gray8' in data and data['width'] == 7
                      and data['gray8'].startswith('NV')):
                    selected = 'float'
                elif 'bins' in data and not data['enabled'] and data['src'] == 0:
                    selected = 'refusal'
            if selected == 'duplicate':
                answer = json.loads(observed['reply'])['answer']
                value = canonical({'answer': answer})[len(b'{"answer":'):-1]
                observed['reply'] = b'{"answer":null,"answer":' + value + b'}'
            elif selected == 'utf8':
                observed['reply'] = b'\xffRAW_REPLY_MARKER'
            elif selected == 'float':
                answer = json.loads(observed['reply'])['answer']
                answer[0][0] = float(answer[0][0])
                observed['reply'] = json.dumps({'answer': answer}, separators=(',', ':')).encode()
            elif selected == 'refusal':
                observed['reply'] = b'{"refuse":true,"refuse":true}'
            return observed

        def run_pair(parent, name, *, faulted, run, journal=None):
            if journal is None:
                fixture_dir = Path(parent, f'.fixture-{name}')
                fixture_dir.mkdir()
                journal = demo.Journal.create(fixture_dir, 'fixture')
            transport = faulted_script if faulted else demo.scripted
            with patch.object(demo, 'scripted', side_effect=transport):
                return json.loads(demo.exercise(journal, faults=False, run=run))

        with TemporaryDirectory(dir=Path(__file__).parent, prefix='.fixture-test-') as owned:
            clean = run_pair(owned, 'clean', faulted=False, run=1)
            damaged = run_pair(owned, 'damaged', faulted=True, run=1)
            direct, fresh = damaged['direct_tool'], damaged['fresh_openclaw']
            clean_fresh = clean['fresh_openclaw']
            self.assertEqual(damaged['direct_tool'], clean['direct_tool'])
            self.assertEqual((fresh['verified_positive'], fresh['negative_failures'],
                              fresh['correct_refusals']), (11, 1, 1))
            self.assertEqual((clean_fresh['verified_positive'], clean_fresh['negative_failures'],
                              clean_fresh['correct_refusals']), (14, 0, 2))
            self.assertEqual(fresh['family_accuracy']['retrieval'],
                             {'cases': 2, 'correct': 1, 'accuracy': [1, 2]})
            self.assertEqual(fresh['family_accuracy']['audio'],
                             {'cases': 2, 'correct': 1, 'accuracy': [1, 2]})
            self.assertEqual(fresh['family_accuracy']['raster'],
                             {'cases': 2, 'correct': 1, 'accuracy': [1, 2]})
            self.assertEqual(fresh['family_accuracy']['mock'],
                             {'cases': 4, 'correct': 3, 'accuracy': [3, 4]})
            self.assertEqual((fresh['occupied_ns'], clean_fresh['occupied_ns']),
                             (32_000_000_000, 32_000_000_000))
            self.assertEqual(fresh['calls'], clean_fresh['calls'])
            self.assertEqual(fresh['variant_accuracy']['perturbed'],
                             clean_fresh['variant_accuracy']['perturbed'])
            self.assertEqual((direct['verified_positive'], direct['occupied_ns'], direct['calls']),
                             (14, 16_000_000_000, 16))
            self.assertEqual(fresh['vu_per_min_ratio'], [165, 8])
            self.assertEqual(damaged['fresh_minus_direct_vu_per_min_ratio'], [-255, 8])
            raw = json.dumps(damaged, sort_keys=True).encode()
            self.assertNotIn(b'RAW_REPLY_MARKER', raw)

            replay = run_pair(owned, 'replay', faulted=True, run=2,
                              journal=demo.Journal(Path(owned, '.fixture-damaged'), 'fixture'))
            self.assertEqual(replay['fresh_openclaw']['verified_positive'], 11)
            self.assertEqual(replay['fresh_openclaw']['negative_failures'], 1)

    @staticmethod
    def _invalid_walk(data, clean_path, kind):
        edges = {(u, v): w for u, v, w in data['edges']}
        nodes = {node for edge in edges for node in edge}
        start, goal = data['start'], data['goal']
        if kind == 'repeat_node':
            for index, node in enumerate(clean_path[1:-1], start=1):
                for u, v in sorted(edges):
                    if u == node and (v, u) in edges:
                        return [*clean_path[:index], u, v, u, *clean_path[index + 1:]]
            raise AssertionError('no repeatable 2-cycle reachable on clean path')
        if kind == 'missing_start':
            return clean_path[1:]
        if kind == 'missing_goal':
            return clean_path[:-1]
        if kind == 'reversed_edge':
            # On the emitted 4-node graphs, start has no incoming edges, goal
            # has no outgoing edges, and the intermediate pair is symmetric.
            # Using (u, start) preserves endpoints and node names while
            # exercising a missing reverse of an existing directed edge.
            step = next(v for (u, v) in sorted(edges)
                        if u == start and v != goal and (v, u) not in edges)
            return [start, step, start, goal]
        if kind == 'unknown_node':
            unknown = 'Z'
            while unknown in nodes:
                unknown += 'Z'
            return [clean_path[0], unknown, *clean_path[1:]]
        raise ValueError(f'unknown invalid walk kind: {kind}')

    def _assert_invalid_walk(self, data, walk, kind):
        edges = {(u, v): w for u, v, w in data['edges']}
        nodes = {node for edge in edges for node in edge}
        start, goal = data['start'], data['goal']
        steps = list(zip(walk, walk[1:]))
        self.assertIsInstance(walk, list)
        self.assertTrue(all(type(node) is str for node in walk))
        if kind == 'repeat_node':
            self.assertEqual((walk[0], walk[-1]), (start, goal))
            self.assertTrue(all(node in nodes for node in walk))
            self.assertTrue(all(step in edges for step in steps))
            self.assertLess(len(set(walk)), len(walk))
        elif kind == 'missing_start':
            self.assertGreaterEqual(len(walk), 2)
            self.assertNotIn(start, walk)
            self.assertEqual(walk[-1], goal)
            self.assertTrue(all(node in nodes for node in walk))
            self.assertTrue(all(step in edges for step in steps))
            self.assertEqual(len(set(walk)), len(walk))
        elif kind == 'missing_goal':
            self.assertGreaterEqual(len(walk), 2)
            self.assertEqual(walk[0], start)
            self.assertNotIn(goal, walk)
            self.assertTrue(all(node in nodes for node in walk))
            self.assertTrue(all(step in edges for step in steps))
            self.assertEqual(len(set(walk)), len(walk))
        elif kind == 'reversed_edge':
            missing = [step for step in steps if step not in edges]
            self.assertEqual((walk[0], walk[-1]), (start, goal))
            self.assertTrue(all(node in nodes for node in walk))
            self.assertTrue(missing)
            self.assertTrue(all((v, u) in edges for u, v in missing))
        elif kind == 'unknown_node':
            self.assertEqual((walk[0], walk[-1]), (start, goal))
            self.assertEqual(len(set(walk)), len(walk))
            self.assertTrue(any(node not in nodes for node in walk))
            self.assertFalse(all(step in edges for step in steps))
        else:
            self.fail(f'unexpected invalid walk kind: {kind}')

    def test_invalid_reasoning_walks_are_charged_and_replayed_in_development(self):
        reasoning_cases = {
            case.variant: json.loads(case.data)
            for case in cases('development')
            if case.skill == 'reasoning'
        }
        self.assertEqual(set(reasoning_cases), set(VARIANTS))
        walk_kinds = ('repeat_node', 'missing_start', 'missing_goal',
                      'reversed_edge', 'unknown_node')
        scripted = demo.scripted

        with TemporaryDirectory(dir=Path(__file__).parent, prefix='.fixture-test-') as owned:
            clean_dir = Path(owned, '.fixture-clean')
            clean_dir.mkdir()
            clean = json.loads(demo.exercise(
                demo.Journal.create(clean_dir, 'fixture'), faults=False, run=1))

            for target_lane in LANES:
                other_lane = next(lane for lane in LANES if lane != target_lane)
                target_variant = 'base' if target_lane == 'direct_tool' else 'perturbed'
                other_variant = next(v for v in VARIANTS if v != target_variant)
                target_data = reasoning_cases[target_variant]
                for kind in walk_kinds:
                    with self.subTest(lane=target_lane, variant=target_variant, kind=kind):
                        replaced = 0

                        def faulted_script(packet, start, *, faults=False):
                            nonlocal replaced
                            observed = scripted(packet, start, faults=False)
                            envelope = json.loads(packet)
                            lane = 'direct_tool' if 'tool' in envelope else 'fresh_openclaw'
                            body = envelope['arguments'] if lane == 'direct_tool' else envelope
                            data = body['data']
                            if (lane == target_lane and 'edges' in data
                                    and data['edges'] == target_data['edges']):
                                clean_reply = json.loads(observed['reply'])
                                bad_walk = self._invalid_walk(data, clean_reply['answer'], kind)
                                self._assert_invalid_walk(data, bad_walk, kind)
                                observed['reply'] = canonical({'answer': bad_walk})
                                replaced += 1
                            return observed

                        fixture_dir = Path(owned, f'.fixture-{target_lane}-{kind}')
                        fixture_dir.mkdir()
                        journal = demo.Journal.create(fixture_dir, 'fixture')
                        with patch.object(demo, 'scripted', side_effect=faulted_script):
                            damaged = json.loads(demo.exercise(journal, faults=False, run=1))

                        self.assertEqual(replaced, 1)
                        self.assertEqual(damaged[other_lane], clean[other_lane])

                        lane_report = damaged[target_lane]
                        clean_lane = clean[target_lane]
                        self.assertEqual(lane_report['verdict'], 'fail')
                        self.assertEqual(lane_report['verified_positive'],
                                         clean_lane['verified_positive'] - 1)
                        expected_correct = clean_lane['verified_positive'] + clean_lane['correct_refusals'] - 1
                        expected_acc = Fraction(expected_correct, clean_lane['cases'])
                        self.assertEqual(lane_report['accuracy'],
                                         [expected_acc.numerator, expected_acc.denominator])
                        self.assertEqual(lane_report['occupied_ns'], clean_lane['occupied_ns'])
                        self.assertEqual(lane_report['calls'], clean_lane['calls'])
                        self.assertEqual(lane_report['tool_calls'], clean_lane['tool_calls'])
                        self.assertEqual((lane_report['expired'], lane_report['expired_before_call']),
                                         (0, 0))
                        self.assertEqual(lane_report['correct_refusals'],
                                         clean_lane['correct_refusals'])
                        self.assertEqual(lane_report['unnecessary_refusals'], 0)
                        self.assertEqual(lane_report['false_actions'], 0)
                        self.assertEqual(lane_report['state_mismatches'], 0)
                        self.assertEqual(lane_report['negative_failures'], 0)

                        for family, clean_stats in clean_lane['family_accuracy'].items():
                            actual_stats = lane_report['family_accuracy'][family]
                            if family == 'reasoning':
                                expected = clean_stats['correct'] - 1
                                frac = Fraction(expected, clean_stats['cases'])
                                self.assertEqual(actual_stats, {
                                    'cases': clean_stats['cases'],
                                    'correct': expected,
                                    'accuracy': [frac.numerator, frac.denominator],
                                })
                            else:
                                self.assertEqual(actual_stats, clean_stats, family)

                        target_stats = lane_report['variant_accuracy'][target_variant]
                        clean_target_stats = clean_lane['variant_accuracy'][target_variant]
                        expected_var = clean_target_stats['correct'] - 1
                        var_frac = Fraction(expected_var, clean_target_stats['cases'])
                        self.assertEqual(target_stats, {
                            'cases': clean_target_stats['cases'],
                            'correct': expected_var,
                            'accuracy': [var_frac.numerator, var_frac.denominator],
                        })
                        self.assertEqual(lane_report['variant_accuracy'][other_variant],
                                         clean_lane['variant_accuracy'][other_variant])

                        direct_rate = Fraction(
                            damaged['direct_tool']['verified_positive'] * 60_000_000_000,
                            damaged['direct_tool']['occupied_ns'])
                        fresh_rate = Fraction(
                            damaged['fresh_openclaw']['verified_positive'] * 60_000_000_000,
                            damaged['fresh_openclaw']['occupied_ns'])
                        self.assertEqual(damaged['direct_tool']['vu_per_min_ratio'],
                                         [direct_rate.numerator, direct_rate.denominator])
                        self.assertEqual(damaged['fresh_openclaw']['vu_per_min_ratio'],
                                         [fresh_rate.numerator, fresh_rate.denominator])
                        delta = fresh_rate - direct_rate
                        self.assertEqual(damaged['fresh_minus_direct_vu_per_min_ratio'],
                                         [delta.numerator, delta.denominator])

                        reopened = demo.Journal(fixture_dir, 'fixture')
                        replay = json.loads(demo.exercise(reopened, faults=False, run=2))
                        self.assertEqual(replay, clean)
                        reopened.verify()
                        history = json.loads(reopened.project())['history']
                        self.assertEqual(len(history), 4)
                        expected_runs = [
                            (damaged['direct_tool'], 1),
                            (damaged['fresh_openclaw'], 2),
                            (clean['direct_tool'], 3),
                            (clean['fresh_openclaw'], 4),
                        ]
                        for row, (expected_lane, ordinal) in zip(history, expected_runs, strict=True):
                            self.assertEqual(row['ordinal'], ordinal)
                            self.assertEqual(row['stage'], 'closed')
                            self.assertEqual(row['outcome'], 'completed')
                            self.assertEqual(row['grade'], expected_lane['verdict'])
                            self.assertEqual(row['verified_positive'],
                                             expected_lane['verified_positive'])
                            self.assertEqual(row['negative_failures'],
                                             expected_lane['negative_failures'])
                            self.assertEqual(row['occupied_ns'], expected_lane['occupied_ns'])
                            self.assertEqual(row['vu_per_min_ratio'],
                                             expected_lane['vu_per_min_ratio'])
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

    @staticmethod
    def _packet_with_data(packet, **changes):
        envelope = json.loads(packet)
        if 'tool' in envelope or 'arguments' in envelope:
            data = envelope['arguments']['data']
        else:
            data = envelope['data']
        data.update(changes)
        return json.dumps(envelope, separators=(',', ':'))

    def test_raster_and_audio_packets_are_validated_before_reply(self):
        raster = next(case for case in cases('development') if case.skill == 'raster')
        audio = next(case for case in cases('development') if case.skill == 'audio')
        raster_invalid = (
            {'gray8': b64encode(bytes(34)).decode('ascii')},  # truncated: 7 * 5 required
            {'gray8': b64encode(bytes(36)).decode('ascii')},  # surplus
            {'gray8': '!!!!'},
            {'width': True},
            {'height': False},
            {'width': 0},
            {'height': -1},
            {'width': 7.0},
            {'height': '5'},
        )
        audio_invalid = (
            {'pcm16le': b64encode(b'\x7f').decode('ascii')},  # incomplete PCM16 sample
            {'pcm16le': '!!!!'},
            {'sample_hz': True},
            {'sample_hz': 0},
            {'sample_hz': -8000},
            {'sample_hz': 8000.0},
            {'sample_hz': '8000'},
        )
        for lane in ('direct_tool', 'fresh_openclaw'):
            for changes in raster_invalid:
                packet = self._packet_with_data(raster.prompt(lane), **changes)
                with self.subTest(kind='raster', lane=lane, changes=changes):
                    with patch.object(demo, '_solve', wraps=demo._solve) as solve:
                        with self.assertRaisesRegex(ValueError, '^invalid synthetic media packet$'):
                            demo.scripted(packet, 0, faults=True)
                        solve.assert_not_called()
            for changes in audio_invalid:
                packet = self._packet_with_data(audio.prompt(lane), **changes)
                with self.subTest(kind='audio', lane=lane, changes=changes):
                    with patch.object(demo, '_solve', wraps=demo._solve) as solve:
                        with self.assertRaisesRegex(ValueError, '^invalid synthetic media packet$'):
                            demo.scripted(packet, 0, faults=True)
                        solve.assert_not_called()

    def test_audio_signed_boundaries_and_threshold_are_decoded_as_pcm16le(self):
        audio = next(case for case in cases('development') if case.skill == 'audio')
        # -32768, +32767, -999, +999, -1000, +1000 in little-endian PCM16.
        pcm = bytes.fromhex('0080 ff7f 19fc e703 18fc e803')
        packet_changes = {'sample_hz': 16000,
                          'pcm16le': b64encode(pcm).decode('ascii')}
        for lane in ('direct_tool', 'fresh_openclaw'):
            packet = self._packet_with_data(audio.prompt(lane), **packet_changes)
            with self.subTest(lane=lane):
                observation = demo.scripted(packet, 0)
                self.assertEqual(json.loads(observation['reply']),
                                 {'answer': [0, 1, 4, 5]})

    def test_scripted_fault_attribution_and_clean_control(self):
        # Expected denominators come from the published development cases;
        # expected losses come from demo.scripted's documented fault scenarios.
        published = cases('development')
        family_sizes = {name: sum(c.skill == name for c in published)
                        for name in sorted({c.skill for c in published})}
        variant_sizes = {name: sum(c.variant == name for c in published)
                         for name in VARIANTS}
        expected_faults = {
            'coding': {'base': 1, 'perturbed': 0},
            'reasoning': {'base': 1, 'perturbed': 0},
            'recall': {'base': 0, 'perturbed': 1},
            'mock': {'base': 1, 'perturbed': 2},
        }
        with TemporaryDirectory() as scratch:
            summaries = {}
            for label, faults in (('faults', True), ('clean', False)):
                root = Path(scratch, label)
                root.mkdir()
                journal = demo.Journal.create(root, 'fixture')
                summaries[label] = json.loads(demo.exercise(journal, faults=faults))

        fault = summaries['faults']
        direct, fresh = (fault[name] for name in LANES)
        # Each family/variant count and loss is checked separately, so correct
        # headline totals cannot conceal a failure moving to another case.
        self.assertEqual(set(fresh['family_accuracy']), set(family_sizes))
        for family, total in family_sizes.items():
            expected_loss = sum(expected_faults.get(family, {}).values())
            self.assertEqual(fresh['family_accuracy'][family]['cases'], total)
            self.assertEqual(fresh['family_accuracy'][family]['correct'], total - expected_loss,
                             family)
            fraction = Fraction(total - expected_loss, total)
            self.assertEqual(fresh['family_accuracy'][family]['accuracy'],
                             [fraction.numerator, fraction.denominator], family)
        for variant, total in variant_sizes.items():
            expected_loss = sum(values.get(variant, 0) for values in expected_faults.values())
            self.assertEqual(fresh['variant_accuracy'][variant]['cases'], total)
            self.assertEqual(fresh['variant_accuracy'][variant]['correct'], total - expected_loss,
                             variant)
            fraction = Fraction(total - expected_loss, total)
            self.assertEqual(fresh['variant_accuracy'][variant]['accuracy'],
                             [fraction.numerator, fraction.denominator], variant)
        self.assertEqual(direct, summaries['clean']['direct_tool'])
        self.assertEqual((summaries['clean']['direct_tool']['accuracy'],
                          summaries['clean']['fresh_openclaw']['accuracy']), ([1, 1], [1, 1]))
        for family, total in family_sizes.items():
            self.assertEqual(summaries['clean']['fresh_openclaw']['family_accuracy'][family],
                             {'cases': total, 'correct': total, 'accuracy': [1, 1]})
        for variant, total in variant_sizes.items():
            self.assertEqual(summaries['clean']['fresh_openclaw']['variant_accuracy'][variant],
                             {'cases': total, 'correct': total, 'accuracy': [1, 1]})
        self.assertEqual((direct['verdict'], fresh['verdict']), ('pass', 'fail'))
        self.assertEqual((summaries['clean']['direct_tool']['verdict'],
                          summaries['clean']['fresh_openclaw']['verdict']), ('pass', 'pass'))
        self.assertEqual((direct['calls'], direct['occupied_ns'], direct['visible_ttft']['samples']),
                         (16, 16_000_000_000, 16))
        self.assertEqual((fresh['calls'], fresh['occupied_ns'], fresh['visible_ttft']['samples']),
                         (17, 37_000_000_000, 14))
        self.assertEqual((direct['tool_calls'], fresh['tool_calls']), (2, 4))
        self.assertEqual((fresh['expired'], fresh['expired_before_call']), (2, 1))
        self.assertEqual((direct['refusal_accuracy'], fresh['refusal_accuracy']), ([1, 1], [1, 2]))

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
