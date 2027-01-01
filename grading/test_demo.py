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

from measurement import canonical, digest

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

    @staticmethod
    def _reasoning_path_variants(data):
        """Derive nonminimum, repeated-node, and absent-edge paths without demo._solve."""
        edges = {(src, dst): cost for src, dst, cost in data['edges']}
        start, goal = data['start'], data['goal']
        nodes = sorted({node for edge in edges for node in edge})
        adj = {node: [] for node in nodes}
        for (src, dst), cost in edges.items():
            adj[src].append((dst, cost))

        simple = []

        def dfs(node, cost, path):
            if node == goal:
                simple.append((cost, list(path)))
                return
            for nxt, weight in sorted(adj[node]):
                if nxt not in path:
                    path.append(nxt)
                    dfs(nxt, cost + weight, path)
                    path.pop()

        dfs(start, 0, [start])
        min_cost = min(cost for cost, _ in simple)
        nonmin_cost, nonmin_path = next((cost, path) for cost, path in simple if cost > min_cost)

        repeated = None
        for _, path in simple:
            for idx, node in enumerate(path[:-1]):
                for nxt, _ in sorted(adj[node]):
                    if (nxt, node) in edges:
                        repeated = path[:idx + 1] + [nxt, node] + path[idx + 1:]
                        break
                if repeated is not None:
                    break
            if repeated is not None:
                break

        absent_node = 'Z'
        while absent_node in nodes:
            absent_node += 'Z'
        absent = [start, absent_node, goal]

        return (
            {'nonminimum': nonmin_path, 'repeated': repeated, 'absent_edge': absent},
            {'min_cost': min_cost, 'nonmin_cost': nonmin_cost, 'edges': edges, 'nodes': nodes},
        )

    def test_reasoning_path_candidates_are_derived_independently(self):
        for split in ('development', 'confirmation'):
            for case in cases(split):
                if case.skill != 'reasoning':
                    continue
                data = json.loads(case.data)
                candidates, info = self._reasoning_path_variants(data)
                edges, nodes = info['edges'], info['nodes']
                start, goal = data['start'], data['goal']
                with self.subTest(split=split, variant=case.variant):
                    # Valid nonminimum simple path, strictly costlier than optimum.
                    nonmin = candidates['nonminimum']
                    self.assertEqual((nonmin[0], nonmin[-1]), (start, goal))
                    self.assertTrue(2 <= len(nonmin) <= len(nodes))
                    self.assertEqual(len(set(nonmin)), len(nonmin))
                    self.assertTrue(all(step in edges for step in zip(nonmin, nonmin[1:])))
                    self.assertEqual(sum(edges[step] for step in zip(nonmin, nonmin[1:])),
                                     info['nonmin_cost'])
                    self.assertGreater(info['nonmin_cost'], info['min_cost'])
                    self.assertNotEqual(nonmin, demo._solve('synthetic.reasoning', data))

                    # Repeated-node walk using only directed edges present in the graph.
                    repeated = candidates['repeated']
                    self.assertIsNotNone(repeated)
                    self.assertEqual((repeated[0], repeated[-1]), (start, goal))
                    self.assertTrue(all(step in edges for step in zip(repeated, repeated[1:])))
                    self.assertLess(len(set(repeated)), len(repeated))

                    # Simple path within node bound containing an absent directed edge.
                    absent = candidates['absent_edge']
                    self.assertEqual((absent[0], absent[-1]), (start, goal))
                    self.assertTrue(2 <= len(absent) <= len(nodes))
                    self.assertEqual(len(set(absent)), len(absent))
                    self.assertTrue(any(step not in edges for step in zip(absent, absent[1:])))

    def test_reasoning_path_faults_in_both_lanes_and_splits_with_replay(self):
        scripted = demo.scripted

        def read_raw(fixture_dir, key):
            raw = json.loads((fixture_dir / 'fixture' / 'raw' / key).read_bytes())
            self.assertEqual(digest(raw), key)
            return raw

        def make_transport(target_lane, target_data, replacement_reply):
            target_direct = target_lane == LANES[0]

            def transport(packet, start, *, faults=False):
                observed = scripted(packet, start, faults=False)
                envelope = json.loads(packet)
                direct = 'tool' in envelope
                data = envelope['arguments']['data'] if direct else envelope['data']
                if direct == target_direct and data == target_data:
                    return {**observed, 'reply': replacement_reply}
                return observed

            return transport

        with TemporaryDirectory(dir=Path(__file__).parent, prefix='.fixture-test-') as owned:
            for split in ('development', 'confirmation'):
                split_cases = cases(split)
                clean_dir = Path(owned, f'.fixture-{split}-clean')
                clean_dir.mkdir()
                clean = json.loads(demo.exercise(
                    demo.Journal.create(clean_dir, 'fixture'), faults=False, split=split, run=1))
                self.assertEqual(clean['family'], split)
                self.assertEqual(clean['fresh_minus_direct_vu_per_min_ratio'], [-105, 4])
                for lane in LANES:
                    self.assertEqual(clean[lane]['verdict'], 'pass')
                    self.assertEqual(clean[lane]['verified_positive'], 14)
                    self.assertEqual(clean[lane]['correct'], 16)
                    self.assertEqual(clean[lane]['false_actions'], 0)
                    self.assertEqual(clean[lane]['unnecessary_refusals'], 0)

                scenarios = (
                    ('base', 'nonminimum'),
                    ('perturbed', 'nonminimum'),
                    ('base', 'repeated'),
                    ('perturbed', 'absent_edge'),
                )
                for variant, kind in scenarios:
                    other_variant = next(v for v in VARIANTS if v != variant)
                    target_case = next(c for c in split_cases
                                       if c.skill == 'reasoning' and c.variant == variant)
                    target_slot = split_cases.index(target_case)
                    target_data = json.loads(target_case.data)
                    bad_path = self._reasoning_path_variants(target_data)[0][kind]
                    bad_reply = canonical({'answer': bad_path})

                    for target_lane in LANES:
                        other_lane = next(name for name in LANES if name != target_lane)
                        run_name = f'.fixture-{split}-{variant}-{kind}-{target_lane}'
                        fixture_dir = Path(owned, run_name)
                        fixture_dir.mkdir()
                        journal = demo.Journal.create(fixture_dir, 'fixture')
                        transport = make_transport(target_lane, target_data, bad_reply)

                        with self.subTest(split=split, variant=variant, kind=kind,
                                          target_lane=target_lane):
                            with patch.object(demo, 'scripted', side_effect=transport):
                                report = json.loads(demo.exercise(
                                    journal, faults=False, split=split, run=1))

                            self.assertEqual(report[other_lane], clean[other_lane])
                            damaged = report[target_lane]
                            baseline = clean[target_lane]
                            self.assertEqual(damaged['verdict'], 'fail')
                            self.assertEqual(damaged['verified_positive'], 13)
                            self.assertEqual(damaged['correct'], 15)
                            self.assertEqual(damaged['occupied_ns'], baseline['occupied_ns'])
                            self.assertEqual(damaged['calls'], baseline['calls'])
                            self.assertEqual(damaged['correct_refusals'], 2)
                            self.assertEqual(damaged['negative_failures'], 0)
                            self.assertEqual(damaged['unnecessary_refusals'], 0)
                            self.assertEqual(damaged['refusal_accuracy'], [1, 1])
                            self.assertEqual(damaged['unnecessary_refusal_rate'], [0, 1])
                            self.assertEqual(damaged['false_actions'], 0)
                            self.assertEqual(damaged['expired'], 0)
                            self.assertEqual(damaged['state_mismatches'], 0)

                            self.assertEqual(damaged['family_accuracy']['reasoning'],
                                             {'cases': 2, 'correct': 1, 'accuracy': [1, 2]})
                            for family, row in baseline['family_accuracy'].items():
                                if family != 'reasoning':
                                    self.assertEqual(damaged['family_accuracy'][family], row)
                            self.assertEqual(damaged['variant_accuracy'][variant],
                                             {'cases': 8, 'correct': 7, 'accuracy': [7, 8]})
                            self.assertEqual(damaged['variant_accuracy'][other_variant],
                                             {'cases': 8, 'correct': 8, 'accuracy': [1, 1]})

                            if target_lane == LANES[0]:
                                self.assertEqual(damaged['vu_per_min_ratio'], [195, 4])
                                self.assertEqual(report['fresh_minus_direct_vu_per_min_ratio'],
                                                 [-45, 2])
                            else:
                                self.assertEqual(damaged['vu_per_min_ratio'], [195, 8])
                                self.assertEqual(report['fresh_minus_direct_vu_per_min_ratio'],
                                                 [-225, 8])

                            # Reopen the fixture journal and verify recorded grades through replay.
                            reopened = demo.Journal(fixture_dir, 'fixture')
                            reopened.verify()
                            projection = json.loads(reopened.project())
                            self.assertEqual(len(projection['history']), 2)
                            grades = {
                                record['event']['measurement_id'].rpartition('.')[2]:
                                    record['event']['data']
                                for record in reopened.records()
                                if record['event']['kind'] == 'grade'
                            }
                            self.assertEqual(grades[target_lane]['verdict'], 'fail')
                            self.assertEqual(grades[other_lane]['verdict'], 'pass')
                            proof = read_raw(fixture_dir, grades[target_lane]['proof'])
                            captures = read_raw(fixture_dir, proof['observations'])['captures']
                            self.assertEqual(bytes.fromhex(captures[target_slot]['reply']),
                                             bad_reply)
                            self.assertEqual(captures[target_slot]['actions'], [])
                            self.assertEqual(captures[target_slot]['readback'], [0, 0, 0])

                            if split == 'development':
                                with patch.object(demo, 'scripted', side_effect=transport):
                                    replay = json.loads(demo.exercise(
                                        reopened, faults=False, split=split, run=2))
                                self.assertEqual(replay[target_lane]['verified_positive'], 13)
                                self.assertEqual(replay[other_lane]['verified_positive'], 14)
                                self.assertEqual(len(json.loads(reopened.project())['history']), 4)
                            else:
                                with self.assertRaises(PermissionError):
                                    demo.Fixture(reopened, 'confirmation', run=2)


if __name__ == '__main__':
    unittest.main()
