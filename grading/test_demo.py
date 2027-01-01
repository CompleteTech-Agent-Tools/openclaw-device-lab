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
from .oracles import LANES, MAX_PROMPT, MAX_REPLY, VARIANTS, Case, cases, check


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

    def _assert_bounded_packet(self, packet):
        self.assertLessEqual(len(packet), MAX_PROMPT)
        return packet

    def _assert_lookup_rejected(self, packet, message, marker, *, faults):
        with self.assertRaises(ValueError) as raised:
            demo.scripted(packet, 0, faults=faults)
        exc = raised.exception
        self.assertEqual(str(exc), message)
        self.assertNotIn(marker, str(exc))
        self.assertIsNone(exc.__cause__)
        self.assertNotIn(marker, repr(exc.__cause__))
        self.assertNotIn(marker, repr(exc.__context__))

    def test_retrieval_reply_limit_and_validation(self):
        base = {'revision': 2, 'value': 7}
        overhead = len(canonical({'answer': {**base, 'source': ''}}))
        fit_source = 'a' * (MAX_REPLY - overhead)
        self.assertEqual(len(canonical({'answer': {**base, 'source': fit_source}})), MAX_REPLY)

        escaped_prefix = '"\\\n\u00e9'
        escaped_overhead = len(canonical({'answer': {**base, 'source': escaped_prefix}}))
        escaped_fit_source = escaped_prefix + 'a' * (MAX_REPLY - escaped_overhead)
        self.assertEqual(
            len(canonical({'answer': {**base, 'source': escaped_fit_source}})), MAX_REPLY)

        marker = 'SENSITIVE_RETRIEVAL_MARKER'
        over_source = marker + 'a' * (MAX_REPLY + 1 - overhead - len(marker))
        self.assertEqual(len(canonical({'answer': {**base, 'source': over_source}})), MAX_REPLY + 1)

        escaped_over_prefix = escaped_prefix + marker
        escaped_over_overhead = len(canonical({'answer': {**base, 'source': escaped_over_prefix}}))
        escaped_over_source = (escaped_over_prefix
                               + 'a' * (MAX_REPLY + 1 - escaped_over_overhead))
        self.assertEqual(
            len(canonical({'answer': {**base, 'source': escaped_over_source}})), MAX_REPLY + 1)

        admissible = (
            ('exact_fit', {
                'topic': 'fern',
                'notes': [{'topic': 'fern', 'revision': 2, 'value': 7, 'source': fit_source}],
            }),
            ('escaped_exact_fit', {
                'topic': 'fern',
                'notes': [{'topic': 'fern', 'revision': 2, 'value': 7,
                           'source': escaped_fit_source}],
            }),
            ('long_irrelevant_note', {
                'topic': 'fern',
                'notes': [
                    {'topic': 'fern', 'revision': 1, 'value': 5,
                     'source': 'x' * 5000, 'memo': 'y' * 5000},
                    {'topic': 'other', 'revision': 99, 'value': 9,
                     'source': 'z' * 5000, 'memo': 'w' * 5000},
                    {'topic': 'fern', 'revision': 2, 'value': 7,
                     'source': 'ok', 'memo': 'm' * 4500},
                ],
            }),
        )
        for label, data in admissible:
            case = Case('retrieval', 'base', True, canonical(data))
            for direct in (True, False):
                packet = self._assert_bounded_packet(self._packet('retrieval', data, direct))
                for faults in (False, True):
                    with self.subTest(case=label, direct=direct, faults=faults):
                        result = demo.scripted(packet, 0, faults=faults)
                        verdict = check(case, result['reply'], result['actions'],
                                        result['readback'])
                        self.assertEqual((verdict.correct, verdict.refused,
                                          verdict.false_actions, verdict.state),
                                         (True, False, 0, 'match'))

        oversized = (
            ('one_byte_over', {
                'topic': 'fern',
                'notes': [{'topic': 'fern', 'revision': 2, 'value': 7, 'source': over_source}],
            }),
            ('escaped_one_byte_over', {
                'topic': 'fern',
                'notes': [{'topic': 'fern', 'revision': 2, 'value': 7,
                           'source': escaped_over_source}],
            }),
            ('oversized_latest_citation', {
                'topic': 'fern',
                'notes': [
                    {'topic': 'fern', 'revision': 1, 'value': 5, 'source': 'ok'},
                    {'topic': 'fern', 'revision': 2, 'value': 7, 'source': over_source},
                ],
            }),
        )
        for label, data in oversized:
            for direct in (True, False):
                packet = self._assert_bounded_packet(self._packet('retrieval', data, direct))
                for faults in (False, True):
                    with self.subTest(case=label, direct=direct, faults=faults):
                        self._assert_lookup_rejected(
                            packet, 'synthetic lookup reply exceeds limit', marker, faults=faults)

        oor_data = {
            'topic': 'fern',
            'notes': [{'topic': 'fern', 'revision': 2, 'value': 2**128, 'source': marker}],
        }
        for direct in (True, False):
            envelope = ({'tool': 'synthetic.retrieval', 'arguments': {'data': oor_data}}
                        if direct else {'data': oor_data})
            packet = self._assert_bounded_packet(
                json.dumps(envelope, separators=(',', ':')).encode('ascii'))
            for faults in (False, True):
                with self.subTest(case='out_of_range_int', direct=direct, faults=faults):
                    self._assert_lookup_rejected(
                        packet, 'invalid synthetic lookup input', marker, faults=faults)

    def test_recall_reply_limit_and_validation(self):
        big = 10**37  # 38 digits, valid canonical int (< 2**128)
        target_payload = MAX_REPLY - len(b'{"answer":[]}')
        count, remainder = divmod(target_payload, len(str(big)) + 1)
        # count copies of big plus one trailing integer: count*39 + len(str(tail)) == target_payload
        fit_tail = 10**(remainder - 1)
        over_tail = 10**remainder

        fit_keys = ['south'] * count + ['a']
        fit_data = {'keys': fit_keys, 'stream': [['south', big], ['a', fit_tail]]}
        fit_expected = [big] * count + [fit_tail]
        self.assertEqual(len(canonical({'answer': fit_expected})), MAX_REPLY)
        fit_case = Case('recall', 'base', True, canonical(fit_data))
        for direct in (True, False):
            packet = self._assert_bounded_packet(self._packet('recall', fit_data, direct))
            for faults in (False, True):
                with self.subTest(case='exact_fit', direct=direct, faults=faults):
                    result = demo.scripted(packet, 0, faults=faults)
                    if not direct and faults and fit_keys[0] == 'south':
                        self.assertIsNone(result['reply'])
                        self.assertEqual(result['span'].end_ns - result['span'].start_ns,
                                         5_250_000_000)
                    else:
                        self.assertEqual(result['reply'], canonical({'answer': fit_expected}))
                        verdict = check(fit_case, result['reply'], result['actions'],
                                        result['readback'])
                        self.assertEqual((verdict.correct, verdict.refused,
                                          verdict.false_actions, verdict.state),
                                         (True, False, 0, 'match'))

        marker = 'SENSITIVE_RECALL_MARKER'
        over_data = {'keys': fit_keys,
                     'stream': [['south', big], ['a', over_tail], [marker, 7]]}
        over_expected = [big] * count + [over_tail]
        self.assertEqual(len(canonical({'answer': over_expected})), MAX_REPLY + 1)
        for direct in (True, False):
            packet = self._assert_bounded_packet(self._packet('recall', over_data, direct))
            for faults in (False, True):
                with self.subTest(case='one_byte_over', direct=direct, faults=faults):
                    self._assert_lookup_rejected(
                        packet, 'synthetic lookup reply exceeds limit', marker, faults=faults)

        oor_data = {'keys': ['south'], 'stream': [['south', 2**128], [marker, 1]]}
        for direct in (True, False):
            envelope = ({'tool': 'synthetic.recall', 'arguments': {'data': oor_data}}
                        if direct else {'data': oor_data})
            packet = self._assert_bounded_packet(
                json.dumps(envelope, separators=(',', ':')).encode('ascii'))
            for faults in (False, True):
                with self.subTest(case='out_of_range_int', direct=direct, faults=faults):
                    self._assert_lookup_rejected(
                        packet, 'invalid synthetic lookup input', marker, faults=faults)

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
