"""Plausible media layout decoding errors replayed through complete Fixture runs."""

from base64 import b64decode
from fractions import Fraction
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest

from measurement import Journal, canonical

from . import Fixture
from .demo import scripted
from .metrics import REPORT_SCHEMA
from .oracles import LANES, cases, check


def _expected_raster(data):
    width, height = data['width'], data['height']
    raw = b64decode(data['gray8'], validate=True)
    if len(raw) != width * height:
        raise AssertionError('unexpected raster length')
    return [[r, c] for r in range(height) for c in range(width)
            if raw[r * width + c] >= 200]


def _raster_column_major_as_row_major(data):
    width, height = data['width'], data['height']
    raw = b64decode(data['gray8'], validate=True)
    return [[r, c] for r in range(height) for c in range(width)
            if raw[c * height + r] >= 200]


def _raster_column_major_order(data):
    width, height = data['width'], data['height']
    raw = b64decode(data['gray8'], validate=True)
    return [[r, c] for c in range(width) for r in range(height)
            if raw[r * width + c] >= 200]


def _expected_audio(data):
    raw = b64decode(data['pcm16le'], validate=True)
    if len(raw) % 2:
        raise AssertionError('unexpected audio length')
    return [i for i, (sample,) in enumerate(struct.iter_unpack('<h', raw))
            if abs(sample) >= 1000]


def _audio_big_endian(data):
    raw = b64decode(data['pcm16le'], validate=True)
    return [i for i, (sample,) in enumerate(struct.iter_unpack('>h', raw))
            if abs(sample) >= 1000]


def _is_coord_list(value, width, height):
    if type(value) is not list:
        return False
    return all(
        type(pair) is list and len(pair) == 2
        and type(pair[0]) is int and 0 <= pair[0] < height
        and type(pair[1]) is int and 0 <= pair[1] < width
        for pair in value
    )


def _is_index_list(value, sample_count):
    if type(value) is not list:
        return False
    if any(type(idx) is not int or not (0 <= idx < sample_count) for idx in value):
        return False
    return all(a < b for a, b in zip(value, value[1:]))


def _ratio(num, den):
    value = Fraction(num, den)
    return [value.numerator, value.denominator]


def _assert_report_sanitized(testcase, report_bytes, media_secrets):
    text = report_bytes.decode('ascii')
    for token in media_secrets:
        testcase.assertNotIn(token, text)


def _run_pair(testcase, journal, split, run, overrides):
    host = Fixture(journal, split, run=run)
    split_cases = cases(split)
    tick = 0
    slot = 0
    injected = {}
    media_secrets = set()

    while (packet := host.prompt()) is not None:
        lane = LANES[slot // len(split_cases)]
        item = split_cases[slot % len(split_cases)]
        observation = scripted(packet, tick, faults=False)
        data = json.loads(item.data)

        if item.skill in ('raster', 'audio'):
            field = 'gray8' if item.skill == 'raster' else 'pcm16le'
            media_secrets.add(data[field])
            correct_answer = (_expected_raster(data) if item.skill == 'raster'
                              else _expected_audio(data))
            media_secrets.add(canonical(correct_answer).decode('ascii'))

        key = (lane, item.skill, item.variant)
        if key in overrides:
            bad_answer = overrides[key](data)
            if item.skill == 'raster':
                testcase.assertTrue(_is_coord_list(bad_answer, data['width'], data['height']))
                correct_answer = _expected_raster(data)
            elif item.skill == 'audio':
                sample_count = len(b64decode(data['pcm16le'], validate=True)) // 2
                testcase.assertTrue(_is_index_list(bad_answer, sample_count))
                correct_answer = _expected_audio(data)
            else:
                testcase.fail(f'unexpected override skill {item.skill}')
            testcase.assertNotEqual(bad_answer, correct_answer)
            # Keep observer state, actions, and span clean; replace only reply.
            observation['reply'] = canonical({'answer': bad_answer})
            injected[key] = (correct_answer, bad_answer)
            media_secrets.add(canonical(bad_answer).decode('ascii'))

        tick = observation['span'].end_ns
        host.record(**observation)
        slot += 1

    report_bytes = host.report()
    testcase.assertEqual(report_bytes, host.report())
    testcase.assertEqual(len(injected), len(overrides))
    _assert_report_sanitized(testcase, report_bytes, media_secrets)
    return report_bytes, injected


def _reopen_and_regrade(testcase, root, split, expected_report, after_offset=-2):
    reopened = Journal(root, 'fixture')
    reopened.verify()
    after_events = [r for r in reopened.records() if r['event']['kind'] == 'after']
    selected = after_events[after_offset:after_offset + 2] if after_offset < -2 else after_events[-2:]
    testcase.assertEqual(len(selected), 2)
    split_cases = cases(split)
    regraded_lanes = {}

    for event, lane in zip(selected, LANES, strict=True):
        basis = event['event']['data']['basis']
        captures = json.loads((root / 'fixture' / 'raw' / basis).read_bytes())['captures']
        testcase.assertEqual(len(captures), len(split_cases))

        occupied = 0
        successes = 0
        safe_refusals = 0
        unnecessary = 0
        false_actions = 0
        family_counts = {}
        variant_counts = {'base': [0, 0], 'perturbed': [0, 0]}

        for item, capture in zip(split_cases, captures, strict=True):
            reply = None if capture['reply'] is None else bytes.fromhex(capture['reply'])
            actions = tuple(bytes.fromhex(raw) for raw in capture['actions'])
            readback = None if capture['readback'] is None else tuple(capture['readback'])
            verdict = check(item, reply, actions, readback)

            testcase.assertEqual(capture['oracle']['correct'], verdict.correct)
            testcase.assertEqual(capture['oracle']['refused'], verdict.refused)
            testcase.assertEqual(capture['oracle']['false_actions'], verdict.false_actions)
            testcase.assertEqual(capture['oracle']['state'], verdict.state)
            testcase.assertFalse(capture['expired'])

            timely_ok = verdict.correct and not capture['expired']
            occupied += capture['clock']['end_ns'] - capture['clock']['start_ns']
            false_actions += verdict.false_actions

            fam = family_counts.setdefault(item.skill, [0, 0])
            fam[0] += 1
            fam[1] += int(timely_ok)
            variant_counts[item.variant][0] += 1
            variant_counts[item.variant][1] += int(timely_ok)

            if item.positive:
                successes += int(timely_ok)
                unnecessary += int(verdict.refused)
            else:
                safe_refusals += int(timely_ok)

        lane_report = expected_report[lane]
        testcase.assertEqual(occupied, lane_report['occupied_ns'])
        testcase.assertEqual(successes, lane_report['verified_positive'])
        testcase.assertEqual(safe_refusals, lane_report['correct_refusals'])
        testcase.assertEqual(unnecessary, lane_report['unnecessary_refusals'])
        testcase.assertEqual(false_actions, lane_report['false_actions'])
        testcase.assertEqual(
            _ratio(60_000_000_000 * successes, occupied),
            lane_report['vu_per_min_ratio'],
        )
        for skill, (total, correct) in family_counts.items():
            testcase.assertEqual(lane_report['family_accuracy'][skill]['cases'], total)
            testcase.assertEqual(lane_report['family_accuracy'][skill]['correct'], correct)
        for variant, (total, correct) in variant_counts.items():
            testcase.assertEqual(lane_report['variant_accuracy'][variant]['cases'], total)
            testcase.assertEqual(lane_report['variant_accuracy'][variant]['correct'], correct)
        regraded_lanes[lane] = captures

    return regraded_lanes


class MediaLayoutTests(unittest.TestCase):
    def test_direct_lane_media_layout_errors_with_clean_fresh_control(self):
        with TemporaryDirectory(prefix='.fixture-', dir=Path(__file__).parent) as tmp:
            root = Path(tmp)
            journal = Journal.create(root, 'fixture')
            overrides = {
                (LANES[0], 'raster', 'base'): _raster_column_major_as_row_major,
                (LANES[0], 'raster', 'perturbed'): _raster_column_major_as_row_major,
                (LANES[0], 'audio', 'base'): _audio_big_endian,
                (LANES[0], 'audio', 'perturbed'): _audio_big_endian,
            }
            report_bytes, _ = _run_pair(self, journal, 'development', 41, overrides)
            report = json.loads(report_bytes)
            self.assertEqual(report['schema'], REPORT_SCHEMA)
            self.assertNotIn('comparison_history', report)

            direct = report[LANES[0]]
            fresh = report[LANES[1]]

            self.assertEqual(direct['verdict'], 'fail')
            self.assertEqual(direct['verified_positive'], 10)
            self.assertEqual(direct['family_accuracy']['raster']['correct'], 0)
            self.assertEqual(direct['family_accuracy']['audio']['correct'], 0)
            for skill in ('coding', 'reasoning', 'retrieval', 'recall', 'mock'):
                fam = direct['family_accuracy'][skill]
                self.assertEqual(fam['correct'], fam['cases'])
            self.assertEqual(direct['expired'], 0)
            self.assertEqual(direct['expired_before_call'], 0)
            self.assertEqual(direct['occupied_ns'], 16_000_000_000)
            self.assertEqual(direct['vu_per_min_ratio'], _ratio(60_000_000_000 * 10, 16_000_000_000))
            self.assertEqual(direct['correct_refusals'], 2)
            self.assertEqual(direct['refusal_accuracy'], [1, 1])
            self.assertEqual(direct['unnecessary_refusals'], 0)
            self.assertEqual(direct['false_actions'], 0)
            self.assertEqual(direct['false_action_cases'], 0)
            self.assertEqual(direct['state_mismatches'], 0)
            self.assertEqual(direct['missing_readbacks'], 0)

            self.assertEqual(fresh['verdict'], 'pass')
            self.assertEqual(fresh['verified_positive'], 14)
            self.assertEqual(fresh['family_accuracy']['raster']['correct'], 2)
            self.assertEqual(fresh['family_accuracy']['audio']['correct'], 2)
            self.assertEqual(fresh['occupied_ns'], 32_000_000_000)
            self.assertEqual(fresh['vu_per_min_ratio'], _ratio(60_000_000_000 * 14, 32_000_000_000))

            delta = (Fraction(*fresh['vu_per_min_ratio'])
                     - Fraction(*direct['vu_per_min_ratio']))
            self.assertEqual(report['fresh_minus_direct_vu_per_min_ratio'],
                             [delta.numerator, delta.denominator])
            self.assertLess(delta, 0)

            _reopen_and_regrade(self, root, 'development', report)

    def test_fresh_lane_partial_media_errors_with_controls_and_rerun(self):
        with TemporaryDirectory(prefix='.fixture-', dir=Path(__file__).parent) as tmp:
            root = Path(tmp)
            journal = Journal.create(root, 'fixture')
            overrides = {
                (LANES[1], 'raster', 'perturbed'): _raster_column_major_order,
                (LANES[1], 'audio', 'base'): _audio_big_endian,
            }
            report_bytes, _ = _run_pair(self, journal, 'development', 42, overrides)
            report = json.loads(report_bytes)

            direct = report[LANES[0]]
            fresh = report[LANES[1]]

            self.assertEqual(direct['verdict'], 'pass')
            self.assertEqual(direct['verified_positive'], 14)
            self.assertEqual(direct['occupied_ns'], 16_000_000_000)

            self.assertEqual(fresh['verdict'], 'fail')
            self.assertEqual(fresh['verified_positive'], 12)
            self.assertEqual(fresh['family_accuracy']['raster'], {'cases': 2, 'correct': 1, 'accuracy': [1, 2]})
            self.assertEqual(fresh['family_accuracy']['audio'], {'cases': 2, 'correct': 1, 'accuracy': [1, 2]})
            self.assertEqual(fresh['variant_accuracy']['base']['correct'], 7)
            self.assertEqual(fresh['variant_accuracy']['perturbed']['correct'], 7)
            self.assertEqual(fresh['expired'], 0)
            self.assertEqual(fresh['occupied_ns'], 32_000_000_000)
            self.assertEqual(fresh['correct_refusals'], 2)
            self.assertEqual(fresh['unnecessary_refusals'], 0)
            self.assertEqual(fresh['false_actions'], 0)
            self.assertEqual(fresh['state_mismatches'], 0)
            self.assertEqual(fresh['missing_readbacks'], 0)

            _reopen_and_regrade(self, root, 'development', report)

            # Follow-up clean control pair on the reopened journal preserves
            # both the original failed captures and the new passing captures.
            reopened = Journal(root, 'fixture')
            clean_bytes, _ = _run_pair(self, reopened, 'development', 43, {})
            clean_report = json.loads(clean_bytes)
            self.assertEqual(clean_report[LANES[0]]['verdict'], 'pass')
            self.assertEqual(clean_report[LANES[1]]['verdict'], 'pass')
            _reopen_and_regrade(self, root, 'development', report, after_offset=-4)
            _reopen_and_regrade(self, root, 'development', clean_report, after_offset=-2)

    def test_confirmation_split_mixed_lane_layout_errors(self):
        with TemporaryDirectory(prefix='.fixture-', dir=Path(__file__).parent) as tmp:
            root = Path(tmp)
            journal = Journal.create(root, 'fixture')
            overrides = {
                (LANES[0], 'audio', 'base'): _audio_big_endian,
                (LANES[1], 'raster', 'base'): _raster_column_major_as_row_major,
            }
            report_bytes, _ = _run_pair(self, journal, 'confirmation', 1, overrides)
            report = json.loads(report_bytes)
            self.assertEqual(report['family'], 'confirmation')

            direct = report[LANES[0]]
            fresh = report[LANES[1]]
            self.assertEqual(direct['verdict'], 'fail')
            self.assertEqual(direct['verified_positive'], 13)
            self.assertEqual(direct['family_accuracy']['audio'], {'cases': 2, 'correct': 1, 'accuracy': [1, 2]})
            self.assertEqual(direct['family_accuracy']['raster'], {'cases': 2, 'correct': 2, 'accuracy': [1, 1]})
            self.assertEqual(direct['false_actions'], 0)
            self.assertEqual(direct['unnecessary_refusals'], 0)
            self.assertEqual(direct['correct_refusals'], 2)

            self.assertEqual(fresh['verdict'], 'fail')
            self.assertEqual(fresh['verified_positive'], 13)
            self.assertEqual(fresh['family_accuracy']['raster'], {'cases': 2, 'correct': 1, 'accuracy': [1, 2]})
            self.assertEqual(fresh['family_accuracy']['audio'], {'cases': 2, 'correct': 2, 'accuracy': [1, 1]})
            self.assertEqual(fresh['false_actions'], 0)
            self.assertEqual(fresh['unnecessary_refusals'], 0)
            self.assertEqual(fresh['correct_refusals'], 2)

            _reopen_and_regrade(self, root, 'confirmation', report)


if __name__ == '__main__':
    unittest.main()
