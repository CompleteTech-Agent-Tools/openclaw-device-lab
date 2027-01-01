"""Malformed trusted observer metadata vs malformed candidate replies at lane close."""

from dataclasses import replace
from fractions import Fraction
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from measurement import Journal

from . import Fixture
from .demo import scripted
from .oracles import LANES, MAX_ACTIONS, cases, check


_DIRECT_STAGES = ('before', 'decision', 'authority', 'lease', 'snapshot', 'action',
                  'after', 'restoration', 'grade', 'next_decision')
_OPEN_STAGES = ('before', 'decision', 'authority', 'lease', 'snapshot', 'action')


def _drive_to_last_slot(host, *, split='development', lane_index=0):
    """Drive the fixture to the last slot of the requested lane."""
    lane_size = len(cases(split))
    target_slot = lane_index * lane_size + lane_size - 1
    tick = 0
    for _ in range(target_slot):
        packet = host.prompt()
        observed = scripted(packet, tick)
        host.record(**observed)
        tick = observed['span'].end_ns
    packet = host.prompt()
    return packet, scripted(packet, tick), tick


def _malformed_observations(observed, tick):
    """Return invalid trusted-metadata payloads that are valid Span instances."""
    span = observed['span']
    visible_gap = None if span.visible_ns is None else span.visible_ns + 1
    visible_overlap = None if span.visible_ns is None else span.visible_ns - 1
    return (
        ('span_gap', observed | {
            'span': replace(span, start_ns=tick + 1, end_ns=span.end_ns + 1,
                            visible_ns=visible_gap),
        }),
        ('span_overlap', observed | {
            'span': replace(span, start_ns=tick - 1, end_ns=span.end_ns - 1,
                            visible_ns=visible_overlap),
        }),
        ('mutable_actions', observed | {
            'actions': list(observed['actions']),
        }),
        ('late_non_byte_action', observed | {
            'actions': (b'{}',) * (MAX_ACTIONS - 1) + ('not-bytes',),
        }),
        ('zero_calls_with_reply', observed | {
            'span': replace(span, calls=0, turns=0, visible_ns=None),
        }),
    )


def _by_lane(records):
    grouped = {}
    for record in records:
        event = record['event']
        grouped.setdefault(event['measurement_id'], []).append(event['kind'])
    return grouped


class ObserverFailureTests(unittest.TestCase):
    def _fixture_root(self):
        tmp = TemporaryDirectory(prefix='.fixture-', dir=Path(__file__).parent)
        self.addCleanup(tmp.cleanup)
        return Path(tmp.name)

    def _assert_sealed(self, host, corrected):
        with self.assertRaises(RuntimeError):
            host.record(**corrected)
        with self.assertRaises(RuntimeError):
            host.prompt()
        with self.assertRaises(RuntimeError):
            host.report()

    def test_malformed_metadata_at_direct_last_slot_seals_without_partial_grade_or_fresh_lane(self):
        probe_root = self._fixture_root()
        probe_host = Fixture(Journal.create(probe_root, 'fixture'))
        _, probe_obs, probe_tick = _drive_to_last_slot(probe_host, lane_index=0)
        labels = [name for name, _ in _malformed_observations(probe_obs, probe_tick)]

        for label in labels:
            with self.subTest(label=label):
                root = self._fixture_root()
                journal = Journal.create(root, 'fixture')
                host = Fixture(journal)
                _, last_obs, tick = _drive_to_last_slot(host, lane_index=0)
                bad_obs = dict(_malformed_observations(last_obs, tick))[label]
                self.assertIsNotNone(last_obs['reply'])
                prefix = journal.records()
                tip = journal.verify()

                with self.assertRaisesRegex(ValueError, 'invalid observer evidence'):
                    host.record(**bad_obs)
                self._assert_sealed(host, last_obs)
                self.assertEqual(journal.records(), prefix)
                self.assertEqual(journal.verify(), tip)

                reopened = Journal(root, 'fixture')
                self.assertEqual(reopened.verify(), tip)
                self.assertEqual(reopened.records(), prefix)
                grouped = _by_lane(reopened.records())
                self.assertEqual(list(grouped), [f'p18.dev.1.{LANES[0]}'])
                self.assertEqual(tuple(grouped[f'p18.dev.1.{LANES[0]}']), _OPEN_STAGES)

    def test_malformed_metadata_at_fresh_last_slot_preserves_completed_direct_lane(self):
        probe_root = self._fixture_root()
        probe_host = Fixture(Journal.create(probe_root, 'fixture'))
        _, probe_obs, probe_tick = _drive_to_last_slot(probe_host, lane_index=1)
        labels = [name for name, _ in _malformed_observations(probe_obs, probe_tick)]

        for label in labels:
            with self.subTest(label=label):
                root = self._fixture_root()
                journal = Journal.create(root, 'fixture')
                host = Fixture(journal)
                _, last_obs, tick = _drive_to_last_slot(host, lane_index=1)
                bad_obs = dict(_malformed_observations(last_obs, tick))[label]
                self.assertIsNotNone(last_obs['reply'])
                prefix = journal.records()
                tip = journal.verify()

                with self.assertRaisesRegex(ValueError, 'invalid observer evidence'):
                    host.record(**bad_obs)
                self._assert_sealed(host, last_obs)
                self.assertEqual(journal.records(), prefix)
                self.assertEqual(journal.verify(), tip)

                reopened = Journal(root, 'fixture')
                self.assertEqual(reopened.verify(), tip)
                self.assertEqual(reopened.records(), prefix)
                direct_mid = f'p18.dev.1.{LANES[0]}'
                fresh_mid = f'p18.dev.1.{LANES[1]}'
                grouped = _by_lane(reopened.records())
                self.assertEqual(list(grouped), [direct_mid, fresh_mid])
                self.assertEqual(tuple(grouped[direct_mid]), _DIRECT_STAGES)
                self.assertEqual(tuple(grouped[fresh_mid]), _OPEN_STAGES)
                direct_grade = [r['event']['data'] for r in reopened.records()
                                if r['event']['measurement_id'] == direct_mid
                                and r['event']['kind'] == 'grade']
                self.assertEqual(len(direct_grade), 1)
                self.assertEqual(direct_grade[0]['verdict'], 'pass')

    def test_confirmation_reservation_stays_spent_after_last_slot_observer_failure(self):
        for lane_index, label in ((0, 'span_gap'), (1, 'zero_calls_with_reply')):
            with self.subTest(lane=LANES[lane_index], label=label):
                root = self._fixture_root()
                journal = Journal.create(root, 'fixture')
                host = Fixture(journal, 'confirmation', run=1)
                _, last_obs, tick = _drive_to_last_slot(
                    host, split='confirmation', lane_index=lane_index)
                bad_obs = dict(_malformed_observations(last_obs, tick))[label]
                prefix = journal.records()
                tip = journal.verify()

                with self.assertRaisesRegex(ValueError, 'invalid observer evidence'):
                    host.record(**bad_obs)
                self._assert_sealed(host, last_obs)
                self.assertEqual(journal.records(), prefix)
                self.assertEqual(journal.verify(), tip)

                reopened = Journal(root, 'fixture')
                with self.assertRaisesRegex(PermissionError, 'already spent'):
                    Fixture(reopened, 'confirmation', run=2)
                self.assertEqual(reopened.records(), prefix)
                self.assertEqual(reopened.verify(), tip)

                grouped = _by_lane(reopened.records())
                direct_mid = f'p18.confirmation.{LANES[0]}'
                fresh_mid = f'p18.confirmation.{LANES[1]}'
                if lane_index == 0:
                    self.assertEqual(list(grouped), [direct_mid])
                    self.assertEqual(tuple(grouped[direct_mid]), _OPEN_STAGES)
                else:
                    self.assertEqual(list(grouped), [direct_mid, fresh_mid])
                    self.assertEqual(tuple(grouped[direct_mid]), _DIRECT_STAGES)
                    self.assertEqual(tuple(grouped[fresh_mid]), _OPEN_STAGES)

    def test_invalid_json_reply_at_last_slot_consumes_slot_and_survives_replay(self):
        bad_reply = b'{not-json'
        lane_cases = cases('development')
        positives = sum(case.positive for case in lane_cases)

        for target_lane in (0, 1):
            with self.subTest(lane=LANES[target_lane]):
                root = self._fixture_root()
                journal = Journal.create(root, 'fixture')
                host = Fixture(journal)
                _, last_obs, _ = _drive_to_last_slot(host, lane_index=target_lane)
                injected = last_obs | {'reply': bad_reply}
                self.assertIsNone(host.record(**injected))

                tick = injected['span'].end_ns
                while (packet := host.prompt()) is not None:
                    observed = scripted(packet, tick)
                    host.record(**observed)
                    tick = observed['span'].end_ns

                report_bytes = host.report()
                self.assertEqual(report_bytes, host.report())
                report = json.loads(report_bytes)
                target_name = LANES[target_lane]
                other_name = LANES[1 - target_lane]
                self.assertEqual(report[target_name]['verdict'], 'fail')
                self.assertEqual(report[target_name]['negative_failures'], 1)
                self.assertEqual(report[target_name]['verified_positive'], positives)
                self.assertEqual(report[target_name]['calls'],
                                 len(lane_cases) if target_lane == 0 else len(lane_cases) + 2)
                self.assertEqual(report[other_name]['verdict'], 'pass')
                self.assertEqual(report[other_name]['negative_failures'], 0)

                reopened = Journal(root, 'fixture')
                after_events = [r for r in reopened.records() if r['event']['kind'] == 'after']
                self.assertEqual(len(after_events), 2)
                basis = after_events[target_lane]['event']['data']['basis']
                captures = json.loads((root / 'fixture' / 'raw' / basis).read_bytes())['captures']
                self.assertEqual(len(captures), len(lane_cases))
                self.assertEqual(captures[-1]['reply'], bad_reply.hex())

                occupied = 0
                successes = 0
                neg_failures = 0
                for item, capture in zip(lane_cases, captures, strict=True):
                    reply = None if capture['reply'] is None else bytes.fromhex(capture['reply'])
                    actions = tuple(bytes.fromhex(raw) for raw in capture['actions'])
                    readback = None if capture['readback'] is None else tuple(capture['readback'])
                    verdict = check(item, reply, actions, readback)
                    self.assertEqual(capture['oracle']['correct'], verdict.correct)
                    self.assertEqual(capture['oracle']['state'], verdict.state)
                    occupied += capture['clock']['end_ns'] - capture['clock']['start_ns']
                    if item.positive and verdict.correct and not capture['expired']:
                        successes += 1
                    if not item.positive and not (verdict.correct and not capture['expired']):
                        neg_failures += 1

                self.assertEqual(occupied, report[target_name]['occupied_ns'])
                self.assertEqual(successes, report[target_name]['verified_positive'])
                self.assertEqual(neg_failures, report[target_name]['negative_failures'])
                expected_rate = Fraction(60_000_000_000 * successes, occupied)
                self.assertEqual(report[target_name]['vu_per_min_ratio'],
                                 [expected_rate.numerator, expected_rate.denominator])


if __name__ == '__main__':
    unittest.main()
