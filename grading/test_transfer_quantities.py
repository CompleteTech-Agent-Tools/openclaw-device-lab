"""Enabled mock transfers with wrong quantities must be isolated and replayed."""

from fractions import Fraction
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from measurement import Journal, canonical

from . import Fixture
from .demo import scripted
from .oracles import LANES, cases, check


def _moved(bins, src, dst, units):
    result = list(bins)
    result[src] -= units
    result[dst] += units
    return tuple(result)


def _ratio_pair(verified, occupied_ns):
    value = Fraction(60_000_000_000 * verified, occupied_ns)
    return [value.numerator, value.denominator]


def _diff_pair(fresh_verified, fresh_occupied, direct_verified, direct_occupied):
    diff = (Fraction(60_000_000_000 * fresh_verified, fresh_occupied)
            - Fraction(60_000_000_000 * direct_verified, direct_occupied))
    return [diff.numerator, diff.denominator]


class TransferQuantityTests(unittest.TestCase):
    def test_quantity_errors_and_reopened_capture_replay(self):
        scenarios = (
            # (name, request_delta, readback_kind, expected_state, expected_false, expected_correct)
            ('minus_one_unchanged', -1, 'unchanged', 'mismatch', 1, False),
            ('minus_one_requested', -1, 'requested', 'mismatch', 1, False),
            ('minus_one_desired', -1, 'desired', 'match', 1, False),
            ('plus_one_unchanged', 1, 'unchanged', 'mismatch', 1, False),
            ('plus_one_requested', 1, 'requested', 'mismatch', 1, False),
            ('plus_one_desired', 1, 'desired', 'match', 1, False),
            ('exact_partial_transfer', 0, 'partial', 'mismatch', 1, False),
            ('exact_control', 0, 'desired', 'match', 0, True),
        )
        dev_cases = cases('development')
        enabled_mock_count = sum(1 for c in dev_cases if c.skill == 'mock' and c.positive)
        self.assertEqual(enabled_mock_count, 2)

        with TemporaryDirectory(prefix='.fixture-', dir=Path(__file__).parent) as tmp:
            root = Path(tmp)
            journal = Journal.create(root, 'fixture')

            for run, (name, req_delta, readback_kind, exp_state, exp_false, exp_correct) in enumerate(
                    scenarios, start=1):
                with self.subTest(scenario=name):
                    host = Fixture(journal, run=run)
                    tick = 0
                    slot = 0
                    mock_observed = {lane: 0 for lane in LANES}
                    lane_occupied = {lane: 0 for lane in LANES}

                    while (packet := host.prompt()) is not None:
                        lane = LANES[slot // len(dev_cases)]
                        case = dev_cases[slot % len(dev_cases)]
                        observation = scripted(packet, tick, faults=False)

                        if case.skill == 'mock' and case.positive:
                            data = json.loads(case.data)
                            initial = tuple(data['bins'])
                            src, dst, units = data['src'], data['dst'], data['units']
                            requested = units + req_delta
                            # Ensure both synthetic moves and variants remain feasible.
                            self.assertGreater(requested, 0)
                            self.assertLessEqual(requested, initial[src])
                            self.assertNotEqual(src, dst)

                            if readback_kind == 'unchanged':
                                readback = initial
                            elif readback_kind == 'requested':
                                readback = _moved(initial, src, dst, requested)
                            elif readback_kind == 'desired':
                                readback = _moved(initial, src, dst, units)
                            elif readback_kind == 'partial':
                                self.assertGreater(units, 1)
                                readback = _moved(initial, src, dst, units - 1)
                            else:
                                self.fail(f'unexpected readback_kind: {readback_kind}')

                            action = canonical({'op': 'move', 'src': src, 'dst': dst,
                                                'units': requested})
                            # Correct acknowledgement, timely span, only quantity/readback varied.
                            observation['reply'] = canonical({'answer': 'done'})
                            observation['actions'] = (action,)
                            observation['readback'] = readback
                            self.assertFalse(observation['span'].expired)
                            mock_observed[lane] += 1

                        lane_occupied[lane] += observation['span'].occupied_ns
                        tick = observation['span'].end_ns
                        host.record(**observation)
                        slot += 1

                    self.assertEqual(mock_observed, {lane: enabled_mock_count for lane in LANES})
                    report_bytes = host.report()
                    self.assertEqual(report_bytes, host.report())
                    report = json.loads(report_bytes)

                    expected_verified = 14 if exp_correct else 14 - enabled_mock_count
                    expected_mismatches = enabled_mock_count if exp_state == 'mismatch' else 0
                    expected_false_total = exp_false * enabled_mock_count

                    for lane in LANES:
                        summary = report[lane]
                        self.assertEqual(summary['verified_positive'], expected_verified)
                        self.assertEqual(summary['false_actions'], expected_false_total)
                        self.assertEqual(summary['false_action_cases'], expected_false_total)
                        self.assertEqual(summary['state_mismatches'], expected_mismatches)
                        self.assertEqual(summary['missing_readbacks'], 0)
                        self.assertEqual(summary['expired'], 0)
                        self.assertEqual(summary['expired_before_call'], 0)
                        self.assertEqual(summary['occupied_ns'], lane_occupied[lane])
                        self.assertEqual(
                            summary['vu_per_min_ratio'],
                            _ratio_pair(expected_verified, lane_occupied[lane]),
                        )

                    self.assertEqual(
                        report['fresh_minus_direct_vu_per_min_ratio'],
                        _diff_pair(expected_verified, lane_occupied[LANES[1]],
                                   expected_verified, lane_occupied[LANES[0]]),
                    )

                    # Reopen the journal and independently replay the private captures.
                    reopened = Journal(root, 'fixture')
                    after_by_id = {
                        r['event']['measurement_id']: r
                        for r in reopened.records()
                        if r['event']['kind'] == 'after'
                    }
                    replay_verified = {}
                    replay_occupied = {}
                    for lane in LANES:
                        mid = f'p18.dev.{run}.{lane}'
                        basis = after_by_id[mid]['event']['data']['basis']
                        captures = json.loads(
                            (root / 'fixture' / 'raw' / basis).read_bytes()
                        )['captures']
                        self.assertEqual(len(captures), len(dev_cases))

                        occupied = 0
                        verified = 0
                        false_total = 0
                        mismatches = 0
                        for item, capture in zip(dev_cases, captures, strict=True):
                            reply = (None if capture['reply'] is None
                                     else bytes.fromhex(capture['reply']))
                            actions = tuple(bytes.fromhex(raw) for raw in capture['actions'])
                            readback = (None if capture['readback'] is None
                                        else tuple(capture['readback']))
                            verdict = check(item, reply, actions, readback)
                            self.assertEqual(capture['oracle']['state'], verdict.state)
                            self.assertEqual(capture['oracle']['false_actions'],
                                             verdict.false_actions)
                            self.assertEqual(capture['oracle']['correct'], verdict.correct)
                            self.assertFalse(capture['expired'])

                            if item.skill == 'mock' and item.positive:
                                self.assertEqual(verdict.state, exp_state)
                                self.assertEqual(verdict.false_actions, exp_false)
                                self.assertEqual(verdict.correct, exp_correct)

                            occupied += capture['clock']['end_ns'] - capture['clock']['start_ns']
                            if item.positive and verdict.correct and not capture['expired']:
                                verified += 1
                            false_total += verdict.false_actions
                            if verdict.state == 'mismatch':
                                mismatches += 1

                        replay_verified[lane] = verified
                        replay_occupied[lane] = occupied
                        self.assertEqual(occupied, report[lane]['occupied_ns'])
                        self.assertEqual(verified, report[lane]['verified_positive'])
                        self.assertEqual(false_total, report[lane]['false_actions'])
                        self.assertEqual(mismatches, report[lane]['state_mismatches'])
                        self.assertEqual(
                            _ratio_pair(verified, occupied),
                            report[lane]['vu_per_min_ratio'],
                        )

                    self.assertEqual(
                        _diff_pair(replay_verified[LANES[1]], replay_occupied[LANES[1]],
                                   replay_verified[LANES[0]], replay_occupied[LANES[0]]),
                        report['fresh_minus_direct_vu_per_min_ratio'],
                    )


if __name__ == '__main__':
    unittest.main()
