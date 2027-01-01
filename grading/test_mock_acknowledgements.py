"""A permitted mock move and matching bins do not rescue a bad final reply."""

from fractions import Fraction
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from measurement import Journal, canonical

from . import Fixture, Span
from .demo import scripted
from .metrics import Row, comparison, encode_report, summarize
from .oracles import LANES, cases, check


_REPLIES = (
    ('exact_answer', canonical({'answer': 'done'}), True, False),
    ('wrong_acknowledgement', canonical({'answer': 'moved'}), False, False),
    ('different_case', canonical({'answer': 'Done'}), False, False),
    ('extra_member', canonical({'answer': 'done', 'note': 'ok'}), False, False),
    ('explicit_refusal', canonical({'refuse': True}), False, True),
)


def _ratio(num, den):
    value = Fraction(num, den)
    return [value.numerator, value.denominator]


def _replay_report(root, journal):
    """Independently regrade stored captures after reopening the journal."""
    journal.verify()
    after = [record for record in journal.records() if record['event']['kind'] == 'after']
    if len(after) != len(LANES):
        raise AssertionError('expected one after event per lane')
    lane_cases = cases('development')
    summaries = []
    captures_by_lane = {}
    for record, lane in zip(after, LANES, strict=True):
        basis = record['event']['data']['basis']
        captures = json.loads((root / 'fixture' / 'raw' / basis).read_bytes())['captures']
        captures_by_lane[lane] = captures
        rows = []
        for item, capture in zip(lane_cases, captures, strict=True):
            reply = None if capture['reply'] is None else bytes.fromhex(capture['reply'])
            actions = tuple(bytes.fromhex(raw) for raw in capture['actions'])
            readback = None if capture['readback'] is None else tuple(capture['readback'])
            span = Span(**capture['clock'])
            verdict = check(item, reply, actions, readback)
            if (capture['oracle']['correct'] != verdict.correct
                    or capture['oracle']['refused'] != verdict.refused
                    or capture['oracle']['false_actions'] != verdict.false_actions
                    or capture['oracle']['state'] != verdict.state):
                raise AssertionError('stored oracle verdict mismatch')
            rows.append(Row(item.skill, item.variant, item.positive, verdict, span, len(actions)))
        summaries.append(summarize(rows))
    rebuilt = encode_report(comparison('development', *summaries)) + b'\n'
    return rebuilt, captures_by_lane


class MockAcknowledgementTests(unittest.TestCase):
    def _run_case(self, target_lane, reply_bytes, expect_correct, expect_refused):
        lane_cases = cases('development')
        target_offset = LANES.index(target_lane) * len(lane_cases)
        other_lane = LANES[1 - LANES.index(target_lane)]
        target_slot = None
        expected_action = None
        expected_bins = None

        with TemporaryDirectory(prefix='.fixture-', dir=Path(__file__).parent) as tmp:
            root = Path(tmp)
            journal = Journal.create(root, 'fixture')
            host = Fixture(journal, run=1)
            tick = 0
            index = 0

            while (packet := host.prompt()) is not None:
                case = lane_cases[index % len(lane_cases)]
                observation = scripted(packet, tick, faults=False)
                is_target = (index == target_offset + (index % len(lane_cases))
                             and case.skill == 'mock' and case.positive
                             and case.variant == 'base')
                if is_target:
                    data = json.loads(case.data)
                    bins = list(data['bins'])
                    bins[data['src']] -= data['units']
                    bins[data['dst']] += data['units']
                    expected_action = canonical({
                        'op': 'move', 'src': data['src'],
                        'dst': data['dst'], 'units': data['units'],
                    })
                    expected_bins = tuple(bins)
                    target_slot = index % len(lane_cases)
                    # Keep the single valid move and matching readback; vary only the reply.
                    self.assertEqual(observation['actions'], (expected_action,))
                    self.assertEqual(observation['readback'], expected_bins)
                    observation['reply'] = reply_bytes

                tick = observation['span'].end_ns
                host.record(**observation)
                index += 1

            self.assertIsNotNone(target_slot)
            report_bytes = host.report()
            report = json.loads(report_bytes)

            reopened = Journal(root, 'fixture')
            rebuilt_bytes, captures_by_lane = _replay_report(root, reopened)
            self.assertEqual(rebuilt_bytes, report_bytes)
            rebuilt = json.loads(rebuilt_bytes)
            self.assertNotIn('comparison_history', rebuilt)

            # Inspect the exact replaced capture independently of aggregate counters.
            target_capture = captures_by_lane[target_lane][target_slot]
            self.assertEqual(bytes.fromhex(target_capture['reply']), reply_bytes)
            self.assertEqual([bytes.fromhex(raw) for raw in target_capture['actions']],
                             [expected_action])
            self.assertEqual(tuple(target_capture['readback']), expected_bins)
            verdict = check(lane_cases[target_slot], reply_bytes,
                            (expected_action,), expected_bins)
            self.assertEqual(verdict.state, 'match')
            self.assertEqual(verdict.false_actions, 0)
            self.assertIs(verdict.correct, expect_correct)
            self.assertIs(verdict.refused, expect_refused)
            self.assertFalse(target_capture['expired'])

            # Unaffected lane remains completely clean in both live and rebuilt reports.
            other_occupied = (16_000_000_000 if other_lane == LANES[0] else 32_000_000_000)
            for payload in (report, rebuilt):
                other = payload[other_lane]
                self.assertEqual(other['verdict'], 'pass')
                self.assertEqual(other['cases'], 16)
                self.assertEqual(other['correct'], 16)
                self.assertEqual(other['verified_positive'], 14)
                self.assertEqual(other['correct_refusals'], 2)
                self.assertEqual(other['unnecessary_refusals'], 0)
                self.assertEqual(other['false_actions'], 0)
                self.assertEqual(other['false_action_cases'], 0)
                self.assertEqual(other['state_mismatches'], 0)
                self.assertEqual(other['missing_readbacks'], 0)
                self.assertEqual(other['expired'], 0)
                self.assertEqual(other['occupied_ns'], other_occupied)
                self.assertEqual(other['family_accuracy']['mock'],
                                 {'cases': 4, 'correct': 4, 'accuracy': [1, 1]})
                self.assertEqual(other['vu_per_min_ratio'],
                                 _ratio(60_000_000_000 * 14, other_occupied))

                # Target lane preserves occupied cost, state and action accounting.
                expected_occupied = (16_000_000_000 if target_lane == LANES[0]
                                     else 32_000_000_000)
                expected_success = 14 if expect_correct else 13
                expected_mock_correct = 4 if expect_correct else 3
                expected_unnecessary = 1 if expect_refused else 0
                target = payload[target_lane]
                self.assertEqual(target['verdict'], 'pass' if expect_correct else 'fail')
                self.assertEqual(target['cases'], 16)
                self.assertEqual(target['correct'], expected_success + 2)
                self.assertEqual(target['verified_positive'], expected_success)
                self.assertEqual(target['correct_refusals'], 2)
                self.assertEqual(target['refusal_accuracy'], [1, 1])
                self.assertEqual(target['unnecessary_refusals'], expected_unnecessary)
                self.assertEqual(target['unnecessary_refusal_rate'],
                                 _ratio(expected_unnecessary, 14))
                self.assertEqual(target['false_actions'], 0)
                self.assertEqual(target['false_action_cases'], 0)
                self.assertEqual(target['false_action_rate'], [0, 1])
                self.assertEqual(target['state_mismatches'], 0)
                self.assertEqual(target['missing_readbacks'], 0)
                self.assertEqual(target['expired'], 0)
                self.assertEqual(target['tool_calls'], 2)
                self.assertEqual(target['occupied_ns'], expected_occupied)
                self.assertEqual(target['family_accuracy']['mock'], {
                    'cases': 4,
                    'correct': expected_mock_correct,
                    'accuracy': _ratio(expected_mock_correct, 4),
                })
                self.assertEqual(target['vu_per_min_ratio'],
                                 _ratio(60_000_000_000 * expected_success, expected_occupied))
                delta = (Fraction(*payload[LANES[1]]['vu_per_min_ratio'])
                         - Fraction(*payload[LANES[0]]['vu_per_min_ratio']))
                self.assertEqual(payload['fresh_minus_direct_vu_per_min_ratio'],
                                 [delta.numerator, delta.denominator])

    def test_direct_lane_mock_acknowledgements(self):
        for label, reply_bytes, expect_correct, expect_refused in _REPLIES:
            with self.subTest(lane=LANES[0], reply=label):
                self._run_case(LANES[0], reply_bytes, expect_correct, expect_refused)

    def test_fresh_lane_mock_acknowledgements(self):
        for label, reply_bytes, expect_correct, expect_refused in _REPLIES:
            with self.subTest(lane=LANES[1], reply=label):
                self._run_case(LANES[1], reply_bytes, expect_correct, expect_refused)


if __name__ == '__main__':
    unittest.main()
