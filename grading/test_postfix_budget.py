"""End-to-end grading coverage for valid coding replies crossing the postfix token budget."""

from fractions import Fraction
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from measurement import Journal, canonical

from . import Fixture
from .demo import scripted
from .oracles import LANES, MAX_REPLY, VARIANTS, cases, check


_TOKEN_BUDGET = 24
_VALUE_LIMIT = 16
_INTERMEDIATE_LIMIT = 1_000_000
_X_RANGE = range(-8, 9)


def _extend_with_neutrals(expr, target_length):
    """Extend a valid postfix expression with neutral `0 +` pairs to target_length."""
    if len(expr) % 2 != 1 or target_length % 2 != 1 or target_length < len(expr):
        raise ValueError('binary postfix expressions must have odd length >= base length')
    pairs = (target_length - len(expr)) // 2
    return [*expr, *([0, '+'] * pairs)]


def _verify_postfix_independently(tokens, data):
    """Evaluate tokens without calling the oracle and assert full-domain equivalence."""
    assert type(tokens) is list
    assert len(tokens) % 2 == 1
    a, b, c = data['a'], data['b'], data['c']
    for x in _X_RANGE:
        stack = []
        for token in tokens:
            if type(token) is int and -_VALUE_LIMIT <= token <= _VALUE_LIMIT:
                value = token
            elif token == 'x':
                value = x
            elif token in ('+', '-', '*'):
                assert len(stack) >= 2
                right = stack.pop()
                left = stack.pop()
                if token == '+':
                    value = left + right
                elif token == '-':
                    value = left - right
                else:
                    value = left * right
            else:
                raise AssertionError(f'unexpected token: {token!r}')
            assert abs(value) <= _INTERMEDIATE_LIMIT
            stack.append(value)
        assert len(stack) == 1
        assert stack[0] == a * x * x + b * x + c


def _run_pair(journal, run, *, lane_index=None, variant=None, replacement_reply=None):
    """Execute one clean scripted development pair, optionally replacing one coding reply."""
    dev_cases = cases('development')
    host = Fixture(journal, run=run)
    tick = 0
    slot = 0
    original_reply = None
    replaced = False

    while (packet := host.prompt()) is not None:
        current_lane = slot // len(dev_cases)
        case = dev_cases[slot % len(dev_cases)]
        observation = scripted(packet, tick, faults=False)
        if (replacement_reply is not None
                and current_lane == lane_index
                and case.skill == 'coding'
                and case.variant == variant):
            original_reply = observation['reply']
            observation['reply'] = replacement_reply
            replaced = True
        tick = observation['span'].end_ns
        host.record(**observation)
        slot += 1

    if replacement_reply is not None:
        assert replaced
    report_bytes = host.report()
    return report_bytes, original_reply


def _regrade_run_afters(root, after_events):
    """Independently regrade the private captures for a pair of `after` events."""
    dev_cases = cases('development')
    results = {}
    for event, lane in zip(after_events, LANES, strict=True):
        basis = event['event']['data']['basis']
        captures = json.loads((root / 'fixture' / 'raw' / basis).read_bytes())['captures']
        lane_results = []
        for case, capture in zip(dev_cases, captures, strict=True):
            reply = None if capture['reply'] is None else bytes.fromhex(capture['reply'])
            actions = tuple(bytes.fromhex(raw) for raw in capture['actions'])
            readback = None if capture['readback'] is None else tuple(capture['readback'])
            verdict = check(case, reply, actions, readback)
            lane_results.append((case, capture, reply, verdict))
        results[lane] = lane_results
    return results


def _exact_ratio(numerator, denominator):
    value = Fraction(numerator, denominator)
    return [value.numerator, value.denominator]


class PostfixBudgetTests(unittest.TestCase):
    def _assert_budget_behavior(self, affected_lane_index, affected_variant):
        affected_lane = LANES[affected_lane_index]
        other_lane = LANES[1 - affected_lane_index]
        other_variant = VARIANTS[1 - VARIANTS.index(affected_variant)]

        dev_cases = cases('development')
        target_case = next(c for c in dev_cases
                           if c.skill == 'coding' and c.variant == affected_variant)
        target_data = json.loads(target_case.data)
        base_expr = [target_data['a'], 'x', '*', target_data['b'], '+',
                     'x', '*', target_data['c'], '+']
        expr_23 = _extend_with_neutrals(base_expr, 23)
        expr_25 = _extend_with_neutrals(base_expr, 25)

        self.assertEqual(len(expr_23), 23)
        self.assertEqual(len(expr_25), 25)
        self.assertEqual(len(expr_23) % 2, 1)
        self.assertEqual(len(expr_25) % 2, 1)
        self.assertLessEqual(len(expr_23), _TOKEN_BUDGET)
        self.assertGreater(len(expr_25), _TOKEN_BUDGET)

        _verify_postfix_independently(base_expr, target_data)
        _verify_postfix_independently(expr_23, target_data)
        _verify_postfix_independently(expr_25, target_data)

        reply_23 = canonical({'answer': expr_23})
        reply_25 = canonical({'answer': expr_25})
        self.assertLess(len(reply_23), MAX_REPLY)
        self.assertLess(len(reply_25), MAX_REPLY)

        with TemporaryDirectory(prefix='.fixture-', dir=Path(__file__).parent) as tmp:
            root = Path(tmp)
            journal = Journal.create(root, 'fixture')

            baseline_bytes, _ = _run_pair(journal, run=1)
            pass_23_bytes, orig_23 = _run_pair(
                journal, run=2, lane_index=affected_lane_index,
                variant=affected_variant, replacement_reply=reply_23)
            fail_25_bytes, orig_25 = _run_pair(
                journal, run=3, lane_index=affected_lane_index,
                variant=affected_variant, replacement_reply=reply_25)

            self.assertEqual(orig_23, canonical({'answer': base_expr}))
            self.assertEqual(orig_25, canonical({'answer': base_expr}))

            # Public aggregate reports must remain private and omit candidate replies.
            for blob in (pass_23_bytes, fail_25_bytes):
                self.assertNotIn(b'"answer"', blob)
                self.assertNotIn(reply_23, blob)
                self.assertNotIn(reply_25, blob)
                self.assertNotIn(canonical(expr_23), blob)
                self.assertNotIn(canonical(expr_25), blob)

            baseline = json.loads(baseline_bytes)
            pass_23 = json.loads(pass_23_bytes)
            fail_25 = json.loads(fail_25_bytes)

            # 23-token expression stays within budget and matches the clean baseline.
            self.assertEqual(pass_23_bytes, baseline_bytes)
            self.assertNotIn('comparison_history', pass_23)
            self.assertNotIn('comparison_history', fail_25)

            # 25-token expression fails only the selected coding case.
            self.assertEqual(fail_25[other_lane], baseline[other_lane])
            affected = fail_25[affected_lane]
            base_affected = baseline[affected_lane]

            self.assertEqual(affected['verdict'], 'fail')
            self.assertEqual(affected['cases'], 16)
            self.assertEqual(affected['correct'], 15)
            self.assertEqual(affected['accuracy'], _exact_ratio(15, 16))
            self.assertEqual(affected['positive'], 14)
            self.assertEqual(affected['verified_positive'], 13)

            # Family and variant credit drop by exactly one on the affected coding slot.
            self.assertEqual(affected['family_accuracy']['coding'],
                             {'cases': 2, 'correct': 1, 'accuracy': [1, 2]})
            for skill, stats in affected['family_accuracy'].items():
                if skill != 'coding':
                    self.assertEqual(stats, base_affected['family_accuracy'][skill])

            self.assertEqual(affected['variant_accuracy'][affected_variant],
                             {'cases': 8, 'correct': 7, 'accuracy': [7, 8]})
            self.assertEqual(affected['variant_accuracy'][other_variant],
                             {'cases': 8, 'correct': 8, 'accuracy': [1, 1]})

            # Exact useful rate and fresh-minus-direct delta reflect 13 verified positives.
            expected_affected_rate = _exact_ratio(60_000_000_000 * 13, base_affected['occupied_ns'])
            self.assertEqual(affected['vu_per_min_ratio'], expected_affected_rate)
            expected_delta = (Fraction(*fail_25[LANES[1]]['vu_per_min_ratio'])
                              - Fraction(*fail_25[LANES[0]]['vu_per_min_ratio']))
            self.assertEqual(fail_25['fresh_minus_direct_vu_per_min_ratio'],
                             [expected_delta.numerator, expected_delta.denominator])

            # Call counts, occupied time, refusals, and false actions remain unchanged.
            for field in (
                'calls', 'tool_calls', 'occupied_ns', 'phases',
                'negative', 'negative_failures', 'correct_refusals', 'refusal_accuracy',
                'unnecessary_refusals', 'unnecessary_refusal_rate',
                'false_actions', 'false_action_cases', 'false_action_rate',
                'state_mismatches', 'missing_readbacks',
                'expired', 'expired_before_call',
                'visible_ttft', 'occupied_latency',
            ):
                self.assertEqual(affected[field], base_affected[field], field)

            self.assertEqual(affected['calls_per_success'],
                             _exact_ratio(base_affected['calls'], 13))
            self.assertEqual(affected['tool_calls_per_success'],
                             _exact_ratio(base_affected['tool_calls'], 13))

            # Reopen the fixture journal and independently verify historical captures.
            reopened = Journal(root, 'fixture')
            after_events = [r for r in reopened.records() if r['event']['kind'] == 'after']
            self.assertEqual(len(after_events), 6)

            for run_index, expected_reply, expected_correct in (
                (0, canonical({'answer': base_expr}), True),
                (1, reply_23, True),
                (2, reply_25, False),
            ):
                pair_afters = after_events[run_index * 2:(run_index + 1) * 2]
                regraded = _regrade_run_afters(root, pair_afters)
                for lane in LANES:
                    for case, capture, reply, verdict in regraded[lane]:
                        self.assertEqual(capture['oracle']['correct'], verdict.correct)
                        self.assertEqual(capture['oracle']['refused'], verdict.refused)
                        self.assertEqual(capture['oracle']['false_actions'], verdict.false_actions)
                        self.assertEqual(capture['oracle']['state'], verdict.state)
                        if (lane == affected_lane and case.skill == 'coding'
                                and case.variant == affected_variant):
                            self.assertEqual(reply, expected_reply)
                            self.assertLess(len(reply), MAX_REPLY)
                            self.assertEqual(verdict.correct, expected_correct)
                            self.assertFalse(verdict.refused)
                            self.assertEqual(verdict.false_actions, 0)
                            self.assertEqual(verdict.state, 'match')
                        else:
                            self.assertTrue(verdict.correct)

            # A subsequent clean development run on the reopened journal passes
            # and leaves historical grading intact after another reopen.
            later_bytes, _ = _run_pair(reopened, run=4)
            self.assertEqual(later_bytes, baseline_bytes)
            self.assertNotIn('comparison_history', json.loads(later_bytes))

            reopened_again = Journal(root, 'fixture')
            all_afters = [r for r in reopened_again.records() if r['event']['kind'] == 'after']
            self.assertEqual(len(all_afters), 8)

            # Historical 25-token failure remains intact.
            hist_regraded = _regrade_run_afters(root, all_afters[4:6])
            for case, capture, reply, verdict in hist_regraded[affected_lane]:
                if case.skill == 'coding' and case.variant == affected_variant:
                    self.assertEqual(reply, reply_25)
                    self.assertFalse(verdict.correct)
                    self.assertFalse(capture['oracle']['correct'])

            # Subsequent run is fully valid.
            later_regraded = _regrade_run_afters(root, all_afters[6:8])
            for lane in LANES:
                for _, capture, _, verdict in later_regraded[lane]:
                    self.assertTrue(verdict.correct)
                    self.assertTrue(capture['oracle']['correct'])

    def test_direct_lane_postfix_budget_boundary(self):
        self._assert_budget_behavior(affected_lane_index=0, affected_variant='base')

    def test_fresh_lane_postfix_budget_boundary(self):
        self._assert_budget_behavior(affected_lane_index=1, affected_variant='perturbed')


if __name__ == '__main__':
    unittest.main()
