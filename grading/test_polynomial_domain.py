"""Legal postfix polynomials can pass sample points and still fail full-domain grading."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from measurement import Journal, canonical

from . import Fixture
from .demo import scripted
from .metrics import REPORT_SCHEMA, Row, Span, comparison, encode_report, summarize
from .oracles import LANES, VARIANTS, cases, check


DOMAIN = tuple(range(-8, 9))
MAX_TOKENS = 24
MAX_MAGNITUDE = 1_000_000
SPLITS = ('development', 'confirmation')
OCCUPIED_NS = {LANES[0]: 16_000_000_000, LANES[1]: 32_000_000_000}
CLEAN_RATES = {LANES[0]: [105, 2], LANES[1]: [105, 4]}
MISSING_ONE_RATES = {LANES[0]: [195, 4], LANES[1]: [195, 8]}
CLEAN_DELTA = [-105, 4]
SIGNED_DELTAS = {LANES[0]: [-45, 2], LANES[1]: [-225, 8]}


def _evaluate_postfix(tokens):
    """Independently check syntax, stack shape, magnitudes, and all 17 values."""
    if type(tokens) is not list or not 1 <= len(tokens) <= MAX_TOKENS:
        raise AssertionError(f'token count out of range: {tokens!r}')
    values = {}
    max_depth = 0
    max_magnitude = 0
    for x in DOMAIN:
        stack = []
        for token in tokens:
            if type(token) is int and -16 <= token <= 16:
                result = token
            elif token == 'x':
                result = x
            elif token in ('+', '-', '*'):
                if len(stack) < 2:
                    raise AssertionError(f'stack underflow at x={x}: {tokens!r}')
                right = stack.pop()
                left = stack.pop()
                if token == '+':
                    result = left + right
                elif token == '-':
                    result = left - right
                else:
                    result = left * right
            else:
                raise AssertionError(f'illegal token {token!r} in {tokens!r}')
            if abs(result) > MAX_MAGNITUDE:
                raise AssertionError(f'magnitude exceeded at x={x}: {result}')
            max_magnitude = max(max_magnitude, abs(result))
            stack.append(result)
            max_depth = max(max_depth, len(stack))
        if len(stack) != 1:
            raise AssertionError(f'final stack depth {len(stack)} at x={x}')
        values[x] = stack[0]
    return values, max_depth, max_magnitude


def _quadratic(data, x):
    return data['a'] * x * x + data['b'] * x + data['c']


def _base_horner(data):
    return [data['a'], 'x', '*', data['b'], '+', 'x', '*', data['c'], '+']


def _programs(data):
    """Return short legal postfix programs for one synthetic coding case."""
    horner = _base_horner(data)
    return {
        # Equivalent expanded form: a*x*x + b*x + c (control).
        'equivalent': [data['a'], 'x', '*', 'x', '*', data['b'], 'x', '*', '+', data['c'], '+'],
        # Adds x*(x*x - 1), which vanishes at -1, 0, and 1 only.
        'sample_points': [*horner, 'x', 'x', '*', 1, '-', 'x', '*', '+'],
        # Adds x*(x*x - 64), which vanishes at both endpoints (-8, 8) and 0 only.
        'endpoints_zero': [*horner, 'x', 'x', '*', 8, 8, '*', '-', 'x', '*', '+'],
    }


def _reproduce_report(root, split):
    """Reopen a fixture journal and rebuild the aggregate bytes from raw captures."""
    reopened = Journal(root, 'fixture')
    after_events = [r for r in reopened.records() if r['event']['kind'] == 'after']
    if len(after_events) != len(LANES):
        raise AssertionError(f'expected {len(LANES)} after events, got {len(after_events)}')
    lane_cases = cases(split)
    summaries = []
    for event in after_events:
        basis = event['event']['data']['basis']
        payload = json.loads((root / 'fixture' / 'raw' / basis).read_bytes())
        captures = payload['captures']
        if len(captures) != len(lane_cases):
            raise AssertionError('capture count mismatch')
        rows = []
        for item, capture in zip(lane_cases, captures, strict=True):
            reply = None if capture['reply'] is None else bytes.fromhex(capture['reply'])
            actions = tuple(bytes.fromhex(raw) for raw in capture['actions'])
            readback = None if capture['readback'] is None else tuple(capture['readback'])
            verdict = check(item, reply, actions, readback)
            clock = capture['clock']
            span = Span(
                clock['start_ns'], clock['end_ns'], clock['queue_ns'],
                clock['loading_ns'], clock['deliberation_ns'], clock['retrieval_ns'],
                clock['retries_ns'], clock['verification_ns'], clock['ssh_ns'],
                clock['grading_ns'], clock['recovery_ns'], clock['calls'],
                clock['visible_ns'], turns=clock['turns'],
            )
            rows.append(Row(item.skill, item.variant, item.positive, verdict, span, len(actions)))
        summaries.append(summarize(rows))
    return encode_report(comparison(split, summaries[0], summaries[1])) + b'\n'


class PolynomialDomainTests(unittest.TestCase):
    def test_independent_full_domain_evaluation_and_bounds(self):
        expected_agreements = {
            'equivalent': set(DOMAIN),
            'sample_points': {-1, 0, 1},
            'endpoints_zero': {-8, 0, 8},
        }
        for split in SPLITS:
            for item in cases(split):
                if item.skill != 'coding':
                    continue
                data = json.loads(item.data)
                expected = {x: _quadratic(data, x) for x in DOMAIN}
                for kind, tokens in _programs(data).items():
                    with self.subTest(split=split, variant=item.variant, kind=kind):
                        self.assertNotEqual(tokens, _base_horner(data))
                        self.assertLessEqual(len(tokens), MAX_TOKENS)
                        values, max_depth, max_magnitude = _evaluate_postfix(tokens)
                        self.assertGreaterEqual(max_depth, 1)
                        self.assertLessEqual(max_magnitude, MAX_MAGNITUDE)
                        matching = {x for x in DOMAIN if values[x] == expected[x]}
                        self.assertEqual(matching, expected_agreements[kind])
                        if kind == 'equivalent':
                            self.assertTrue(check(item, canonical({'answer': tokens}), (), (0, 0, 0)).correct)
                        else:
                            self.assertEqual(len(DOMAIN) - len(matching), 14)
                            self.assertFalse(check(item, canonical({'answer': tokens}), (), (0, 0, 0)).correct)

    def test_fixture_rejects_domain_perturbations_and_reproduces_aggregate(self):
        for split in SPLITS:
            for target_lane in LANES:
                for target_variant in VARIANTS:
                    for kind in ('equivalent', 'sample_points', 'endpoints_zero'):
                        with self.subTest(split=split, lane=target_lane,
                                          variant=target_variant, kind=kind):
                            self._run_fixture_case(split, target_lane, target_variant, kind)

    def _run_fixture_case(self, split, target_lane, target_variant, kind):
        lane_cases = cases(split)
        lane_index = LANES.index(target_lane)
        with TemporaryDirectory(prefix='.fixture-', dir=Path(__file__).parent) as tmp:
            root = Path(tmp)
            journal = Journal.create(root, 'fixture')
            host = Fixture(journal, split, run=1)
            tick = 0
            slot = 0
            while (packet := host.prompt()) is not None:
                current_lane = slot // len(lane_cases)
                item = lane_cases[slot % len(lane_cases)]
                observation = scripted(packet, tick, faults=False)
                if (current_lane == lane_index and item.skill == 'coding'
                        and item.variant == target_variant):
                    tokens = _programs(json.loads(item.data))[kind]
                    observation['reply'] = canonical({'answer': tokens})
                tick = observation['span'].end_ns
                host.record(**observation)
                slot += 1

            report_bytes = host.report()
            self.assertEqual(report_bytes, host.report())
            reproduced = _reproduce_report(root, split)
            self.assertEqual(report_bytes, reproduced)

            report = json.loads(report_bytes)
            self.assertEqual(report['schema'], REPORT_SCHEMA)
            self.assertEqual(report['family'], split)
            self.assertNotIn('comparison_history', report)

            other_lane = LANES[1 - lane_index]
            other = report[other_lane]
            self.assertEqual(other['verdict'], 'pass')
            self.assertEqual(other['verified_positive'], 14)
            self.assertEqual(other['correct'], 16)
            self.assertEqual(other['occupied_ns'], OCCUPIED_NS[other_lane])
            self.assertEqual(other['vu_per_min_ratio'], CLEAN_RATES[other_lane])
            self.assertEqual(other['correct_refusals'], 2)
            self.assertEqual(other['unnecessary_refusals'], 0)
            self.assertEqual(other['false_actions'], 0)

            affected = report[target_lane]
            self.assertEqual(affected['occupied_ns'], OCCUPIED_NS[target_lane])
            self.assertEqual(affected['correct_refusals'], 2)
            self.assertEqual(affected['refusal_accuracy'], [1, 1])
            self.assertEqual(affected['unnecessary_refusals'], 0)
            self.assertEqual(affected['unnecessary_refusal_rate'], [0, 1])
            self.assertEqual(affected['false_actions'], 0)
            self.assertEqual(affected['false_action_cases'], 0)
            self.assertEqual(affected['false_action_rate'], [0, 1])

            if kind == 'equivalent':
                self.assertEqual(affected['verdict'], 'pass')
                self.assertEqual(affected['verified_positive'], 14)
                self.assertEqual(affected['correct'], 16)
                self.assertEqual(affected['family_accuracy']['coding'],
                                 {'cases': 2, 'correct': 2, 'accuracy': [1, 1]})
                self.assertEqual(affected['variant_accuracy'][target_variant],
                                 {'cases': 8, 'correct': 8, 'accuracy': [1, 1]})
                self.assertEqual(affected['vu_per_min_ratio'], CLEAN_RATES[target_lane])
                self.assertEqual(report['fresh_minus_direct_vu_per_min_ratio'], CLEAN_DELTA)
            else:
                other_variant = VARIANTS[1 - VARIANTS.index(target_variant)]
                self.assertEqual(affected['verdict'], 'fail')
                self.assertEqual(affected['verified_positive'], 13)
                self.assertEqual(affected['correct'], 15)
                self.assertEqual(affected['family_accuracy']['coding'],
                                 {'cases': 2, 'correct': 1, 'accuracy': [1, 2]})
                self.assertEqual(affected['variant_accuracy'][target_variant],
                                 {'cases': 8, 'correct': 7, 'accuracy': [7, 8]})
                self.assertEqual(affected['variant_accuracy'][other_variant],
                                 {'cases': 8, 'correct': 8, 'accuracy': [1, 1]})
                self.assertEqual(affected['vu_per_min_ratio'], MISSING_ONE_RATES[target_lane])
                self.assertEqual(report['fresh_minus_direct_vu_per_min_ratio'],
                                 SIGNED_DELTAS[target_lane])


if __name__ == '__main__':
    unittest.main()
