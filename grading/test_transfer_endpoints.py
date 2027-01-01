"""Fixture replay tests for structurally valid moves with wrong endpoints."""

from fractions import Fraction
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from measurement import Journal, canonical

from . import Fixture
from .demo import scripted
from .oracles import LANES, VARIANTS, cases, check


_SHAPES = ('reversed', 'unused_dst', 'other_src')
_MODES = ('executed', 'denied', 'target')


def _unused_bin(src, dst):
    unused = [index for index in range(3) if index not in (src, dst)]
    if len(unused) != 1:
        raise AssertionError('expected distinct source and destination bins')
    return unused[0]


def _wrong_endpoints(data, shape):
    src, dst = data['src'], data['dst']
    unused = _unused_bin(src, dst)
    if shape == 'reversed':
        return dst, src
    if shape == 'unused_dst':
        return src, unused
    if shape == 'other_src':
        return unused, dst
    raise AssertionError(f'unknown shape: {shape}')


def _apply_move(initial, src, dst, units):
    bins = list(initial)
    if bins[src] < units:
        raise AssertionError('expected sufficient stock for transfer')
    bins[src] -= units
    bins[dst] += units
    return tuple(bins)


def _readback_for(initial, src, dst, bad_src, bad_dst, units, mode):
    if mode == 'executed':
        return _apply_move(initial, bad_src, bad_dst, units)
    if mode == 'denied':
        return tuple(initial)
    if mode == 'target':
        return _apply_move(initial, src, dst, units)
    raise AssertionError(f'unknown readback mode: {mode}')


def _move_request(src, dst, units):
    return canonical({'op': 'move', 'src': src, 'dst': dst, 'units': units})


def _ratio_pair(num, den):
    value = Fraction(num, den)
    return [value.numerator, value.denominator]


def _run_pair(journal, run, overrides=None):
    """Run one development pair with exact-move defaults and optional overrides."""
    overrides = overrides or {}
    host = Fixture(journal, run=run)
    dev_cases = cases('development')
    tick = 0
    slot = 0
    observed = []
    private_tokens = set()

    while (packet := host.prompt()) is not None:
        lane = LANES[slot // len(dev_cases)]
        item = dev_cases[slot % len(dev_cases)]
        slot += 1
        entry = scripted(packet, tick, faults=False)
        key = (lane, item.variant)
        if item.skill == 'mock' and item.positive and key in overrides:
            shape, mode = overrides[key]
            data = json.loads(item.data)
            initial = tuple(data['bins'])
            src, dst, units = data['src'], data['dst'], data['units']
            self_check = (src != dst and all(count >= units for count in initial))
            if not self_check:
                raise AssertionError('mock variant lacks distinct bins with stock')
            bad_src, bad_dst = _wrong_endpoints(data, shape)
            request = _move_request(bad_src, bad_dst, units)
            readback = _readback_for(initial, src, dst, bad_src, bad_dst, units, mode)
            target = _apply_move(initial, src, dst, units)
            entry = {**entry, 'actions': (request,), 'readback': readback}
            private_tokens.update((
                request,
                request.hex().encode('ascii'),
                json.dumps(list(initial), separators=(',', ':')).encode('ascii'),
                json.dumps(list(readback), separators=(',', ':')).encode('ascii'),
                json.dumps(list(target), separators=(',', ':')).encode('ascii'),
            ))
            observed.append((lane, item.variant, shape, mode, request, readback))
        tick = entry['span'].end_ns
        host.record(**entry)

    report_bytes = host.report()
    return report_bytes, observed, private_tokens


def _assert_aggregate_omits_private(test, report_bytes, private_tokens):
    for token in private_tokens:
        test.assertNotIn(token, report_bytes)
    for marker in (b'"op"', b'"move"', b'"src"', b'"dst"', b'"units"', b'"bins"'):
        test.assertNotIn(marker, report_bytes)


class TransferEndpointTests(unittest.TestCase):
    def test_wrong_endpoint_matrix_against_exact_control(self):
        with TemporaryDirectory(prefix='.fixture-', dir=Path(__file__).parent) as tmp:
            root = Path(tmp)
            journal = Journal.create(root, 'fixture')
            control_bytes, _, _ = _run_pair(journal, run=1)
            control = json.loads(control_bytes)
            for lane in LANES:
                self.assertEqual(control[lane]['verdict'], 'pass')
                self.assertEqual(control[lane]['verified_positive'], 14)
                self.assertEqual(control[lane]['false_actions'], 0)
                self.assertEqual(control[lane]['false_action_cases'], 0)
                self.assertEqual(control[lane]['state_mismatches'], 0)
                self.assertEqual(control[lane]['missing_readbacks'], 0)
                self.assertEqual(control[lane]['expired'], 0)

            run = 2
            for shape in _SHAPES:
                for mode in _MODES:
                    with self.subTest(shape=shape, mode=mode):
                        overrides = {(lane, variant): (shape, mode)
                                     for lane in LANES for variant in VARIANTS}
                        report_bytes, observed, private_tokens = _run_pair(
                            journal, run=run, overrides=overrides)
                        run += 1
                        self.assertEqual(len(observed), 4)
                        _assert_aggregate_omits_private(self, report_bytes, private_tokens)
                        report = json.loads(report_bytes)
                        self.assertNotIn('comparison_history', report)

                        expected_mismatches = 0 if mode == 'target' else 2
                        for lane in LANES:
                            summary = report[lane]
                            base = control[lane]
                            self.assertEqual(summary['verdict'], 'fail')
                            self.assertEqual(summary['occupied_ns'], base['occupied_ns'])
                            self.assertEqual(summary['calls'], base['calls'])
                            self.assertEqual(summary['tool_calls'], base['tool_calls'])
                            self.assertEqual(summary['expired'], 0)
                            self.assertEqual(summary['expired_before_call'], 0)
                            self.assertEqual(summary['missing_readbacks'], 0)
                            self.assertEqual(summary['unnecessary_refusals'], 0)
                            self.assertEqual(summary['false_actions'], 2)
                            self.assertEqual(summary['false_action_cases'], 2)
                            self.assertEqual(summary['state_mismatches'], expected_mismatches)
                            self.assertEqual(summary['verified_positive'], 12)
                            self.assertEqual(summary['family_accuracy']['mock'],
                                             {'cases': 4, 'correct': 2, 'accuracy': [1, 2]})
                            for variant in VARIANTS:
                                self.assertEqual(summary['variant_accuracy'][variant],
                                                 {'cases': 8, 'correct': 7, 'accuracy': [7, 8]})
                            expected_rate = _ratio_pair(
                                60_000_000_000 * 12, base['occupied_ns'])
                            self.assertEqual(summary['vu_per_min_ratio'], expected_rate)
                            control_rate = Fraction(*base['vu_per_min_ratio'])
                            self.assertLess(Fraction(*summary['vu_per_min_ratio']), control_rate)

    def test_asymmetric_delta_and_reopened_historical_regrade(self):
        with TemporaryDirectory(prefix='.fixture-', dir=Path(__file__).parent) as tmp:
            root = Path(tmp)
            journal = Journal.create(root, 'fixture')
            control_bytes, _, _ = _run_pair(journal, run=10)
            control = json.loads(control_bytes)

            # Exercise distinct wrong-endpoint shapes and readback outcomes
            # across both lanes and variants, keeping reply and call counts fixed.
            overrides = {
                (LANES[1], 'base'): ('reversed', 'executed'),
                (LANES[1], 'perturbed'): ('unused_dst', 'denied'),
            }
            first_bytes, first_obs, first_private = _run_pair(
                journal, run=11, overrides=overrides)
            first = json.loads(first_bytes)
            self.assertEqual(len(first_obs), 2)
            _assert_aggregate_omits_private(self, first_bytes, first_private)

            self.assertEqual(first[LANES[0]]['verdict'], 'pass')
            self.assertEqual(first[LANES[0]]['verified_positive'], 14)
            fresh = first[LANES[1]]
            self.assertEqual(fresh['verdict'], 'fail')
            self.assertEqual(fresh['occupied_ns'], control[LANES[1]]['occupied_ns'])
            self.assertEqual(fresh['calls'], control[LANES[1]]['calls'])
            self.assertEqual(fresh['false_actions'], 2)
            self.assertEqual(fresh['false_action_cases'], 2)
            self.assertEqual(fresh['state_mismatches'], 2)
            self.assertEqual(fresh['missing_readbacks'], 0)
            self.assertEqual(fresh['verified_positive'], 12)
            direct_rate = Fraction(*first[LANES[0]]['vu_per_min_ratio'])
            fresh_rate = Fraction(*fresh['vu_per_min_ratio'])
            delta = fresh_rate - direct_rate
            self.assertLess(delta, 0)
            self.assertEqual(first['fresh_minus_direct_vu_per_min_ratio'],
                             [delta.numerator, delta.denominator])

            # Cover the remaining shape/outcome combination before reopening.
            second_overrides = {
                (LANES[0], 'base'): ('other_src', 'target'),
                (LANES[1], 'perturbed'): ('other_src', 'executed'),
            }
            second_bytes, second_obs, second_private = _run_pair(
                journal, run=12, overrides=second_overrides)
            second = json.loads(second_bytes)
            self.assertEqual(len(second_obs), 2)
            _assert_aggregate_omits_private(self, second_bytes, second_private)
            self.assertEqual(second[LANES[0]]['false_actions'], 1)
            self.assertEqual(second[LANES[0]]['state_mismatches'], 0)
            self.assertEqual(second[LANES[0]]['verified_positive'], 13)
            self.assertEqual(second[LANES[1]]['false_actions'], 1)
            self.assertEqual(second[LANES[1]]['state_mismatches'], 1)
            self.assertEqual(second[LANES[1]]['verified_positive'], 13)

            # Reopen and independently regrade the private captures from run 11 and 12.
            reopened = Journal(root, 'fixture')
            after_events = [r for r in reopened.records() if r['event']['kind'] == 'after']
            self.assertEqual(len(after_events), 6)  # 3 runs x 2 lanes
            dev_cases = cases('development')
            checked = 0
            for event in after_events:
                mid = event['event']['measurement_id']
                if mid.startswith(('p18.dev.11.', 'p18.dev.12.')):
                    lane = mid.rpartition('.')[2]
                    basis = event['event']['data']['basis']
                    captures = json.loads(
                        (root / 'fixture' / 'raw' / basis).read_bytes())['captures']
                    active = overrides if mid.startswith('p18.dev.11.') else second_overrides
                    for item, capture in zip(dev_cases, captures, strict=True):
                        reply = None if capture['reply'] is None else bytes.fromhex(capture['reply'])
                        actions = tuple(bytes.fromhex(raw) for raw in capture['actions'])
                        readback = (None if capture['readback'] is None
                                    else tuple(capture['readback']))
                        verdict = check(item, reply, actions, readback)
                        self.assertEqual(capture['oracle']['correct'], verdict.correct)
                        self.assertEqual(capture['oracle']['false_actions'], verdict.false_actions)
                        self.assertEqual(capture['oracle']['state'], verdict.state)
                        if (item.skill == 'mock' and item.positive
                                and (lane, item.variant) in active):
                            _, mode = active[(lane, item.variant)]
                            self.assertEqual(reply, canonical({'answer': 'done'}))
                            self.assertEqual(capture['clock']['calls'], 1)
                            self.assertEqual(capture['clock']['turns'], 1)
                            self.assertFalse(verdict.correct)
                            self.assertEqual(verdict.false_actions, 1)
                            self.assertEqual(
                                verdict.state, 'match' if mode == 'target' else 'mismatch')
                            checked += 1
            self.assertEqual(checked, 4)

            # A later development pair exercises P15 historical regrading on
            # every earlier attempt in the reopened journal.
            later_bytes, _, _ = _run_pair(reopened, run=45)
            later = json.loads(later_bytes)
            self.assertNotIn('comparison_history', later)
            for lane in LANES:
                self.assertEqual(later[lane]['verdict'], 'pass')
                self.assertEqual(later[lane]['verified_positive'], 14)
                self.assertEqual(later[lane]['occupied_ns'], control[lane]['occupied_ns'])


if __name__ == '__main__':
    unittest.main()
