import copy
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'device-lab' / 'scripts'))
from search import search, validate_plan, verify_report


class FakeClock:
    def __init__(self):
        self.value = 0

    def __call__(self):
        self.value += 1
        return self.value


class MemoryRunner:
    def __init__(self):
        self.calls = []

    def __call__(self, config, split, seed, timeout):
        self.calls.append((copy.deepcopy(config), split, seed, timeout))
        return dict(elapsed_ns=100, correct=1, total=1, peak_bytes=10,
                    effective=copy.deepcopy(config), case_digest='a' * 64,
                    restored=True, details={})


def bounded_plan():
    # Deliberately construct the mappings in different orders. Every axis has
    # the maximum value count; the fixed axis still consumes an axis slot.
    names = ['z_fixed', 'scheduler', 'engine', 'variant', 'model', 'quantization',
             'precision', 'context', 'memory', 'affinity', 'nice_delta',
             'address_mib', 'axis_l', 'axis_k', 'axis_j', 'axis_i']
    base = {name: 0 for name in names}
    base['z_fixed'] = 99
    space = {name: ([99] if name == 'z_fixed' else list(range(32)))
             for name in reversed(names)}
    return base, space


class SearchPlanLimitTests(unittest.TestCase):
    def test_maximum_plan_and_128_trial_coverage_are_replayable(self):
        base, space = bounded_plan()
        validate_plan(base, space, 128, 3600, 128, 1, 2**63 - 1,
                      strategy='coverage')
        runner = MemoryRunner()
        events = []
        report = search(base, space, runner, strategy='coverage', max_trials=128,
                        seconds=3600, plateau=128, min_gain_pct=1,
                        max_peak_bytes=10, clock=FakeClock(), on_event=events.append)

        self.assertEqual(len(report['trials']), 128)
        self.assertEqual(report['stop'], 'plateau')
        self.assertEqual(events, report['events'])
        # Priority ties are alphabetical and the cursor rotates after each
        # selected axis. The expected sequence is derived without report data.
        priority = {'engine': 0, 'variant': 1, 'model': 1, 'quantization': 2,
                    'precision': 2, 'context': 3, 'memory': 4, 'affinity': 7,
                    'scheduler': 7, 'nice_delta': 7, 'address_mib': 7}
        axes = sorted(space, key=lambda key: (priority.get(key, 5), key))
        choices = {key: [v for v in space[key] if v != base[key]] for key in axes}
        cursor = 0
        offsets = {key: 0 for key in axes}
        expected = []
        for _ in range(128):
            for step in range(len(axes)):
                key = axes[(cursor + step) % len(axes)]
                if offsets[key] < len(choices[key]):
                    expected.append((key, choices[key][offsets[key]]))
                    offsets[key] += 1
                    cursor = (axes.index(key) + 1) % len(axes)
                    break
        actual = [(t['candidate'] and next(k for k in base
                                           if t['candidate'][k] != t['before'][k]),
                   next(t['candidate'][k] for k in base
                        if t['candidate'][k] != t['before'][k]))
                  for t in report['trials']]
        self.assertEqual(actual, expected)
        self.assertEqual(len(runner.calls), 1 + 128 * 2)
        self.assertEqual([t['reason'] for t in report['trials']],
                         ['insufficient_gain'] * 128)
        for key in axes:
            row = report['coverage'][key]
            self.assertEqual(row['fixed'], key == 'z_fixed')
            self.assertEqual(row['candidate_count'], offsets[key])
            self.assertEqual(row['attempted'], choices[key][:offsets[key]])
            self.assertEqual(row['deferred'], [dict(value=v, reason='plateau')
                                                 for v in choices[key][offsets[key]:]])
        encoded = json.loads(json.dumps(report, sort_keys=True))
        self.assertTrue(verify_report(encoded))
        changed_plan = copy.deepcopy(encoded)
        changed_plan['plan']['space']['engine'][1] = 1000
        self.assertFalse(verify_report(changed_plan))
        changed_coverage = copy.deepcopy(encoded)
        changed_coverage['coverage']['engine']['attempted'].pop()
        self.assertFalse(verify_report(changed_coverage))

    def test_bounds_duplicates_types_and_baseline_membership(self):
        base, space = bounded_plan()
        args = (128, 3600, 128, 1, 2**63 - 1)
        validate_plan(base, space, *args, strategy='coverage')
        with self.assertRaises(ValueError):
            validate_plan(base, space, 129, 3600, 128, 1, 2**63 - 1,
                          strategy='coverage')
        cases = []
        too_many_axes = copy.deepcopy(base); too_many_axes['extra'] = 0
        too_many_space = copy.deepcopy(space); too_many_space['extra'] = [0]
        cases.append((too_many_axes, too_many_space))
        too_many_values = copy.deepcopy(space); too_many_values['engine'] = list(range(33))
        cases.append((base, too_many_values))
        duplicate = copy.deepcopy(space); duplicate['engine'] = [0, 1, 1]
        cases.append((base, duplicate))
        bool_int = copy.deepcopy(space); bool_int['engine'] = [False, 1]
        cases.append((base, bool_int))
        absent = copy.deepcopy(space); absent['engine'] = [1, 2]
        cases.append((base, absent))
        long_key_base = dict(base); long_key_base['k' * 65] = 0
        long_key_space = dict(space); long_key_space['k' * 65] = [0]
        cases.append((long_key_base, long_key_space))
        long_value_base = dict(base); long_value_base['engine'] = 'x' * 129
        long_value_space = dict(space); long_value_space['engine'] = ['x' * 129]
        cases.append((long_value_base, long_value_space))
        for candidate_base, candidate_space in cases:
            with self.subTest(keys=len(candidate_base), engine=candidate_space.get('engine')):
                with self.assertRaises(ValueError):
                    validate_plan(candidate_base, candidate_space, *args,
                                  strategy='coverage')

    def test_invalid_search_plans_fail_before_callbacks(self):
        base = {'x': 1}
        bad_spaces = ([1, 1], [True, 1], [2])
        for values in bad_spaces:
            runner = MemoryRunner()
            events = []
            with self.subTest(values=values):
                with self.assertRaises(ValueError):
                    search(base, {'x': values}, runner, clock=FakeClock(),
                           on_event=events.append)
                self.assertEqual(runner.calls, [])
                self.assertEqual(events, [])


if __name__ == '__main__':
    unittest.main()
