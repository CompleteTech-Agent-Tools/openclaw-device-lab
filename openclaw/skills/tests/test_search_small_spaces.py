"""Exhaustive small-space checks for the coverage search stopping rule.

All runners, clocks and digests in this module are synthetic and deterministic.
No real worker, model, network or production policy is exercised.
"""
import copy
import hashlib
import itertools
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'device-lab' / 'scripts'))
from search import search, verify_report


class _Ticks:
    def __init__(self, start=10, step=1):
        self._value = start
        self._step = step

    def __call__(self):
        value = self._value
        self._value += self._step
        return value


def _canon(config):
    return tuple(sorted(config.items()))


def _all_configs(space):
    keys = list(space)
    return [dict(zip(keys, values)) for values in itertools.product(*(space[k] for k in keys))]


def _one_coord_neighbors(config, space):
    """Derive Hamming-distance-1 neighbours independently from the Cartesian product."""
    target = _canon(config)
    neighbors = set()
    for other in _all_configs(space):
        cand = _canon(other)
        if cand == target:
            continue
        diffs = sum(1 for k in space if other[k] != config[k])
        if diffs == 1:
            neighbors.add(cand)
    return neighbors


def _digest(label):
    return hashlib.sha256(label.encode('utf-8')).hexdigest()


def _make_table_runner(cost_table, *, confirm_cost_table=None):
    """Create a deterministic runner backed by an explicit config->elapsed_ns table."""
    calls = []

    def runner(config, split, seed, timeout_s):
        key = _canon(config)
        calls.append((copy.deepcopy(config), split, seed, timeout_s))
        table = (confirm_cost_table
                 if confirm_cost_table is not None and split.startswith('confirm-')
                 else cost_table)
        return dict(
            elapsed_ns=table[key],
            correct=4,
            total=4,
            peak_bytes=1024,
            effective=copy.deepcopy(config),
            case_digest=_digest(f'{split}:{seed}'),
            restored=True,
            details={},
        )

    return runner, calls


class CoverageSmallSpaceTests(unittest.TestCase):
    def _assert_invariants(self, report, calls, base, space, *, min_gain_pct):
        """Check coverage invariants from the Cartesian product and actual dispatch log."""
        fixed_axes = [axis for axis, values in space.items() if len(values) == 1]

        # Every dispatched runner call matches the recorded before events and preserves fixed axes.
        before_events = [e for e in report['events'] if e['kind'] == 'before']
        self.assertEqual(len(calls), len(before_events))
        for (cfg, split, seed, _timeout), ev in zip(calls, before_events):
            self.assertEqual((cfg, split, seed), (ev['config'], ev['split'], ev['seed']))
            for axis in fixed_axes:
                self.assertEqual(cfg[axis], base[axis])

        # Track actually dispatched candidate configs per trial (new trials only).
        dispatched_candidates = []
        dispatched_by_trial = {}
        for ev in before_events:
            if ev['trial'] >= 1 and ev['lane'] == 'candidate':
                dispatched_by_trial.setdefault(ev['trial'], []).append(_canon(ev['config']))

        # No candidate is dispatched as a new trial twice.
        seen_candidates = set()
        incumbent = copy.deepcopy(base)
        for trial in report['trials']:
            num = trial['number']
            cand = _canon(trial['candidate'])
            self.assertNotIn(cand, seen_candidates)
            seen_candidates.add(cand)
            dispatched_candidates.append(cand)

            # Candidate was actually dispatched to the runner on this trial.
            self.assertIn(num, dispatched_by_trial)
            self.assertTrue(all(c == cand for c in dispatched_by_trial[num]))

            # Trial starts at the running incumbent and moves exactly one coordinate.
            self.assertEqual(trial['before'], incumbent)
            self.assertIn(cand, _one_coord_neighbors(incumbent, space))

            # Fixed axes remain unchanged in every trial record.
            for axis in fixed_axes:
                self.assertEqual(trial['candidate'][axis], base[axis])
                self.assertEqual(trial['before'][axis], base[axis])
                self.assertEqual(trial['after'][axis], base[axis])

            # Only confirmed gains change the incumbent.
            if trial['decision'] == 'promote':
                self.assertEqual(trial['reason'], 'confirmed_gain')
                self.assertEqual(trial['after'], trial['candidate'])
                confirm_samples = [s for s in trial['samples']
                                   if s['split'] == f'confirm-{num}']
                self.assertEqual({s['lane'] for s in confirm_samples},
                                 {'candidate', 'incumbent'})
                for sample in confirm_samples:
                    self.assertEqual(sample['status'], 'ok')
                by_lane = {s['lane']: s['result'] for s in confirm_samples}
                self.assertEqual(by_lane['candidate']['case_digest'],
                                 by_lane['incumbent']['case_digest'])
                self.assertEqual(by_lane['candidate']['total'],
                                 by_lane['incumbent']['total'])
                self.assertLessEqual(
                    by_lane['candidate']['elapsed_ns'] * 100,
                    by_lane['incumbent']['elapsed_ns'] * (100 - min_gain_pct),
                )
                # Also verify all three dev pairs met the gain threshold.
                for seed in (17, 29, 43):
                    pair = {s['lane']: s['result'] for s in trial['samples']
                            if s['split'] == 'dev' and s['seed'] == seed}
                    self.assertEqual(set(pair), {'incumbent', 'candidate'})
                    self.assertLessEqual(
                        pair['candidate']['elapsed_ns'] * 100,
                        pair['incumbent']['elapsed_ns'] * (100 - min_gain_pct),
                    )
                incumbent = copy.deepcopy(trial['candidate'])
            else:
                self.assertNotEqual(trial['reason'], 'confirmed_gain')
                self.assertEqual(trial['after'], incumbent)

        # Reported incumbent matches the followed incumbent and preserves fixed axes.
        self.assertEqual(report['incumbent'], incumbent)
        for axis in fixed_axes:
            self.assertEqual(report['incumbent'][axis], base[axis])

        # Fixed-axis coverage metadata is clean.
        for axis in fixed_axes:
            meta = report['coverage'][axis]
            self.assertTrue(meta['fixed'])
            self.assertEqual(meta['candidate_count'], 0)
            self.assertEqual(meta['attempted'], [])
            self.assertEqual(meta['deferred'], [])

        visited = {_canon(base)} | set(dispatched_candidates)
        final_neighbors = _one_coord_neighbors(report['incumbent'], space)
        unvisited_neighbors = final_neighbors - visited

        if report['stop'] == 'space_exhausted':
            self.assertEqual(unvisited_neighbors, set())
        elif report['stop'] in ('plateau', 'trial_limit'):
            # Truncated runs checked here have unvisited neighbours remaining.
            self.assertTrue(len(unvisited_neighbors) > 0 or
                            len(report['trials']) == report['plan']['max_trials'])

        return visited, unvisited_neighbors

    def _assert_roundtrip_and_challenges(self, report):
        encoded = json.loads(json.dumps(report, sort_keys=True))
        self.assertTrue(verify_report(encoded))

        # Altering the terminal stop reason must fail replay verification.
        for replacement in ('space_exhausted', 'plateau', 'trial_limit', 'quarantine'):
            if replacement == encoded['stop']:
                continue
            altered = copy.deepcopy(encoded)
            altered['stop'] = replacement
            self.assertFalse(verify_report(altered), f'accepted stop={replacement}')

        # Altering the final incumbent must fail replay verification.
        altered = copy.deepcopy(encoded)
        first_axis = next(iter(altered['plan']['space']))
        alt_values = [v for v in altered['plan']['space'][first_axis]
                      if v != altered['incumbent'][first_axis]]
        if alt_values:
            altered['incumbent'][first_axis] = alt_values[0]
            self.assertFalse(verify_report(altered))

        # Altering the last trial decision / reason / after and decision event must fail.
        if encoded['trials']:
            last_idx = len(encoded['trials']) - 1
            for field, bad_value in (
                ('decision', 'reject' if encoded['trials'][last_idx]['decision'] == 'promote' else 'promote'),
                ('reason', 'insufficient_gain' if encoded['trials'][last_idx]['reason'] == 'confirmed_gain' else 'confirmed_gain'),
            ):
                altered = copy.deepcopy(encoded)
                altered['trials'][last_idx][field] = bad_value
                self.assertFalse(verify_report(altered))

            decision_events = [i for i, e in enumerate(encoded['events']) if e['kind'] == 'decision']
            altered = copy.deepcopy(encoded)
            last_ev = altered['events'][decision_events[-1]]
            last_ev['decision'] = 'stop' if last_ev['decision'] != 'stop' else 'promote'
            self.assertFalse(verify_report(altered))

        # Altering coverage deferred reason (when present) must fail replay verification.
        for axis, meta in encoded['coverage'].items():
            if meta['deferred']:
                altered = copy.deepcopy(encoded)
                altered['coverage'][axis]['deferred'][0]['reason'] = 'other_reason'
                self.assertFalse(verify_report(altered))
                break

    def test_two_axis_cost_tables_exhaustion_and_unvisited_distant_configs(self):
        base = {'a': 0, 'b': 0}
        space = {'a': [0, 1], 'b': [0, 1]}
        # (a, b) -> elapsed_ns: ties, local minima, synergy, multiple improving neighbours.
        tables = {
            'all_ties': {(0, 0): 100, (1, 0): 100, (0, 1): 100, (1, 1): 100},
            'local_min_at_base': {(0, 0): 100, (1, 0): 120, (0, 1): 120, (1, 1): 50},
            'synergy_via_b': {(0, 0): 100, (1, 0): 100, (0, 1): 80, (1, 1): 50},
            'synergy_via_a': {(0, 0): 100, (1, 0): 80, (0, 1): 100, (1, 1): 50},
            'two_improving_neighbors_b_better': {(0, 0): 100, (1, 0): 85, (0, 1): 60, (1, 1): 70},
            'two_improving_neighbors_additive': {(0, 0): 100, (1, 0): 80, (0, 1): 75, (1, 1): 55},
        }
        saw_unvisited_distant = False
        saw_revisited_prev_incumbent_neighbor = False

        for name, raw_table in tables.items():
            with self.subTest(table=name):
                table = {_canon({'a': a, 'b': b}): v for (a, b), v in raw_table.items()}
                runner, calls = _make_table_runner(table)
                report = search(base, space, runner, strategy='coverage',
                                clock=_Ticks(), max_trials=16, plateau=16,
                                min_gain_pct=5)
                self.assertEqual(report['stop'], 'space_exhausted')
                visited, unvisited_neighbors = self._assert_invariants(
                    report, calls, base, space, min_gain_pct=5)
                self.assertEqual(unvisited_neighbors, set())

                all_configs = {_canon(c) for c in _all_configs(space)}
                unvisited_far = all_configs - visited
                if unvisited_far:
                    saw_unvisited_distant = True
                    for cfg in unvisited_far:
                        self.assertGreaterEqual(
                            sum(1 for (k, v) in cfg if dict(cfg)[k] != report['incumbent'][k]),
                            2,
                        )

                # Check if a neighbor of the final incumbent was visited under an earlier incumbent.
                final_neighbors = _one_coord_neighbors(report['incumbent'], space)
                for trial in report['trials']:
                    if trial['before'] != report['incumbent']:
                        if _canon(trial['candidate']) in final_neighbors:
                            saw_revisited_prev_incumbent_neighbor = True

                self._assert_roundtrip_and_challenges(report)

        self.assertTrue(saw_unvisited_distant)
        self.assertTrue(saw_revisited_prev_incumbent_neighbor)

    def test_two_axis_with_three_values_enumerated_cost_tables(self):
        base = {'a': 0, 'b': 0}
        space = {'a': [0, 1, 2], 'b': [0, 1]}
        # Enumerate representative 3x2 cost tables covering ties, local minima,
        # promotion-dependent optima, and multiple improving neighbours.
        tables = [
            # All equal (flat plateau of ties)
            [100, 100, 100, 100, 100, 100],
            # Local minimum at base; distant global minimum unreachable in 1 step
            [100, 120, 120, 120, 50, 50],
            # b=1 unlocks a=2 which was slower at b=0
            [100, 95, 110, 80, 75, 40],
            # a=1 wins, then b=1 wins from a=1; a=2 is slower under both
            [100, 80, 105, 100, 60, 110],
            # Multiple improving neighbours from base; tie between a=1 and a=2
            [100, 80, 80, 75, 65, 65],
            # Improvement just below min_gain_pct (5%) at base, unlocked after b=1
            [100, 96, 100, 85, 70, 90],
        ]
        coords = [(a, b) for a in (0, 1, 2) for b in (0, 1)]
        for idx, values in enumerate(tables):
            with self.subTest(table_index=idx):
                table = {_canon({'a': a, 'b': b}): v for (a, b), v in zip(coords, values)}
                runner, calls = _make_table_runner(table)
                report = search(base, space, runner, strategy='coverage',
                                clock=_Ticks(), max_trials=32, plateau=32,
                                min_gain_pct=5)
                self.assertEqual(report['stop'], 'space_exhausted')
                visited, unvisited_neighbors = self._assert_invariants(
                    report, calls, base, space, min_gain_pct=5)
                self.assertEqual(unvisited_neighbors, set())
                self.assertTrue(len(visited) <= len(coords))
                self._assert_roundtrip_and_challenges(report)

        # Explicitly verify the b=1-unlocks-a=2 case reaches (2, 1) and visits (2, 0) once.
        unlock_table = {_canon({'a': a, 'b': b}): v for (a, b), v in zip(coords, tables[2])}
        runner, calls = _make_table_runner(unlock_table)
        report = search(base, space, runner, strategy='coverage',
                        clock=_Ticks(), max_trials=32, plateau=32, min_gain_pct=5)
        self.assertEqual(report['incumbent'], {'a': 2, 'b': 1})
        self.assertEqual(report['stop'], 'space_exhausted')

    def test_three_axis_enumerated_cost_tables_including_fixed_axis(self):
        # 2x2x2 space (8 configs) and 2x2x1 space (with fixed axis 'fixed').
        configs_222 = list(itertools.product((0, 1), (0, 1), (0, 1)))
        # Deterministic collection of 3-axis cost tables exercising ties, local minima,
        # multiple improving neighbours, and multi-hop promotion chains.
        tables_222 = [
            # All ties
            [100] * 8,
            # Base is a strict local minimum; (1, 1, 1) is global minimum at distance 3
            [100, 110, 110, 50, 110, 50, 50, 20],
            # Only c=1 improves from base, then b=1 improves, then a=1 improves -> (1, 1, 1)
            [100, 80, 100, 60, 105, 95, 110, 40],
            # Multiple improving neighbours from base
            [100, 85, 80, 65, 90, 70, 60, 50],
            # Chain through a=1 -> (1,1,0) -> (1,1,1); (0,0,1) loses first and is revisited
            [100, 110, 100, 100, 80, 75, 60, 40],
            # Ties combined with one sharp drop reachable only after two promotions
            [100, 100, 80, 60, 100, 100, 100, 30],
            # Earlier rejected neighbor (0,1,0) becomes neighbour of final incumbent (1,1,0)
            [100, 100, 110, 110, 80, 110, 50, 110],
            # Diagonal trap: both (1,0,0) and (0,1,0) improve, only one path reaches (1,1,1)
            [100, 100, 80, 80, 80, 40, 100, 20],
        ]
        base = {'engine': 0, 'model': 0, 'memory': 0}
        space = {'engine': [0, 1], 'model': [0, 1], 'memory': [0, 1]}
        saw_far_unvisited = False

        for idx, values in enumerate(tables_222):
            with self.subTest(space='2x2x2', table_index=idx):
                table = {
                    _canon({'engine': e, 'model': m, 'memory': mem}): v
                    for (e, m, mem), v in zip(configs_222, values)
                }
                runner, calls = _make_table_runner(table)
                report = search(base, space, runner, strategy='coverage',
                                clock=_Ticks(), max_trials=64, plateau=64,
                                min_gain_pct=5)
                self.assertEqual(report['stop'], 'space_exhausted')
                visited, unvisited_neighbors = self._assert_invariants(
                    report, calls, base, space, min_gain_pct=5)
                self.assertEqual(unvisited_neighbors, set())
                all_cfgs = {_canon(c) for c in _all_configs(space)}
                if all_cfgs - visited:
                    saw_far_unvisited = True
                self._assert_roundtrip_and_challenges(report)

        self.assertTrue(saw_far_unvisited)

        # Fixed third axis stays unchanged across all dispatches and records.
        fixed_base = {'engine': 0, 'model': 0, 'fixed': 7}
        fixed_space = {'engine': [0, 1], 'model': [0, 1], 'fixed': [7]}
        fixed_table = {
            _canon({'engine': 0, 'model': 0, 'fixed': 7}): 100,
            _canon({'engine': 1, 'model': 0, 'fixed': 7}): 105,
            _canon({'engine': 0, 'model': 1, 'fixed': 7}): 80,
            _canon({'engine': 1, 'model': 1, 'fixed': 7}): 50,
        }
        runner, calls = _make_table_runner(fixed_table)
        report = search(fixed_base, fixed_space, runner, strategy='coverage',
                        clock=_Ticks(), max_trials=32, plateau=32, min_gain_pct=5)
        self.assertEqual(report['stop'], 'space_exhausted')
        self.assertEqual(report['incumbent'], {'engine': 1, 'model': 1, 'fixed': 7})
        self._assert_invariants(report, calls, fixed_base, fixed_space, min_gain_pct=5)
        self._assert_roundtrip_and_challenges(report)

    def test_unconfirmed_dev_gain_does_not_change_incumbent(self):
        base = {'a': 0, 'b': 0}
        space = {'a': [0, 1], 'b': [0, 1]}
        # Both (1, 0) and (0, 1) look faster on dev, but confirmation rejects (1, 0).
        dev_table = {
            _canon({'a': 0, 'b': 0}): 100,
            _canon({'a': 1, 'b': 0}): 60,
            _canon({'a': 0, 'b': 1}): 70,
            _canon({'a': 1, 'b': 1}): 40,
        }
        confirm_table = {
            _canon({'a': 0, 'b': 0}): 100,
            _canon({'a': 1, 'b': 0}): 100,  # unconfirmed on holdout
            _canon({'a': 0, 'b': 1}): 70,   # confirmed on holdout
            _canon({'a': 1, 'b': 1}): 40,   # confirmed on holdout
        }
        runner, calls = _make_table_runner(dev_table, confirm_cost_table=confirm_table)
        report = search(base, space, runner, strategy='coverage',
                        clock=_Ticks(), max_trials=16, plateau=16, min_gain_pct=5)
        self.assertEqual(report['stop'], 'space_exhausted')
        self.assertEqual(report['trials'][0]['candidate'], {'a': 1, 'b': 0})
        self.assertEqual(report['trials'][0]['decision'], 'reject')
        self.assertEqual(report['trials'][0]['reason'], 'insufficient_gain')
        self.assertEqual(report['trials'][0]['after'], base)
        self.assertEqual(report['incumbent'], {'a': 1, 'b': 1})
        self._assert_invariants(report, calls, base, space, min_gain_pct=5)
        self._assert_roundtrip_and_challenges(report)

    def test_truncated_runs_distinguish_plateau_and_trial_limit_from_exhaustion(self):
        base = {'a': 0, 'b': 0, 'c': 0}
        space = {'a': [0, 1, 2], 'b': [0, 1], 'c': [0, 1]}
        all_cfgs = _all_configs(space)
        # Flat tie table so every trial is a miss and limits trigger predictably.
        tie_table = {_canon(cfg): 100 for cfg in all_cfgs}

        # Trial limit of 0 stops before exploring any neighbour.
        runner0, calls0 = _make_table_runner(tie_table)
        zero = search(base, space, runner0, strategy='coverage',
                      clock=_Ticks(), max_trials=0, plateau=5, min_gain_pct=5)
        self.assertEqual(zero['stop'], 'trial_limit')
        _, unvisited0 = self._assert_invariants(zero, calls0, base, space, min_gain_pct=5)
        self.assertEqual(len(unvisited0), 4)
        self._assert_roundtrip_and_challenges(zero)

        # Trial limit mid-search stops with unvisited neighbours remaining.
        runner_tl, calls_tl = _make_table_runner(tie_table)
        trial_limited = search(base, space, runner_tl, strategy='coverage',
                               clock=_Ticks(), max_trials=2, plateau=10, min_gain_pct=5)
        self.assertEqual(trial_limited['stop'], 'trial_limit')
        self.assertEqual(len(trial_limited['trials']), 2)
        _, unvisited_tl = self._assert_invariants(
            trial_limited, calls_tl, base, space, min_gain_pct=5)
        self.assertEqual(len(unvisited_tl), 2)
        self._assert_roundtrip_and_challenges(trial_limited)

        # Plateau limit stops with unvisited neighbours remaining even when trial budget remains.
        runner_pl, calls_pl = _make_table_runner(tie_table)
        plateaued = search(base, space, runner_pl, strategy='coverage',
                           clock=_Ticks(), max_trials=10, plateau=2, min_gain_pct=5)
        self.assertEqual(plateaued['stop'], 'plateau')
        self.assertEqual(len(plateaued['trials']), 2)
        _, unvisited_pl = self._assert_invariants(
            plateaued, calls_pl, base, space, min_gain_pct=5)
        self.assertEqual(len(unvisited_pl), 2)
        self._assert_roundtrip_and_challenges(plateaued)

        # When plateau and max_trials tie on the same miss, plateau wins.
        runner_tie, calls_tie = _make_table_runner(tie_table)
        tied = search(base, space, runner_tie, strategy='coverage',
                      clock=_Ticks(), max_trials=2, plateau=2, min_gain_pct=5)
        self.assertEqual(tied['stop'], 'plateau')
        self.assertEqual(len(tied['trials']), 2)
        _, unvisited_tie = self._assert_invariants(
            tied, calls_tie, base, space, min_gain_pct=5)
        self.assertEqual(len(unvisited_tie), 2)
        self._assert_roundtrip_and_challenges(tied)

        # With sufficient budget, the same space exhausts all 4 neighbours of base.
        runner_ex, calls_ex = _make_table_runner(tie_table)
        exhausted = search(base, space, runner_ex, strategy='coverage',
                           clock=_Ticks(), max_trials=10, plateau=10, min_gain_pct=5)
        self.assertEqual(exhausted['stop'], 'space_exhausted')
        self.assertEqual(len(exhausted['trials']), 4)
        _, unvisited_ex = self._assert_invariants(
            exhausted, calls_ex, base, space, min_gain_pct=5)
        self.assertEqual(unvisited_ex, set())
        self._assert_roundtrip_and_challenges(exhausted)

    def test_classic_search_not_altered_and_rejected_neighbor_is_not_retried_in_coverage(self):
        base = {'a': 0, 'b': 0}
        space = {'a': [0, 1], 'b': [0, 1]}
        table = {
            _canon({'a': 0, 'b': 0}): 100,
            _canon({'a': 1, 'b': 0}): 120,  # loses first
            _canon({'a': 0, 'b': 1}): 80,   # wins
            _canon({'a': 1, 'b': 1}): 50,   # wins after b=1
        }
        cov_runner, cov_calls = _make_table_runner(table)
        cov = search(base, space, cov_runner, strategy='coverage',
                     clock=_Ticks(), max_trials=16, plateau=16, min_gain_pct=5)
        self.assertEqual(cov['stop'], 'space_exhausted')
        self.assertEqual(cov['incumbent'], {'a': 1, 'b': 1})
        self._assert_invariants(cov, cov_calls, base, space, min_gain_pct=5)
        self._assert_roundtrip_and_challenges(cov)

        # Classic search still omits strategy/coverage fields and replays cleanly.
        cls_runner, _ = _make_table_runner(table)
        cls = search(base, space, cls_runner, clock=_Ticks(), max_trials=16, plateau=16)
        self.assertNotIn('strategy', cls['plan'])
        self.assertNotIn('coverage', cls)
        self.assertTrue(verify_report(json.loads(json.dumps(cls, sort_keys=True))))


if __name__ == '__main__':
    unittest.main()
