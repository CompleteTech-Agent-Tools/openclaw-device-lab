import copy
import hashlib
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'device-lab' / 'scripts'))
from search import _search, search, verify_report
from tune import summary


class Ticks:
    def __init__(self, step=1):
        self.value = 0
        self.step = step
    def __call__(self):
        self.value += self.step
        return self.value


class SequenceClock:
    def __init__(self, values):
        self.values = iter(values)

    def __call__(self):
        return next(self.values)


class CountingRunner:
    def __init__(self):
        self.calls = []

    def __call__(self, config, split, seed, timeout_s):
        self.calls.append((config, split, seed, timeout_s))
        return runner(config, split, seed, timeout_s)


def runner(config, split, seed, timeout_s):
    return dict(elapsed_ns=80 if config['x'] == 2 else 100, correct=4, total=4,
                peak_bytes=100, effective=config, case_digest=hashlib.sha256(split.encode()).hexdigest(),
                restored=True, details={})


class SearchTests(unittest.TestCase):
    def run_search(self, fn=runner, **kwargs):
        return search({'x': 1}, {'x': [1, 2]}, fn, clock=Ticks(), **kwargs)

    def test_tune_summary_uses_only_complete_matching_pairs(self):
        # The search emits an alternating arm order and promotes x=2 after
        # confirmation. Durations are deterministic test inputs, not claims
        # about measured performance.
        def measured(config, split, seed, timeout):
            digest = hashlib.sha256(f'{split}:{seed}'.encode()).hexdigest()
            control = {('baseline', 17): 100, ('dev', 17): 100, ('dev', 29): 200, ('dev', 43): 300,
                       ('confirm-1', 101): 400}
            candidate = {('dev', 17): 50, ('dev', 29): 100, ('dev', 43): 150,
                         ('confirm-1', 101): 200}
            return dict(elapsed_ns=(control if config['x'] == 1 else candidate)[(split, seed)],
                        correct=4, total=4, peak_bytes=(120 if config['x'] == 1 else 140),
                        effective=config, case_digest=digest, restored=True,
                        details={'private_runner_note': 'must not escape'})

        report = self.run_search(measured, min_gain_pct=1)
        self.assertTrue(verify_report(json.loads(json.dumps(report))))
        trial = report['trials'][0]
        self.assertEqual([s['lane'] for s in trial['samples'][:4]],
                         ['incumbent', 'candidate', 'candidate', 'incumbent'])
        self.assertEqual(report['incumbent'], {'x': 2})

        # Add deliberately incomplete and mismatched evidence to exercise the
        # summary boundary itself. None of these arms may create a pair row.
        samples = trial['samples']
        orphan = copy.deepcopy(samples[0])
        orphan.update(split='dev', seed=707, lane='incumbent')
        samples.append(orphan)
        wrong_case_a, wrong_case_b = copy.deepcopy(samples[0]), copy.deepcopy(samples[1])
        wrong_case_a.update(split='dev', seed=708)
        wrong_case_b.update(split='dev', seed=708)
        wrong_case_b['result']['case_digest'] = hashlib.sha256(b'wrong').hexdigest()
        samples.extend((wrong_case_a, wrong_case_b))
        unequal_a, unequal_b = copy.deepcopy(samples[0]), copy.deepcopy(samples[1])
        unequal_a.update(split='dev', seed=709)
        unequal_b.update(split='dev', seed=709)
        unequal_b['result']['total'] = 3
        samples.extend((unequal_a, unequal_b))
        failed = copy.deepcopy(samples[0])
        failed.update(split='dev', seed=710, lane='candidate', status='runner_error',
                      result={'error': 'unavailable', 'restored': True})
        samples.append(failed)

        expected_pairs = [
            dict(split='dev', seed=17, cases=4, control_ns=100, candidate_ns=50,
                 control_peak_bytes=120, candidate_peak_bytes=140, saved_basis_points=5000),
            dict(split='dev', seed=29, cases=4, control_ns=200, candidate_ns=100,
                 control_peak_bytes=120, candidate_peak_bytes=140, saved_basis_points=5000),
            dict(split='dev', seed=43, cases=4, control_ns=300, candidate_ns=150,
                 control_peak_bytes=120, candidate_peak_bytes=140, saved_basis_points=5000),
            dict(split='confirm-1', seed=101, cases=4, control_ns=400, candidate_ns=200,
                 control_peak_bytes=120, candidate_peak_bytes=140, saved_basis_points=5000),
        ]
        summarized = summary(report)
        self.assertEqual(summarized['trials'][0]['pairs'], expected_pairs)
        self.assertEqual(summarized['baseline_correct_per_min_ratio'], [2_400_000_000, 1])
        self.assertEqual(summarized['recommendation'], {'x': 2})
        serialized = json.loads(json.dumps(summarized, sort_keys=True))
        self.assertEqual(summary(report), serialized)
        self.assertNotIn('private_runner_note', json.dumps(serialized))

        # Integer basis points retain a signed fractional slowdown without
        # rounding it into a gain or dropping the pair.
        slow = copy.deepcopy(report)
        slow_pair = next(s for s in slow['trials'][0]['samples']
                         if s['split'] == 'dev' and s['seed'] == 17 and s['lane'] == 'candidate')
        slow_pair['result']['elapsed_ns'] = 101
        self.assertEqual(summary(slow)['trials'][0]['pairs'][0]['saved_basis_points'], -100)

        # A failed confirmation is an unsafe stop and cannot recommend a
        # candidate, even when its development measurements were successful.
        def failed_confirmation(config, split, seed, timeout):
            result = measured(config, split, seed, timeout)
            if split.startswith('confirm-') and config['x'] == 2:
                raise RuntimeError('private confirmation detail')
            return result
        stopped = self.run_search(failed_confirmation)
        stop_summary = summary(json.loads(json.dumps(stopped)))
        self.assertEqual(stopped['stop'], 'quarantine')
        self.assertIsNone(stop_summary['recommendation'])
        self.assertNotIn('private confirmation detail', json.dumps(stop_summary))
        self.assertEqual(stop_summary, json.loads(json.dumps(stop_summary)))

    def test_tune_summary_tracks_promoted_incumbent_and_later_loss(self):
        elapsed = {1: 200, 2: 100, 3: 110}
        def measured(config, split, seed, timeout):
            return dict(elapsed_ns=elapsed[config['x']], correct=4, total=4,
                        peak_bytes=100 + config['x'], effective=config,
                        case_digest=hashlib.sha256(f'{split}:{seed}'.encode()).hexdigest(),
                        restored=True, details={'private': 'discard'})

        report = search({'x': 1}, {'x': [1, 2, 3]}, measured, strategy='coverage',
                        clock=Ticks(), max_trials=2)
        self.assertEqual([t['decision'] for t in report['trials']], ['promote', 'reject'])
        self.assertEqual(report['trials'][1]['before'], {'x': 2})
        summarized = summary(report)
        self.assertEqual(summarized['trials'][0]['pairs'][0]['control_ns'], 200)
        self.assertEqual(summarized['trials'][0]['pairs'][0]['candidate_ns'], 100)
        self.assertEqual(summarized['trials'][1]['pairs'][0]['control_ns'], 100)
        self.assertEqual(summarized['trials'][1]['pairs'][0]['candidate_ns'], 110)
        self.assertEqual(summarized['recommendation'], {'x': 2})
        self.assertEqual(summary(json.loads(json.dumps(report))),
                         json.loads(json.dumps(summarized, sort_keys=True)))

    def test_promotion_and_replay(self):
        events = []
        r = self.run_search(on_event=events.append)
        self.assertEqual(r['incumbent'], {'x': 2})
        self.assertEqual(r['trials'][0]['reason'], 'confirmed_gain')
        self.assertEqual(len(r['trials'][0]['samples']), 8)
        self.assertEqual(events, r['events'])
        self.assertTrue(verify_report(r))
        bad = copy.deepcopy(r)
        bad['trials'][0]['decision'] = 'reject'
        self.assertFalse(verify_report(bad))
        bad = copy.deepcopy(r)
        next(e for e in bad['events'] if e['kind'] == 'after')['result']['elapsed_ns'] = 1
        self.assertFalse(verify_report(bad))

    def test_ties_use_three_pairs_without_confirmation(self):
        def tied(c, s, seed, timeout):
            r = runner(c, s, seed, timeout)
            r['elapsed_ns'] = 100
            return r
        r = self.run_search(tied)
        self.assertEqual(r['incumbent'], {'x': 1})
        self.assertEqual(r['trials'][0]['reason'], 'insufficient_gain')
        self.assertEqual(len(r['trials'][0]['samples']), 6)
        self.assertTrue(verify_report(r))

    def test_wrong_output_and_effective_mismatch(self):
        for field in ('correct', 'effective'):
            def wrong(c, s, seed, timeout):
                r = runner(c, s, seed, timeout)
                if c['x'] == 2:
                    r[field] = 3 if field == 'correct' else {'x': 1}
                return r
            r = self.run_search(wrong)
            self.assertEqual(r['incumbent'], {'x': 1})
            self.assertEqual(r['trials'][0]['reason'], 'quality_failed' if field == 'correct' else 'effective_mismatch')
            self.assertTrue(verify_report(r))

    def test_quarantine_and_callback_interrupt(self):
        def fail(c, s, seed, timeout):
            if s != 'baseline':
                raise RuntimeError('private detail')
            return runner(c, s, seed, timeout)
        r = self.run_search(fail)
        self.assertEqual(r['stop'], 'quarantine')
        self.assertNotIn('private detail', str(r))
        self.assertTrue(verify_report(r))
        def interrupt(e):
            if e['kind'] == 'before':
                raise KeyboardInterrupt()
        with self.assertRaises(KeyboardInterrupt):
            self.run_search(on_event=interrupt)


    def test_fresh_confirmation_and_zero_peak(self):
        def stale(c, s, seed, timeout):
            r = runner(c, s, seed, timeout)
            if s.startswith('confirm-'):
                r['case_digest'] = hashlib.sha256(b'dev').hexdigest()
            return r
        r = self.run_search(stale)
        self.assertEqual(r['trials'][0]['reason'], 'confirmation_not_fresh')
        self.assertEqual(r['incumbent'], {'x': 1})
        self.assertTrue(verify_report(r))
        def zero(c, s, seed, timeout):
            r = runner(c, s, seed, timeout)
            r['peak_bytes'] = 0
            return r
        self.assertEqual(self.run_search(zero)['stop'], 'invalid_result')

    def test_consumed_confirmation_cannot_be_reused(self):
        def repeated(c, s, seed, timeout):
            r = runner(c, s, seed, timeout)
            if s.startswith('confirm-'):
                r['case_digest'] = hashlib.sha256(b'same-confirm').hexdigest()
                if c['x'] == 2:
                    r['elapsed_ns'] = 100
            elif c['x'] == 3:
                r['elapsed_ns'] = 80
            return r
        r = search({'x': 1}, {'x': [1, 2, 3]}, repeated, clock=Ticks())
        self.assertEqual([t['reason'] for t in r['trials']],
                         ['insufficient_gain', 'confirmation_not_fresh'])
        self.assertTrue(verify_report(r))

    def test_incumbent_failure_and_error_shapes(self):
        def fail(c, s, seed, timeout):
            if s == 'dev' and c['x'] == 1:
                return {'error': 'unavailable', 'restored': True, 'elapsed_ns': 2}
            return runner(c, s, seed, timeout)
        r = self.run_search(fail)
        self.assertEqual(r['stop'], 'incumbent_runner_error')
        self.assertEqual(len(r['trials']), 1)
        self.assertTrue(verify_report(r))
        r = self.run_search(lambda *args: [])
        self.assertEqual(r['stop'], 'quarantine')
        self.assertTrue(verify_report(r))

    def test_priority_survives_roundtrip(self):
        base = {'scheduler': 0, 'context': 0, 'memory': 0, 'precision': 0,
                'model': 0, 'engine': 0}
        space = {k: [0, 1] for k in base}
        def tie(c, s, seed, timeout):
            return dict(elapsed_ns=100, correct=1, total=1, peak_bytes=1, effective=c,
                        case_digest=hashlib.sha256(s.encode()).hexdigest(), restored=True, details={})
        r = search(base, json.loads(json.dumps(space, sort_keys=True)), tie,
                   clock=Ticks(), max_trials=6)
        changed = [next(k for k in base if t['candidate'][k] != t['before'][k]) for t in r['trials']]
        self.assertEqual(changed, ['engine', 'model', 'precision', 'context', 'memory', 'scheduler'])
        self.assertTrue(verify_report(r))

    def test_limits(self):
        r = self.run_search(max_trials=0)
        self.assertEqual((r['stop'], len(r['trials'])), ('trial_limit', 0))
        self.assertTrue(verify_report(r))
        r = search({'x': 1}, {'x': [1, 2]}, runner, seconds=1, clock=Ticks(400_000_000))
        self.assertEqual(r['stop'], 'budget_exhausted')
        self.assertTrue(verify_report(r))
        with self.assertRaises(ValueError):
            self.run_search(max_trials=True)

    def test_coverage_fairness_early_rejection_and_replay(self):
        base = {'engine': 0, 'model': 0, 'vm_swappiness': 0,
                'sched_autogroup_enabled': 0, 'affinity': 0, 'fixed': 0}
        space = {k: [0, 1] for k in base}
        space['fixed'] = [0]
        def tie(c, s, seed, timeout):
            return dict(elapsed_ns=100, correct=1, total=1, peak_bytes=1,
                        effective=c, case_digest=hashlib.sha256(s.encode()).hexdigest(),
                        restored=True, details={})
        r = search(base, space, tie, strategy='coverage', clock=Ticks(),
                   max_trials=3, plateau=10)
        changes = [next(k for k in base if t['candidate'][k] != t['before'][k])
                   for t in r['trials']]
        self.assertEqual(changes, ['engine', 'model', 'sched_autogroup_enabled'])
        self.assertTrue(all(len(t['samples']) == 2 for t in r['trials']))
        self.assertTrue(r['coverage']['fixed']['fixed'])
        self.assertEqual(r['coverage']['engine']['candidate_count'], 1)
        self.assertEqual(r['coverage']['engine']['attempted'], [1])
        self.assertEqual(r['coverage']['affinity']['deferred'],
                         [{'value': 1, 'reason': 'trial_limit'}])
        self.assertTrue(verify_report(r))
        altered = copy.deepcopy(r)
        altered['coverage']['engine']['candidate_count'] = 0
        self.assertFalse(verify_report(altered))

    def test_coverage_does_not_reverse_and_explores_combinations(self):
        def faster(c, s, seed, timeout):
            elapsed = 100 - 20 * c['engine'] - 10 * c['memory']
            return dict(elapsed_ns=elapsed, correct=1, total=1, peak_bytes=1,
                        effective=c, case_digest=hashlib.sha256(s.encode()).hexdigest(),
                        restored=True, details={})
        r = search({'engine': 0, 'memory': 0}, {'engine': [0, 1], 'memory': [0, 1]},
                   faster, strategy='coverage', clock=Ticks(), max_trials=5)
        self.assertEqual([t['candidate'] for t in r['trials']],
                         [{'engine': 1, 'memory': 0}, {'engine': 1, 'memory': 1},
                          {'engine': 0, 'memory': 1}])
        self.assertEqual(r['incumbent'], {'engine': 1, 'memory': 1})
        self.assertEqual(r['stop'], 'space_exhausted')
        self.assertTrue(verify_report(r))

    def test_coverage_revisits_losing_value_after_promotion(self):
        base = {'engine': 0, 'model': 0, 'memory': 0}
        space = {'engine': [0, 1], 'model': [0, 1, 2], 'memory': [0]}

        def measured(c, s, seed, timeout):
            # engine=1 loses alone, model=1 wins, and their combination wins.
            elapsed = 110 if c['engine'] else 100
            if c['model'] == 1:
                elapsed -= 20
                if c['engine']:
                    elapsed -= 40
            elif c['model'] == 2:
                elapsed += 10
            return dict(elapsed_ns=elapsed, correct=1, total=1, peak_bytes=1,
                        effective=c, case_digest=hashlib.sha256(s.encode()).hexdigest(),
                        restored=True, details={})

        def run(max_trials):
            requests = []

            def record(c, s, seed, timeout):
                requests.append((copy.deepcopy(c), s, seed, timeout))
                return measured(c, s, seed, timeout)

            report = search(base, space, record, strategy='coverage', clock=Ticks(),
                            max_trials=max_trials)
            return json.loads(json.dumps(report, sort_keys=True)), requests

        limited, limited_requests = run(2)
        self.assertEqual([t['reason'] for t in limited['trials']],
                         ['insufficient_gain', 'confirmed_gain'])
        self.assertEqual(limited['incumbent'], {'engine': 0, 'model': 1, 'memory': 0})
        self.assertEqual(limited['coverage']['engine']['candidate_count'], 1)
        self.assertEqual(limited['coverage']['engine']['attempted'], [1])
        self.assertEqual(limited['coverage']['model']['candidate_count'], 1)
        self.assertEqual(limited['coverage']['model']['attempted'], [1])
        self.assertEqual(limited['coverage']['model']['deferred'],
                         [{'value': 2, 'reason': 'trial_limit'}])
        self.assertTrue(limited['coverage']['memory']['fixed'])
        self.assertEqual([s for _, s, _, _ in limited_requests if s.startswith('confirm-')],
                         ['confirm-2', 'confirm-2'])
        self.assertTrue(verify_report(limited))

        exhausted, requests = run(10)
        self.assertEqual(exhausted['stop'], 'space_exhausted')
        self.assertEqual([t['candidate'] for t in exhausted['trials'][:3]],
                         [{'engine': 1, 'model': 0, 'memory': 0},
                          {'engine': 0, 'model': 1, 'memory': 0},
                          {'engine': 1, 'model': 1, 'memory': 0}])
        self.assertEqual(exhausted['trials'][0]['after'], base)
        self.assertEqual(exhausted['trials'][1]['after'],
                         {'engine': 0, 'model': 1, 'memory': 0})
        self.assertEqual(exhausted['trials'][2]['before'], exhausted['trials'][1]['after'])
        self.assertEqual(exhausted['trials'][2]['after'],
                         {'engine': 1, 'model': 1, 'memory': 0})
        promoted = {'engine': 0, 'model': 1, 'memory': 0}
        combined = {'engine': 1, 'model': 1, 'memory': 0}
        self.assertTrue(any(
            before[0] == promoted and before[1:3] == ('dev', 17)
            and after[0] == combined and after[1:3] == ('dev', 17)
            for before, after in zip(requests, requests[1:])))
        self.assertEqual(exhausted['coverage']['engine']['attempted'], [1])
        self.assertEqual(exhausted['coverage']['engine']['candidate_count'], 2)
        self.assertEqual(exhausted['coverage']['model']['candidate_count'], 2)
        self.assertEqual(exhausted['coverage']['model']['attempted'], [1, 2])
        self.assertEqual(exhausted['coverage']['model']['deferred'], [])
        candidates = [tuple(sorted(t['candidate'].items())) for t in exhausted['trials']]
        self.assertEqual(len(candidates), len(set(candidates)))
        for trial in exhausted['trials']:
            self.assertTrue(any(c == trial['candidate'] and s == 'dev'
                                for c, s, _, _ in requests))
        confirms = [s for _, s, _, _ in requests if s.startswith('confirm-')]
        self.assertEqual(confirms, ['confirm-2'] * 2 + ['confirm-3'] * 2)
        self.assertTrue(verify_report(exhausted))

        altered = copy.deepcopy(exhausted)
        altered['trials'][2]['before']['model'] = 0
        self.assertFalse(verify_report(altered))
        altered = copy.deepcopy(exhausted)
        altered['coverage']['engine']['candidate_count'] += 1
        self.assertFalse(verify_report(altered))

    def test_coverage_consumes_failed_confirmation_and_preserves_classic(self):
        def failing_confirmation(c, s, seed, timeout):
            r = runner(c, s, seed, timeout)
            if s.startswith('confirm-'):
                r['case_digest'] = hashlib.sha256(b'confirmation').hexdigest()
                if c['x'] == 2:
                    r['correct'] = 3
            elif c['x'] == 3:
                r['elapsed_ns'] = 80
            return r
        r = search({'x': 1}, {'x': [1, 2, 3]}, failing_confirmation,
                   strategy='coverage', clock=Ticks())
        self.assertEqual([t['reason'] for t in r['trials']],
                         ['quality_failed', 'confirmation_not_fresh'])
        self.assertTrue(verify_report(r))
        classic = self.run_search()
        self.assertNotIn('strategy', classic['plan'])
        self.assertNotIn('coverage', classic)
        with self.assertRaises(ValueError):
            self.run_search(strategy='unknown')

    def test_coverage_prior_dev_cohorts_cannot_be_confirmation(self):
        for scenario in ('failed_quality', 'mismatched_pair', 'earlier_pair'):
            with self.subTest(scenario=scenario):
                holdout = hashlib.sha256(b'confirm-2').hexdigest()
                first_trial = True
                def measured(c, s, seed, timeout):
                    nonlocal first_trial
                    r = runner(c, s, seed, timeout)
                    r['elapsed_ns'] = 100 if c['x'] == 1 else 80
                    if s == 'dev' and c['x'] == 2:
                        if scenario == 'failed_quality':
                            r['case_digest'], r['correct'] = holdout, 3
                        elif scenario == 'mismatched_pair':
                            r['case_digest'] = holdout
                        elif seed == 29:
                            r['correct'] = 3
                    if scenario == 'earlier_pair' and first_trial and s == 'dev' and seed == 17:
                        r['case_digest'] = holdout
                    if c['x'] == 2 and s == 'dev' and (scenario != 'earlier_pair' or seed == 29):
                        first_trial = False
                    return r
                r = search({'x': 1}, {'x': [1, 2, 3]}, measured,
                           strategy='coverage', clock=Ticks(), max_trials=2)
                self.assertEqual(r['trials'][0]['reason'],
                                 'cohort_mismatch' if scenario == 'mismatched_pair' else 'quality_failed')
                self.assertEqual(r['trials'][1]['reason'], 'confirmation_not_fresh')
                self.assertEqual(r['incumbent'], {'x': 1})
                self.assertTrue(verify_report(r))

    def test_coverage_unmatched_confirmation_pair_is_retired_and_replayable(self):
        candidate_confirm = hashlib.sha256(b'unmatched-candidate-confirm').hexdigest()
        incumbent_confirm = hashlib.sha256(b'unmatched-incumbent-confirm').hexdigest()
        self.assertNotEqual(candidate_confirm, incumbent_confirm)

        def measured(reuse=None):
            calls = []

            def run(config, split, seed, timeout):
                x = config['x']
                calls.append((x, split, seed))
                digest = hashlib.sha256(f'{split}:{seed}'.encode()).hexdigest()
                if split == 'confirm-1':
                    digest = candidate_confirm if x == 1 else incumbent_confirm
                elif split == 'dev' and x == 2 and reuse == ('dev', 'candidate') and seed == 17:
                    digest = candidate_confirm
                elif split == 'dev' and x == 2 and reuse == ('dev', 'incumbent') and seed == 17:
                    digest = incumbent_confirm
                elif split == 'confirm-2' and reuse == ('confirm', 'candidate') and x == 2:
                    digest = candidate_confirm
                elif split == 'confirm-2' and reuse == ('confirm', 'incumbent') and x == 0:
                    digest = incumbent_confirm
                return dict(elapsed_ns=80 if x else 100, correct=4, total=4,
                            peak_bytes=100, effective=config, case_digest=digest,
                            restored=True, details={})

            return run, calls

        first_calls = [
            (0, 'baseline', 17),
            (0, 'dev', 17), (1, 'dev', 17),
            (1, 'dev', 29), (0, 'dev', 29),
            (0, 'dev', 43), (1, 'dev', 43),
            (1, 'confirm-1', 101), (0, 'confirm-1', 101),
        ]
        base, space = {'x': 0}, {'x': [0, 1, 2]}
        for reuse in (('dev', 'candidate'), ('dev', 'incumbent'),
                      ('confirm', 'candidate'), ('confirm', 'incumbent'), None):
            with self.subTest(reuse=reuse):
                run, calls = measured(reuse)
                report = search(base, space, run, strategy='coverage',
                                clock=Ticks(), max_trials=2)
                first = report['trials'][0]
                self.assertEqual(first['reason'], 'cohort_mismatch')
                self.assertEqual(first['decision'], 'reject')
                self.assertEqual(first['after'], base)
                self.assertEqual(first['samples'][-2]['result']['total'],
                                 first['samples'][-1]['result']['total'])
                self.assertNotEqual(first['samples'][-2]['result']['case_digest'],
                                    first['samples'][-1]['result']['case_digest'])
                self.assertEqual(first['samples'][-2]['result']['elapsed_ns'], 80)
                self.assertEqual(first['samples'][-1]['result']['elapsed_ns'], 100)
                self.assertEqual(calls[:len(first_calls)], first_calls)

                second = report['trials'][1]
                if reuse is None:
                    expected_suffix = [
                        (0, 'dev', 17), (2, 'dev', 17),
                        (2, 'dev', 29), (0, 'dev', 29),
                        (0, 'dev', 43), (2, 'dev', 43),
                        (2, 'confirm-2', 101), (0, 'confirm-2', 101),
                    ]
                    self.assertEqual(second['reason'], 'confirmed_gain')
                    self.assertEqual(report['incumbent'], {'x': 2})
                    self.assertEqual(calls, first_calls + expected_suffix)
                elif reuse[0] == 'dev':
                    self.assertEqual(second['reason'], 'confirmation_not_fresh')
                    expected_suffix = [(0, 'dev', 17), (2, 'dev', 17)]
                    self.assertEqual(calls, first_calls + expected_suffix)
                    self.assertEqual(len(second['samples']), 2)
                    self.assertEqual(report['incumbent'], base)
                else:
                    self.assertEqual(second['reason'], 'confirmation_not_fresh')
                    expected_suffix = [
                        (0, 'dev', 17), (2, 'dev', 17),
                        (2, 'dev', 29), (0, 'dev', 29),
                        (0, 'dev', 43), (2, 'dev', 43),
                        (2, 'confirm-2', 101),
                    ]
                    if reuse[1] == 'incumbent':
                        expected_suffix.append((0, 'confirm-2', 101))
                    self.assertEqual(calls, first_calls + expected_suffix)
                    self.assertEqual(len(second['samples']), 7 if reuse[1] == 'candidate' else 8)
                    self.assertEqual(report['incumbent'], base)

                self.assertEqual(report['coverage']['x']['candidate_count'], 2)
                self.assertEqual(report['coverage']['x']['attempted'], [1, 2])
                self.assertEqual(report['coverage']['x']['deferred'], [])
                encoded = json.loads(json.dumps(report, sort_keys=True))
                self.assertTrue(verify_report(encoded))
                if reuse is None:
                    continue
                altered = copy.deepcopy(encoded)
                altered['trials'][0]['reason'] = 'insufficient_gain'
                self.assertFalse(verify_report(altered))
                altered = copy.deepcopy(encoded)
                altered['trials'][1]['samples'].append(copy.deepcopy(altered['trials'][1]['samples'][-1]))
                self.assertFalse(verify_report(altered))

    def test_coverage_failed_confirmation_cannot_be_later_dev(self):
        seen_confirmation = False
        def measured(c, s, seed, timeout):
            nonlocal seen_confirmation
            r = runner(c, s, seed, timeout)
            r['elapsed_ns'] = 100 if c['x'] == 1 else 80
            if s == 'confirm-1':
                seen_confirmation = True
                r['correct'] = 3
            elif s == 'dev' and seen_confirmation:
                r['case_digest'] = hashlib.sha256(b'confirm-1').hexdigest()
            return r
        r = search({'x': 1}, {'x': [1, 2, 3]}, measured,
                   strategy='coverage', clock=Ticks(), max_trials=2)
        self.assertEqual([t['reason'] for t in r['trials']],
                         ['quality_failed', 'confirmation_not_fresh'])
        self.assertEqual(r['incumbent'], {'x': 1})
        self.assertTrue(verify_report(r))

    def test_total_count_cohort_mismatch_stops_and_replays(self):
        # Exercise both arm orders and each point at which a classic search
        # can compare a cohort. The digest deliberately matches: only totals
        # distinguish these individually successful measurements.
        scenarios = (
            ('early_dev_incumbent_fewer', 'dev', 17, 'incumbent', 3),
            ('middle_dev_incumbent_fewer_reversed', 'dev', 29, 'incumbent', 3),
            ('late_dev_candidate_fewer', 'dev', 43, 'candidate', 3),
            ('reversed_confirm_candidate_fewer', 'confirm-1', 101, 'candidate', 3),
        )
        for name, split, seed, fewer_lane, fewer_total in scenarios:
            with self.subTest(name=name):
                def measured(c, s, trial_seed, timeout):
                    result = runner(c, s, trial_seed, timeout)
                    # Make the candidate look like an overwhelming speed win,
                    # so a rejected comparison cannot be attributed to timing.
                    result['elapsed_ns'] = 1 if c['x'] == 2 else 100
                    if s == split and trial_seed == seed and c['x'] == (1 if fewer_lane == 'incumbent' else 2):
                        result['total'] = fewer_total
                        result['correct'] = fewer_total
                    return result

                report = self.run_search(measured, strategy='classic')
                trial = report['trials'][0]
                self.assertEqual(trial['reason'], 'cohort_mismatch')
                self.assertEqual(trial['decision'], 'reject')
                self.assertEqual(trial['after'], {'x': 1})
                self.assertEqual(report['incumbent'], {'x': 1})
                # The mismatching pair is retained as two successful samples.
                pair = [sample for sample in trial['samples']
                        if sample['split'] == split and sample['seed'] == seed]
                self.assertEqual([sample['lane'] for sample in pair],
                                 ['candidate', 'incumbent'] if split.startswith('confirm-')
                                 else (['candidate', 'incumbent'] if seed == 29
                                       else ['incumbent', 'candidate']))
                self.assertEqual([sample['status'] for sample in pair], ['ok', 'ok'])
                by_lane = {sample['lane']: sample['result'] for sample in pair}
                self.assertEqual(by_lane['incumbent']['case_digest'], by_lane['candidate']['case_digest'])
                self.assertNotEqual(by_lane['incumbent']['total'], by_lane['candidate']['total'])
                self.assertEqual(by_lane[fewer_lane]['total'], fewer_total)
                self.assertEqual(len(trial['samples']), 8 if split.startswith('confirm-') else
                                 (2 if seed == 17 else 4 if seed == 29 else 6))
                self.assertTrue(verify_report(json.loads(json.dumps(report))))

                promoted = copy.deepcopy(report)
                promoted['trials'][0]['decision'] = 'promote'
                self.assertFalse(verify_report(promoted))

    def test_total_count_matching_control_classic_and_coverage(self):
        def same_cohort(c, s, seed, timeout):
            result = runner(c, s, seed, timeout)
            result['elapsed_ns'] = 80 if c['x'] == 2 else 100
            result['total'] = result['correct'] = 4
            return result

        for strategy in ('classic', 'coverage'):
            with self.subTest(strategy=strategy):
                report = self.run_search(same_cohort, strategy=strategy)
                self.assertEqual(report['incumbent'], {'x': 2})
                self.assertEqual(report['trials'][0]['reason'], 'confirmed_gain')
                self.assertTrue(verify_report(json.loads(json.dumps(report))))

    def test_pre_policy_coverage_win_is_archival_only(self):
        def measured(c, s, seed, timeout):
            result = runner(c, s, seed, timeout)
            result['elapsed_ns'] = 80 if c['x'] != 1 else 100
            if s == 'dev' and c['x'] == 2:
                result['correct'] = 3
            return result

        # Reconstruct the synthetic report captured on a55be1f without
        # keeping a second implementation or a large literal event stream.
        old = search({'x': 1}, {'x': [1, 2, 3]}, measured, strategy='coverage',
                     max_trials=2, clock=Ticks())
        self.assertEqual(old['plan'].pop('cohort_policy'), 'run/2')
        reused = hashlib.sha256(b'confirm-2').hexdigest()
        old['trials'][0]['samples'][-1]['result']['case_digest'] = reused
        for event in old['events']:
            if event['kind'] == 'after' and event['trial'] == 1 and event['lane'] == 'candidate':
                event['result']['case_digest'] = reused
        encoded = json.dumps(old, sort_keys=True, separators=(',', ':')).encode()
        self.assertEqual(hashlib.sha256(encoded).hexdigest(),
                         'c2cb75d8ecbe0fac249e0fdb92d5ac0513ac68b870b8c6f2b52d07a00d5e2b9e')
        self.assertEqual(old['incumbent'], {'x': 3})
        self.assertFalse(verify_report(old))
        self.assertTrue(verify_report(old, allow_legacy=True))
        old['plan']['cohort_policy'] = 'run/1'
        self.assertFalse(verify_report(old))
        self.assertFalse(verify_report(old, allow_legacy=True))
        with self.assertRaises(ValueError):
            self.run_search(strategy='coverage', cohort_policy='unknown')

    def test_rejection_plateau_resets_only_on_confirmed_promotion(self):
        # x=2 is a confirmed win; later neighbors are rejected. With plateau=2,
        # seeing three trials proves that the win cleared the earlier miss.
        def measured(c, s, seed, timeout):
            r = runner(c, s, seed, timeout)
            r['elapsed_ns'] = 80 if c['x'] == 2 else 100
            return r

        for strategy in ('classic', 'coverage'):
            with self.subTest(strategy=strategy):
                callbacks = []
                report = search({'x': 1}, {'x': [1, 2, 3, 4, 5]}, measured,
                                strategy=strategy, clock=Ticks(), plateau=2,
                                max_trials=3, on_event=callbacks.append)
                expected = ([{'x': 2}, {'x': 1}, {'x': 3}] if strategy == 'classic'
                            else [{'x': 2}, {'x': 3}, {'x': 4}])
                self.assertEqual([t['candidate'] for t in report['trials']], expected)
                self.assertEqual([t['decision'] for t in report['trials']],
                                 ['promote', 'reject', 'reject'])
                self.assertEqual([t['after'] for t in report['trials']],
                                 [{'x': 2}, {'x': 2}, {'x': 2}])
                self.assertEqual(report['stop'], 'plateau')
                decisions = [e for e in callbacks if e['kind'] == 'decision']
                self.assertEqual([(e['trial'], e['decision'], e['reason']) for e in decisions],
                                 [(0, 'baseline', 'ok'), (1, 'promote', 'confirmed_gain'),
                                  (2, 'reject', 'insufficient_gain'),
                                  (3, 'reject', 'insufficient_gain')])
                if strategy == 'coverage':
                    self.assertEqual(report['coverage']['x']['deferred'],
                                     [{'value': 5, 'reason': 'plateau'}])
                encoded = json.dumps(report, sort_keys=True)
                replayed = json.loads(encoded)
                self.assertTrue(verify_report(replayed))
                edited = copy.deepcopy(replayed)
                edited['stop'] = 'trial_limit'
                self.assertFalse(verify_report(edited))
                invented = copy.deepcopy(replayed)
                invented['trials'].append(copy.deepcopy(invented['trials'][-1]))
                self.assertFalse(verify_report(invented))

    def test_failed_confirmation_counts_toward_plateau_and_limits_win_tie(self):
        def measured(c, s, seed, timeout):
            r = runner(c, s, seed, timeout)
            r['elapsed_ns'] = 60 if c['x'] == 3 else (80 if c['x'] == 2 else 100)
            if s == 'confirm-2':
                r['correct'] = 3
            return r

        callbacks = []
        report = search({'x': 1}, {'x': [1, 2, 3, 4]}, measured,
                        strategy='coverage', clock=Ticks(), plateau=2,
                        max_trials=3, on_event=callbacks.append)
        self.assertEqual([t['candidate'] for t in report['trials']],
                         [{'x': 2}, {'x': 3}, {'x': 4}])
        self.assertEqual([t['reason'] for t in report['trials']],
                         ['confirmed_gain', 'quality_failed', 'insufficient_gain'])
        self.assertEqual([t['after'] for t in report['trials']],
                         [{'x': 2}, {'x': 2}, {'x': 2}])
        self.assertEqual(report['stop'], 'plateau')
        decisions = [e for e in callbacks if e['kind'] == 'decision']
        self.assertEqual([e['decision'] for e in decisions],
                         ['baseline', 'promote', 'reject', 'reject'])
        self.assertEqual(report['coverage']['x']['deferred'], [])
        self.assertTrue(verify_report(json.loads(json.dumps(report))))

    def test_plateau_space_exhaustion_and_incumbent_failure_stops(self):
        def rejected(c, s, seed, timeout):
            r = runner(c, s, seed, timeout)
            r['elapsed_ns'] = 100
            return r

        # A finite neighborhood ends before reaching the requested threshold.
        exhausted = search({'x': 1}, {'x': [1, 2]}, rejected,
                           clock=Ticks(), plateau=3)
        self.assertEqual([t['candidate'] for t in exhausted['trials']], [{'x': 2}])
        self.assertEqual(exhausted['stop'], 'space_exhausted')
        self.assertTrue(verify_report(json.loads(json.dumps(exhausted))))

        def incumbent_fails(c, s, seed, timeout):
            if c['x'] == 1 and s == 'dev':
                return {'error': 'unavailable', 'restored': True, 'elapsed_ns': 1}
            return runner(c, s, seed, timeout)

        stopped = search({'x': 1}, {'x': [1, 2, 3]}, incumbent_fails,
                         clock=Ticks(), plateau=1)
        self.assertEqual(stopped['stop'], 'incumbent_runner_error')
        self.assertEqual(len(stopped['trials']), 1)
        self.assertEqual(stopped['trials'][0]['decision'], 'stop')
        self.assertEqual(stopped['trials'][0]['after'], {'x': 1})
        self.assertTrue(verify_report(json.loads(json.dumps(stopped))))

    def test_coverage_repeated_dev_and_fresh_confirmation_are_valid(self):
        r = self.run_search(strategy='coverage')
        self.assertEqual(r['trials'][0]['reason'], 'confirmed_gain')
        self.assertEqual(r['incumbent'], {'x': 2})
        self.assertTrue(verify_report(r))

    def test_coverage_mismatched_confirmation_retires_both_digests(self):
        digest = lambda label: hashlib.sha256(label.encode()).hexdigest()
        exposed = (digest('confirm-candidate'), digest('confirm-incumbent'))

        def measured_for(reuse_digest=None, reuse_lane=None):
            calls = []

            def measured(config, split, seed, timeout):
                calls.append((split, seed, config['x']))
                result = runner(config, split, seed, timeout)
                result['elapsed_ns'] = 80 if config['x'] != 1 else 100
                if split == 'baseline':
                    result['case_digest'] = digest('baseline')
                elif split.startswith('confirm-') and seed == 101 and config['x'] == 2:
                    result['case_digest'] = exposed[0]
                elif split.startswith('confirm-') and seed == 101 and config['x'] == 1:
                    result['case_digest'] = exposed[1]
                elif (reuse_digest is not None and len(calls) > 9 and
                      (split == reuse_lane or
                       reuse_lane == 'confirm' and split.startswith('confirm-'))):
                    if split == 'dev' and seed == 17 and config['x'] == 1:
                        result['case_digest'] = reuse_digest
                    elif split.startswith('confirm-') and seed == 101 and config['x'] == 3:
                        result['case_digest'] = reuse_digest
                    else:
                        result['case_digest'] = digest(f'{split}:{seed}')
                else:
                    result['case_digest'] = digest(f'{split}:{seed}')
                return result

            return measured, calls

        # A reversed confirmation pair with individually fresh cases is still
        # rejected as a cohort mismatch, and both arms' cases are consumed.
        for reuse_digest in exposed:
            for reuse_lane in ('dev', 'confirm'):
                with self.subTest(reuse_digest=reuse_digest[:8], reuse_lane=reuse_lane):
                    measured, calls = measured_for(reuse_digest, reuse_lane)
                    report = search({'x': 1}, {'x': [1, 2, 3]}, measured,
                                    strategy='coverage', clock=SequenceClock(range(1, 1000)),
                                    max_trials=2)
                    first = [
                        ('baseline', 17, 1),
                        ('dev', 17, 1), ('dev', 17, 2),
                        ('dev', 29, 2), ('dev', 29, 1),
                        ('dev', 43, 1), ('dev', 43, 2),
                        ('confirm-1', 101, 2), ('confirm-1', 101, 1),
                    ]
                    self.assertEqual(report['trials'][0]['reason'], 'cohort_mismatch')
                    self.assertEqual(report['incumbent'], {'x': 1})
                    self.assertEqual(calls[:len(first)], first)
                    self.assertEqual([s['result']['case_digest'] for s in
                                      report['trials'][0]['samples'][-2:]], list(exposed))
                    self.assertEqual(report['trials'][1]['reason'], 'confirmation_not_fresh')
                    self.assertEqual(report['incumbent'], {'x': 1})
                    second = calls[len(first):]
                    if reuse_lane == 'dev':
                        self.assertEqual(second, [('dev', 17, 1)])
                    else:
                        self.assertEqual(second, [
                            ('dev', 17, 1), ('dev', 17, 3),
                            ('dev', 29, 3), ('dev', 29, 1),
                            ('dev', 43, 1), ('dev', 43, 3),
                            ('confirm-2', 101, 3),
                        ])
                    self.assertTrue(verify_report(json.loads(json.dumps(report))))
                    changed = copy.deepcopy(report)
                    changed['trials'][0]['decision'] = 'promote'
                    self.assertFalse(verify_report(changed))
                    omitted = copy.deepcopy(report)
                    omitted['trials'][0]['samples'].pop()
                    self.assertFalse(verify_report(omitted))

        # Matching only the baseline digest is stale, while a later pair with
        # a genuinely fresh matching digest can promote the next candidate.
        def baseline_reused(config, split, seed, timeout):
            result = runner(config, split, seed, timeout)
            result['elapsed_ns'] = 80 if config['x'] != 1 else 100
            result['case_digest'] = digest('baseline:17' if split == 'confirm-1' and config['x'] == 2
                                           else f'{split}:{seed}')
            return result

        stale = search({'x': 1}, {'x': [1, 2]}, baseline_reused,
                       strategy='coverage', clock=SequenceClock(range(1, 1000)))
        self.assertEqual(stale['trials'][0]['reason'], 'confirmation_not_fresh')
        self.assertEqual(stale['incumbent'], {'x': 1})
        self.assertTrue(verify_report(json.loads(json.dumps(stale))))

        def fresh_after_mismatch(config, split, seed, timeout):
            result = runner(config, split, seed, timeout)
            result['elapsed_ns'] = 80 if config['x'] != 1 else 100
            if split == 'confirm-1' and config['x'] == 2:
                result['case_digest'] = exposed[0]
            elif split == 'confirm-1' and config['x'] == 1:
                result['case_digest'] = exposed[1]
            elif split.startswith('confirm-'):
                result['case_digest'] = digest('fresh-confirm-2')
            else:
                result['case_digest'] = digest(f'{split}:{seed}')
            return result

        fresh = search({'x': 1}, {'x': [1, 2, 3]}, fresh_after_mismatch,
                       strategy='coverage', clock=SequenceClock(range(1, 1000)), max_trials=2)
        self.assertEqual([trial['reason'] for trial in fresh['trials']],
                         ['cohort_mismatch', 'confirmed_gain'])
        self.assertEqual(fresh['incumbent'], {'x': 3})
        self.assertTrue(verify_report(json.loads(json.dumps(fresh))))

    def test_coverage_exact_gain_is_paired_per_seed_and_replays(self):
        # Each seed has its own incumbent duration and digest. Comparing pooled
        # durations or adjacent arms would not exercise the paired threshold.
        incumbent_ns = {17: 100, 29: 200, 43: 300, 101: 400}
        candidate_ns = {17: 95, 29: 190, 43: 285, 101: 380}
        calls = []

        def measured(config, split, seed, timeout):
            calls.append((split, seed, config['x']))
            digest = hashlib.sha256(f'{split}:{seed}'.encode()).hexdigest()
            elapsed = (incumbent_ns if config['x'] == 1 else candidate_ns)[seed]
            return dict(elapsed_ns=elapsed, correct=1, total=1, peak_bytes=1,
                        effective=config, case_digest=digest, restored=True, details={})

        r = search({'x': 1}, {'x': [1, 2]}, measured, strategy='coverage',
                   min_gain_pct=5, clock=Ticks())
        trial = r['trials'][0]
        self.assertEqual(trial['reason'], 'confirmed_gain')
        self.assertEqual(trial['decision'], 'promote')
        self.assertEqual(r['incumbent'], {'x': 2})
        self.assertEqual(calls, [
            ('baseline', 17, 1),
            ('dev', 17, 1), ('dev', 17, 2),
            ('dev', 29, 2), ('dev', 29, 1),
            ('dev', 43, 1), ('dev', 43, 2),
            ('confirm-1', 101, 2), ('confirm-1', 101, 1),
        ])
        self.assertEqual([sample['seed'] for sample in trial['samples']],
                         [17, 17, 29, 29, 43, 43, 101, 101])
        digests = {sample['result']['case_digest'] for sample in trial['samples']}
        digests.add(r['baseline']['case_digest'])
        self.assertEqual(len(digests), 5)
        self.assertEqual(r['events'][-1]['reason'], 'confirmed_gain')
        encoded = json.dumps(r, sort_keys=True)
        self.assertTrue(verify_report(json.loads(encoded)))

    def test_coverage_one_nanosecond_over_threshold_stops_at_each_pair(self):
        # Each selected candidate is one ns above its exact 5% boundary;
        # every other candidate is 50% of its paired incumbent duration.
        incumbent_ns = {17: 100, 29: 200, 43: 300, 101: 400}
        large_gain_ns = {17: 50, 29: 100, 43: 150, 101: 200}
        seeds = (17, 29, 43)
        for failed_index, failed_seed in enumerate(seeds):
            with self.subTest(seed=failed_seed):
                candidate_ns = dict(large_gain_ns)
                candidate_ns[failed_seed] = incumbent_ns[failed_seed] * 95 // 100 + 1
                calls = []

                def measured(config, split, seed, timeout):
                    calls.append((split, seed, config['x']))
                    digest = hashlib.sha256(f'{split}:{seed}'.encode()).hexdigest()
                    elapsed = (incumbent_ns if config['x'] == 1 else candidate_ns)[seed]
                    return dict(elapsed_ns=elapsed, correct=1, total=1, peak_bytes=1,
                                effective=config, case_digest=digest, restored=True, details={})

                r = search({'x': 1}, {'x': [1, 2]}, measured, strategy='coverage',
                           min_gain_pct=5, max_trials=1, clock=Ticks())
                trial = r['trials'][0]
                self.assertEqual(trial['reason'], 'insufficient_gain')
                self.assertEqual(trial['decision'], 'reject')
                self.assertEqual(r['incumbent'], {'x': 1})
                self.assertEqual(len(trial['samples']), 2 * (failed_index + 1))
                self.assertNotIn('confirm-1', [sample['split'] for sample in trial['samples']])
                self.assertEqual(calls[-2:], [
                    ('dev', failed_seed, 1), ('dev', failed_seed, 2)
                ] if failed_seed in (17, 43) else [
                    ('dev', failed_seed, 2), ('dev', failed_seed, 1)
                ])
                self.assertEqual(r['events'][-1]['reason'], 'insufficient_gain')
                self.assertTrue(verify_report(json.loads(json.dumps(r, sort_keys=True))))

    def test_coverage_indivisible_duration_does_not_round_into_gain(self):
        def measured(config, split, seed, timeout):
            digest = hashlib.sha256(f'{split}:{seed}'.encode()).hexdigest()
            elapsed = 101 if config['x'] == 1 else 96
            return dict(elapsed_ns=elapsed, correct=1, total=1, peak_bytes=1,
                        effective=config, case_digest=digest, restored=True, details={})

        r = search({'x': 1}, {'x': [1, 2]}, measured, strategy='coverage',
                   min_gain_pct=5, max_trials=1, clock=Ticks())
        self.assertEqual(r['trials'][0]['reason'], 'insufficient_gain')
        self.assertEqual(r['trials'][0]['decision'], 'reject')
        self.assertEqual(r['incumbent'], {'x': 1})
        self.assertEqual(len(r['trials'][0]['samples']), 2)
        self.assertTrue(verify_report(json.loads(json.dumps(r, sort_keys=True))))

    def test_coverage_budget_and_quarantine_are_replayable(self):
        r = search({'x': 1}, {'x': [1, 2]}, runner, strategy='coverage',
                   seconds=1, clock=Ticks(400_000_000))
        self.assertEqual(r['stop'], 'budget_exhausted')
        self.assertEqual(r['coverage']['x']['deferred'],
                         [{'value': 2, 'reason': 'budget_exhausted'}])
        self.assertTrue(verify_report(r))

        def broken(c, s, seed, timeout):
            r = runner(c, s, seed, timeout)
            if s == 'dev' and c['x'] == 2:
                r['restored'] = False
            return r
        r = self.run_search(broken, strategy='coverage')
        self.assertEqual(r['stop'], 'quarantine')
        self.assertEqual(r['incumbent'], {'x': 1})
        self.assertEqual(r['coverage']['x']['attempted'], [2])
        self.assertTrue(verify_report(r))

    def test_none_runner_results_are_quarantined_and_replayed(self):
        # A dispatched runner may return None; its after event is distinct from
        # a before event whose deadline expired before dispatch.
        for strategy in ('classic', 'coverage'):
            for target in ('baseline', 'dev', 'confirm'):
                with self.subTest(strategy=strategy, target=target):
                    calls = []

                    def measured(config, split, seed, timeout):
                        calls.append((config['x'], split, seed))
                        if (target == 'baseline' and split == 'baseline'
                                or target == 'dev' and split == 'dev'
                                or target == 'confirm' and split.startswith('confirm-')):
                            return None
                        return runner(config, split, seed, timeout)

                    r = self.run_search(measured, strategy=strategy)
                    self.assertEqual(r['stop'], 'quarantine')
                    self.assertEqual(r['incumbent'], {'x': 1})
                    self.assertEqual(r['trials'][0]['decision'] if r['trials'] else None,
                                     'stop' if target != 'baseline' else None)
                    self.assertEqual(len(calls), {'baseline': 1, 'dev': 2, 'confirm': 8}[target])
                    null_afters = [e for e in r['events']
                                   if e['kind'] == 'after' and e['result'] is None]
                    self.assertEqual(len(null_afters), 1)
                    self.assertEqual(null_afters[0]['status'], 'quarantine')
                    self.assertTrue(verify_report(json.loads(json.dumps(r, sort_keys=True))))

                    altered = copy.deepcopy(r)
                    null_after = next(e for e in altered['events']
                                      if e['kind'] == 'after' and e['result'] is None)
                    null_after['status'] = 'runner_error'
                    self.assertFalse(verify_report(altered))
                    altered = copy.deepcopy(r)
                    before = next(i for i, e in enumerate(altered['events'])
                                  if e['kind'] == 'before')
                    after = next(i for i, e in enumerate(altered['events'])
                                 if e['kind'] == 'after' and e['result'] is None)
                    altered['events'][before], altered['events'][after] = (
                        altered['events'][after], altered['events'][before])
                    self.assertFalse(verify_report(altered))
                    altered = copy.deepcopy(r)
                    # Make the pre-dispatch check land on the deadline while
                    # the recorded event stream claims a runner was called.
                    altered['clock_trace'][2] = 60_000_000_000
                    self.assertFalse(verify_report(altered))

    def test_budget_expiry_after_before_does_not_dispatch_none(self):
        # Clock calls: start, pre-arm, before, pre-dispatch. The last tick
        # reaches the deadline, so the runner is never called.
        for strategy in ('classic', 'coverage'):
            with self.subTest(strategy=strategy):
                calls = []
                r = search({'x': 1}, {'x': [1, 2]},
                           lambda *args: calls.append(args), strategy=strategy,
                           seconds=1, clock=Ticks(500_000_000))
                self.assertEqual(calls, [])
                self.assertEqual(r['stop'], 'budget_exhausted')
                after = next(e for e in r['events'] if e['kind'] == 'after')
                self.assertEqual(after['status'], 'budget_exhausted')
                self.assertIsNone(after['result'])
                self.assertTrue(verify_report(json.loads(json.dumps(r))))

    def test_coverage_counts_dispatch_even_when_result_is_none(self):
        base = {'engine': 0, 'memory': 0}
        space = {'engine': [0, 1], 'memory': [0, 1]}

        def run_case(expire_before_dispatch):
            calls = []

            def measured(config, split, seed, timeout):
                calls.append((config.copy(), split, seed))
                if config['engine'] == 1 and split == 'dev':
                    return None
                return dict(elapsed_ns=100, correct=1, total=1, peak_bytes=1,
                            effective=config,
                            case_digest=hashlib.sha256(split.encode()).hexdigest(),
                            restored=True, details={})

            if expire_before_dispatch:
                # Start, baseline and incumbent dev take seven reads. Candidate
                # dev's pre-dispatch read follows its `before` event.
                clock = SequenceClock([0, 1, 2, 3, 4, 5, 6, 7,
                                       1_000_000_000, 1_000_000_000])
            else:
                clock = Ticks()
            report = search(base, space, measured, strategy='coverage',
                            seconds=1, max_trials=1, clock=clock)
            return report, calls

        dispatched, calls = run_case(False)
        self.assertEqual(calls, [
            ({'engine': 0, 'memory': 0}, 'baseline', 17),
            ({'engine': 0, 'memory': 0}, 'dev', 17),
            ({'engine': 1, 'memory': 0}, 'dev', 17),
        ])
        self.assertEqual(dispatched['stop'], 'quarantine')
        self.assertEqual(dispatched['coverage']['engine']['attempted'], [1])
        self.assertEqual(dispatched['coverage']['engine']['deferred'], [])
        self.assertEqual(dispatched['coverage']['memory']['attempted'], [])
        self.assertEqual(dispatched['coverage']['memory']['deferred'],
                         [{'value': 1, 'reason': 'quarantine'}])
        self.assertTrue(verify_report(json.loads(json.dumps(dispatched, sort_keys=True))))

        timed_out, calls = run_case(True)
        self.assertEqual(calls, [
            ({'engine': 0, 'memory': 0}, 'baseline', 17),
            ({'engine': 0, 'memory': 0}, 'dev', 17),
        ])
        self.assertEqual(timed_out['stop'], 'budget_exhausted')
        self.assertEqual(timed_out['coverage']['engine']['attempted'], [])
        self.assertEqual(timed_out['coverage']['engine']['deferred'],
                         [{'value': 1, 'reason': 'budget_exhausted'}])
        self.assertEqual(timed_out['coverage']['memory']['attempted'], [])
        self.assertEqual(timed_out['coverage']['memory']['deferred'],
                         [{'value': 1, 'reason': 'budget_exhausted'}])
        self.assertTrue(verify_report(json.loads(json.dumps(timed_out, sort_keys=True))))

        altered = copy.deepcopy(dispatched)
        altered['coverage']['engine']['attempted'] = []
        self.assertFalse(verify_report(altered))
        altered = copy.deepcopy(timed_out)
        altered['coverage']['engine']['attempted'] = [1]
        self.assertFalse(verify_report(altered))

    def test_callbacks_and_reused_runner_data_cannot_change_search_report(self):
        def clean_runner(config, split, seed, timeout):
            original_x = config['x']
            config['x'] = 999
            return dict(elapsed_ns=80 if original_x == 3 else 100,
                        correct=3 if original_x == 2 else 4, total=4,
                        peak_bytes=100, effective={'x': original_x},
                        case_digest=hashlib.sha256(split.encode()).hexdigest(),
                        restored=True, details={'seen': original_x})

        for strategy in ('classic', 'coverage'):
            with self.subTest(strategy=strategy):
                expected = search({'x': 1}, {'x': [1, 2, 3]}, clean_runner,
                                  strategy=strategy, clock=Ticks(), max_trials=2)
                shared_details = {'seen': None}
                shared_result = {}
                prior_refs = []

                def reused_runner(config, split, seed, timeout):
                    original_x = config['x']
                    config['x'] = 999
                    if prior_refs:
                        prior_refs[-1]['details']['seen'] = 'later mutation'
                        prior_refs[-1]['elapsed_ns'] = 7
                    shared_details['seen'] = original_x
                    shared_result.clear()
                    shared_result.update(
                        elapsed_ns=80 if original_x == 3 else 100,
                        correct=3 if original_x == 2 else 4, total=4,
                        peak_bytes=100, effective={'x': original_x},
                        case_digest=hashlib.sha256(split.encode()).hexdigest(),
                        restored=True, details=shared_details)
                    prior_refs.append(shared_result)
                    return shared_result

                caller_space = {'x': [1, 2, 3]}
                callback_refs = []

                def observe(event):
                    callback_refs.append(event)
                    if event['kind'] == 'before':
                        event['config']['x'] = 700
                        caller_space['x'][:] = [1]
                    elif event['kind'] == 'after' and event['result'] is not None:
                        event['result']['details']['seen'] = 'callback mutation'
                        event['result']['elapsed_ns'] = 2
                    elif event['kind'] == 'decision':
                        event['incumbent']['x'] = 800

                actual = search({'x': 1}, caller_space, reused_runner,
                                strategy=strategy, clock=Ticks(), on_event=observe,
                                max_trials=2)
                self.assertEqual(actual, expected)
                self.assertEqual(actual['incumbent'], {'x': 3})
                self.assertEqual([trial['reason'] for trial in actual['trials']],
                                 ['quality_failed', 'confirmed_gain'])
                self.assertEqual([trial['candidate'] for trial in actual['trials']],
                                 [{'x': 2}, {'x': 3}])
                self.assertEqual([sample['result']['effective']['x']
                                  for sample in actual['trials'][0]['samples']],
                                 [1, 2])
                if strategy == 'coverage':
                    self.assertEqual(actual['coverage']['x']['attempted'], [2, 3])
                self.assertEqual([event['kind'] for event in actual['events']],
                                 [event['kind'] for event in expected['events']])
                self.assertTrue(verify_report(actual))

                for event in callback_refs:
                    if event['kind'] == 'before':
                        event['config']['x'] = 901
                    elif event['kind'] == 'after' and event['result'] is not None:
                        event['result']['details']['seen'] = 'retained mutation'
                    elif event['kind'] == 'decision':
                        event['incumbent']['x'] = 902
                for result in prior_refs:
                    result['elapsed_ns'] = 3
                    result['details']['seen'] = 'runner retained mutation'
                self.assertEqual(actual, expected)
                self.assertTrue(verify_report(actual))

    def test_legacy_coverage_formats_require_archival_opt_in_and_replay_separately(self):
        base = {'x': 1}
        space = {'x': [1, 2, 3]}

        def historical(measured, versioned):
            report = _search(base, space, measured, max_trials=2, seconds=1,
                             plateau=6, min_gain_pct=5, max_peak_bytes=100,
                             clock=Ticks(), legacy_coverage=not versioned,
                             strategy='coverage', cohort_policy='run/1')
            if versioned:
                report['plan']['cohort_policy'] = 'run/1'
            return report

        def dispatched_null(config, split, seed, timeout):
            if config['x'] == 2 and split == 'dev':
                return None
            return runner(config, split, seed, timeout)

        def faster(config, split, seed, timeout):
            result = runner(config, split, seed, timeout)
            result['elapsed_ns'] = 80 if config['x'] != 1 else 100
            return result

        reused_for_confirmation = hashlib.sha256(b'confirm-1').hexdigest()
        def reused_dev(config, split, seed, timeout):
            result = faster(config, split, seed, timeout)
            if split == 'dev' and config['x'] == 2:
                result['case_digest'] = reused_for_confirmation
                result['elapsed_ns'] = 100
            return result

        for versioned in (True, False):
            with self.subTest(versioned=versioned):
                for measured in (dispatched_null, faster, reused_dev):
                    report = historical(measured, versioned)
                    self.assertFalse(verify_report(report))
                    self.assertTrue(verify_report(report, allow_legacy=True))
                    if measured is dispatched_null:
                        self.assertEqual(report['trials'][0]['reason'], 'quarantine')
                        self.assertIsNone(report['trials'][0]['samples'][1]['result'])
                    elif measured is faster:
                        self.assertEqual(report['incumbent'], {'x': 2})
                        self.assertEqual(report['trials'][0]['decision'], 'promote')
                    else:
                        self.assertEqual(len(report['trials']), 2)
                        self.assertEqual(report['trials'][0]['reason'], 'cohort_mismatch')
                        self.assertEqual(report['trials'][1]['decision'], 'promote')

                    altered = copy.deepcopy(report)
                    altered['coverage']['x']['candidate_count'] += 1
                    self.assertFalse(verify_report(altered, allow_legacy=True))
                    altered = copy.deepcopy(report)
                    next(event for event in altered['events'] if event['kind'] == 'decision')['reason'] = 'invented'
                    self.assertFalse(verify_report(altered, allow_legacy=True))

        for versioned in (True, False):
            unknown = historical(faster, versioned)
            unknown['plan']['cohort_policy'] = 'run/99'
            self.assertFalse(verify_report(unknown, allow_legacy=True))

        current = search(base, space, faster, strategy='coverage',
                         seconds=1, max_trials=2, clock=Ticks())
        self.assertTrue(verify_report(current))
        self.assertTrue(verify_report(current, allow_legacy=True))
        classic = search(base, space, faster, strategy='classic',
                         seconds=1, max_trials=2, clock=Ticks())
        self.assertTrue(verify_report(classic))
        self.assertTrue(verify_report(classic, allow_legacy=True))
        self.assertNotIn('coverage', classic)

    def test_deadline_after_runner_return_preserves_result_and_stops(self):
        # The final completion check can expire after the runner has already
        # returned. Cover the first candidate and the last incumbent in the
        # reversed confirmation pair, where another arm must not be dispatched.
        for target, runner_count, completion_tick in (('candidate', 3, 9),
                                                       ('last_incumbent', 9, 27)):
            for offset in (-1, 0, 1):
                with self.subTest(target=target, offset=offset):
                    ticks = list(range(29))
                    ticks[completion_tick] = 1_000_000_000 + offset
                    for index in range(completion_tick + 1, len(ticks)):
                        ticks[index] = (1_000_000_000 - 1 if offset < 0
                                        else 1_000_000_000 + offset + index - completion_tick)
                    clock = SequenceClock(ticks)
                    calls = []
                    def measured(config, split, seed, timeout):
                        calls.append((config['x'], split, seed))
                        result = runner(config, split, seed, timeout)
                        if target == 'last_incumbent' and split.startswith('confirm-') and config['x'] == 1:
                            result['restored'] = False
                        return result

                    # Use a three-value space for the coverage deferred case;
                    # the selected candidate is still x=2.
                    strategy = 'coverage' if target == 'candidate' else 'classic'
                    space = {'x': [1, 2, 3]} if strategy == 'coverage' else {'x': [1, 2]}
                    r = search({'x': 1}, space, measured, strategy=strategy,
                               max_trials=1, seconds=1, clock=clock)
                    if target == 'candidate' and offset == -1:
                        self.assertEqual(r['stop'], 'trial_limit')
                        self.assertEqual(r['trials'][0]['decision'], 'promote')
                        self.assertEqual(r['incumbent'], {'x': 2})
                        self.assertEqual(r['coverage']['x']['attempted'], [2])
                        self.assertEqual(r['coverage']['x']['deferred'],
                                         [{'value': 3, 'reason': 'trial_limit'}])
                        self.assertTrue(verify_report(json.loads(json.dumps(r, sort_keys=True))))
                        continue
                    self.assertEqual(r['stop'], 'quarantine' if target == 'last_incumbent'
                                     else 'budget_exhausted')
                    trial = r['trials'][0]
                    self.assertEqual(r['incumbent'], {'x': 1})
                    self.assertEqual(trial['decision'], 'stop' if target == 'last_incumbent' else 'stop')
                    self.assertEqual(len(calls), runner_count)
                    result = trial['samples'][-1]['result']
                    self.assertIsNotNone(result)
                    after = [e for e in r['events'] if e['kind'] == 'after'][-1]
                    self.assertEqual(after['result'], result)
                    self.assertEqual(after['status'], 'quarantine' if result['restored'] is False else 'ok')
                    if target == 'candidate':
                        self.assertEqual(r['coverage']['x']['attempted'], [2])
                        self.assertEqual(r['coverage']['x']['deferred'],
                                         [{'value': 3, 'reason': 'budget_exhausted'}])
                    self.assertTrue(verify_report(json.loads(json.dumps(r, sort_keys=True))))
                    altered = copy.deepcopy(r)
                    completed_arm = [event for event in altered['events']
                                     if event['kind'] == 'after'][-1]
                    completed_arm['status'] = 'budget_exhausted'
                    self.assertFalse(verify_report(altered))
                    altered = copy.deepcopy(r)
                    altered['clock_trace'][completion_tick] = 1
                    self.assertFalse(verify_report(altered))

    def test_clock_rejects_invalid_initial_values_without_dispatch(self):
        for invalid in (-1, True, 1.5, '1', None):
            with self.subTest(tick=invalid):
                measured = CountingRunner()
                with self.assertRaises(ValueError):
                    search({'x': 1}, {'x': [1, 2]}, measured,
                           clock=SequenceClock([invalid]))
                self.assertEqual(measured.calls, [])

    def test_clock_regression_after_before_callback_does_not_dispatch(self):
        measured = CountingRunner()
        # start, before-dispatch budget check, then the check after callback.
        with self.assertRaises(ValueError):
            search({'x': 1}, {'x': [1, 2]}, measured,
                   clock=SequenceClock([10, 11, 10]))
        self.assertEqual(measured.calls, [])

    def test_clock_regression_after_runner_return_does_not_dispatch_again(self):
        measured = CountingRunner()
        # The baseline runner returns, then its completion tick regresses.
        with self.assertRaises(ValueError):
            search({'x': 1}, {'x': [1, 2]}, measured,
                   clock=SequenceClock([10, 11, 12, 11]))
        self.assertEqual(len(measured.calls), 1)

    def test_equal_adjacent_clock_ticks_are_valid(self):
        # Equal values are valid evidence of a clock with coarse resolution.
        report = search({'x': 1}, {'x': [1, 2]}, runner, max_trials=0,
                        clock=SequenceClock([7, 7, 7, 7, 7]))
        self.assertEqual(report['clock_trace'], [7, 7, 7, 7, 7])
        self.assertEqual(report['elapsed_ns'], 0)
        self.assertTrue(verify_report(json.loads(json.dumps(report))))

    def test_clock_trace_replay_rejects_incomplete_or_contradictory_reports(self):
        def tied(config, split, seed, timeout_s):
            result = runner(config, split, seed, timeout_s)
            result['elapsed_ns'] = 100
            return result

        reports = [
            self.run_search(tied),
            search({'x': 1}, {'x': [1, 2]}, tied, strategy='coverage', clock=Ticks()),
        ]
        for report in reports:
            with self.subTest(strategy=report['plan'].get('strategy', 'classic')):
                untouched = json.loads(json.dumps(report, sort_keys=True))
                self.assertTrue(verify_report(untouched))

                altered = copy.deepcopy(untouched)
                altered['clock_trace'].pop()
                self.assertFalse(verify_report(altered))

                altered = copy.deepcopy(untouched)
                altered['clock_trace'].append(altered['clock_trace'][-1])
                self.assertFalse(verify_report(altered))

                altered = copy.deepcopy(untouched)
                altered['clock_trace'][1] = altered['clock_trace'][0] - 1
                self.assertFalse(verify_report(altered))

                altered = copy.deepcopy(untouched)
                altered['elapsed_ns'] += 1
                self.assertFalse(verify_report(altered))

    def test_arm_output_and_exception_failures_are_sanitized_and_replayable(self):
        sentinel = 'private-runner-sentinel-7d91'

        def malformed(kind):
            if kind == 'details_value':
                return {'elapsed_ns': 1, 'correct': 1, 'total': 1, 'peak_bytes': 1,
                        'effective': {'x': 1}, 'case_digest': hashlib.sha256(b'ok').hexdigest(),
                        'restored': True, 'details': {'bad': object()}}
            if kind == 'nested_key':
                return {'elapsed_ns': 1, 'correct': 1, 'total': 1, 'peak_bytes': 1,
                        'effective': {'x': 1}, 'case_digest': hashlib.sha256(b'ok').hexdigest(),
                        'restored': True, 'details': {'nested': {1: 'bad'}}}
            circular = []
            circular.append(circular)
            return {'elapsed_ns': 1, 'correct': 1, 'total': 1, 'peak_bytes': 1,
                    'effective': {'x': 1}, 'case_digest': hashlib.sha256(b'ok').hexdigest(),
                    'restored': True, 'details': {'nested': circular}}

        for failure in ('details_value', 'nested_key', 'circular', 'exception'):
            for stage in ('baseline', 'development', 'confirmation'):
                with self.subTest(failure=failure, stage=stage):
                    calls = []

                    def run(config, split, seed, timeout):
                        calls.append((config['x'], split, seed))
                        target = (stage == 'baseline' and split == 'baseline'
                                  or stage == 'development' and split == 'dev'
                                  and config['x'] == 2 and seed == 17
                                  or stage == 'confirmation' and split == 'confirm-1'
                                  and config['x'] == 2)
                        if target:
                            if failure == 'exception':
                                raise RuntimeError(sentinel)
                            bad = malformed(failure)
                            bad['effective'] = config
                            return bad
                        result = runner(config, split, seed, timeout)
                        result['elapsed_ns'] = 100 if config['x'] == 1 else 50
                        return result

                    report = search({'x': 1}, {'x': [1, 2]}, run, strategy='coverage',
                                    clock=Ticks(), on_event=None)
                    expected = {'error': 'runner_exception' if failure == 'exception'
                                else 'invalid_runner_output', 'restored': False}
                    self.assertEqual(report['stop'], 'quarantine')
                    after = [e for e in report['events'] if e['kind'] == 'after']
                    failing = [e for e in after if e['result'] == expected]
                    self.assertEqual(len(failing), 1)
                    self.assertIs(failing[0], after[-1])
                    self.assertEqual(failing[0]['status'], 'quarantine')
                    self.assertEqual(len(calls), len(after))
                    sample_results = [report['baseline']]
                    if stage != 'baseline':
                        sample_results.extend(sample['result']
                                              for sample in report['trials'][0]['samples'])
                    self.assertEqual([event['result'] for event in after], sample_results)
                    self.assertNotIn(sentinel, json.dumps(report))
                    if stage == 'baseline':
                        self.assertEqual(report['baseline'], expected)
                        self.assertEqual(report['trials'], [])
                    else:
                        trial = report['trials'][0]
                        self.assertEqual(trial['reason'], 'quarantine')
                        self.assertEqual(trial['decision'], 'stop')
                        self.assertEqual(trial['after'], {'x': 1})
                        self.assertEqual(report['incumbent'], {'x': 1})
                        self.assertEqual(report['coverage']['x']['attempted'], [2])
                        self.assertEqual(report['coverage']['x']['candidate_count'], 1)
                    encoded = json.loads(json.dumps(report, sort_keys=True))
                    self.assertTrue(verify_report(encoded))
                    contradicted = copy.deepcopy(encoded)
                    next(event for event in contradicted['events']
                         if event['kind'] == 'after' and event['result'] == expected)['status'] = 'runner_error'
                    self.assertFalse(verify_report(contradicted))

    def test_coverage_wide_plan_rotation_limits_and_replay(self):
        # Sixteen axes at the supported plan width, mixing fixed axes, short
        # axes that exhaust before the ceiling, and 32-value axes with the
        # incumbent value in the middle of each list.
        declared_order = (
            'engine',
            'model', 'variant',
            'precision', 'quantization',
            'context',
            'memory',
            'alpha_axis', 'beta_axis', 'zeta_axis',
            'sched_autogroup_enabled', 'vm_swappiness',
            'address_mib', 'affinity', 'nice_delta', 'scheduler',
        )
        space = {
            'engine': [10, 20, 30, 40],
            'model': list(range(32)),
            'variant': ['fixed'],
            'precision': list(range(32)),
            'quantization': [1, 2, 3],
            'context': list(range(32)),
            'memory': [1024],
            'alpha_axis': list(range(32)),
            'beta_axis': [0, 1, 2, 3, 4],
            'zeta_axis': list(range(32)),
            'sched_autogroup_enabled': [0, 1],
            'vm_swappiness': list(range(32)),
            'address_mib': [128, 256, 512],
            'affinity': list(range(32)),
            'nice_delta': [-2, -1, 0, 1],
            'scheduler': list(range(32)),
        }
        base = {axis: values[len(values) // 2] for axis, values in space.items()}
        self.assertEqual(len(space), 16)
        self.assertEqual(max(len(values) for values in space.values()), 32)
        for axis in ('engine', 'model', 'precision', 'quantization', 'context',
                     'alpha_axis', 'beta_axis', 'zeta_axis', 'vm_swappiness',
                     'address_mib', 'affinity', 'nice_delta', 'scheduler'):
            idx = space[axis].index(base[axis])
            self.assertTrue(0 < idx < len(space[axis]) - 1, axis)

        def expected_rotation(count):
            # Independent round-robin derivation from declared priorities and
            # value order, starting with the incumbent value excluded.
            remaining = {axis: [v for v in space[axis] if v != base[axis]]
                         for axis in declared_order}
            proposals = []
            cursor = 0
            while len(proposals) < count:
                picked = False
                for offset in range(len(declared_order)):
                    idx = (cursor + offset) % len(declared_order)
                    axis = declared_order[idx]
                    if remaining[axis]:
                        value = remaining[axis].pop(0)
                        candidate = dict(base)
                        candidate[axis] = value
                        proposals.append((axis, value, candidate))
                        cursor = (idx + 1) % len(declared_order)
                        picked = True
                        break
                if not picked:
                    break
            return proposals

        def tie_runner_factory():
            calls = []

            def run(config, split, seed, timeout):
                calls.append((copy.deepcopy(config), split, seed))
                return dict(elapsed_ns=100, correct=1, total=1, peak_bytes=1,
                            effective=config,
                            case_digest=hashlib.sha256(f'{split}:{seed}'.encode()).hexdigest(),
                            restored=True, details={})

            return run, calls

        def reorder(mapping, keys):
            return {key: copy.deepcopy(mapping[key]) for key in keys}

        full_expected = expected_rotation(128)
        self.assertEqual(len(full_expected), 128)

        # Equal-priority axes supplied in reversed and interleaved insertion
        # orders must produce the exact same report and proposal sequence.
        reversed_keys = list(reversed(declared_order))
        interleaved_keys = (
            'scheduler', 'zeta_axis', 'vm_swappiness', 'variant', 'quantization',
            'nice_delta', 'model', 'memory', 'engine', 'context', 'beta_axis',
            'alpha_axis', 'affinity', 'address_mib', 'sched_autogroup_enabled',
            'precision',
        )
        full_runner, full_calls = tie_runner_factory()
        full_report = search(reorder(base, reversed_keys), reorder(space, reversed_keys),
                             full_runner, strategy='coverage', max_trials=128,
                             plateau=128, clock=Ticks())
        interleaved_runner, interleaved_calls = tie_runner_factory()
        interleaved_report = search(reorder(base, interleaved_keys),
                                    reorder(space, interleaved_keys),
                                    interleaved_runner, strategy='coverage',
                                    max_trials=128, plateau=128, clock=Ticks())

        full_json = json.dumps(full_report, sort_keys=True)
        self.assertEqual(full_json, json.dumps(interleaved_report, sort_keys=True))
        self.assertEqual(full_calls, interleaved_calls)
        # When max_trials and plateau are both 128 and every trial ties,
        # misses reaches plateau on trial 128, so plateau wins the tie.
        self.assertEqual(full_report['stop'], 'plateau')
        self.assertEqual(len(full_report['trials']), 128)
        self.assertEqual(full_report['incumbent'], base)

        # Verify exact proposal prefix, no baseline repeats, and early stop on
        # the first tied development pair.
        seen_candidates = set()
        self.assertEqual(full_calls[0], (base, 'baseline', 17))
        for index, ((axis, value, expected_cand), trial) in enumerate(
                zip(full_expected, full_report['trials'])):
            self.assertEqual(trial['before'], base)
            self.assertEqual(trial['candidate'], expected_cand)
            self.assertNotEqual(trial['candidate'], base)
            self.assertEqual(trial['decision'], 'reject')
            self.assertEqual(trial['reason'], 'insufficient_gain')
            self.assertEqual(trial['after'], base)
            self.assertEqual(len(trial['samples']), 2)
            self.assertEqual([(s['split'], s['seed'], s['lane']) for s in trial['samples']],
                             [('dev', 17, 'incumbent'), ('dev', 17, 'candidate')])
            pair_calls = full_calls[1 + 2 * index:3 + 2 * index]
            self.assertEqual(pair_calls, [(base, 'dev', 17), (expected_cand, 'dev', 17)])
            key = tuple(sorted(expected_cand.items()))
            self.assertNotIn(key, seen_candidates)
            seen_candidates.add(key)

        # Verify per-axis counts, attempted values, and remaining deferred
        # values with stop reason.
        expected_attempted = {axis: [] for axis in declared_order}
        for axis, value, _ in full_expected:
            expected_attempted[axis].append(value)
        for axis in declared_order:
            entry = full_report['coverage'][axis]
            is_fixed = len(space[axis]) == 1
            self.assertEqual(entry['fixed'], is_fixed)
            self.assertEqual(entry['attempted'], expected_attempted[axis])
            self.assertEqual(entry['candidate_count'], len(expected_attempted[axis]))
            expected_deferred = [
                {'value': v, 'reason': 'plateau'}
                for v in space[axis]
                if v != base[axis] and v not in expected_attempted[axis]
            ]
            self.assertEqual(entry['deferred'], expected_deferred)
        # Confirm fixed axes stayed empty and short axes exhausted completely.
        for axis in ('variant', 'memory'):
            self.assertTrue(full_report['coverage'][axis]['fixed'])
            self.assertEqual(full_report['coverage'][axis]['candidate_count'], 0)
            self.assertEqual(full_report['coverage'][axis]['deferred'], [])
        for axis in ('engine', 'quantization', 'beta_axis',
                     'sched_autogroup_enabled', 'address_mib', 'nice_delta'):
            self.assertEqual(full_report['coverage'][axis]['deferred'], [])
            self.assertEqual(full_report['coverage'][axis]['candidate_count'],
                             len(space[axis]) - 1)
        for axis in ('model', 'precision', 'context', 'alpha_axis', 'zeta_axis',
                     'vm_swappiness', 'affinity', 'scheduler'):
            self.assertGreater(len(full_report['coverage'][axis]['deferred']), 0)
            # Middle incumbent ensured values both before and after it were tried.
            attempted_vals = full_report['coverage'][axis]['attempted']
            self.assertIn(0, attempted_vals)
            self.assertTrue(all(v != base[axis] for v in attempted_vals))

        # Run a trial_limit-bounded search (max_trials=127, plateau=128) and a
        # shorter plateau search (max_trials=128, plateau=23) on the same space.
        limit_runner, limit_calls = tie_runner_factory()
        limit_report = search(reorder(base, interleaved_keys),
                              reorder(space, interleaved_keys),
                              limit_runner, strategy='coverage', max_trials=127,
                              plateau=128, clock=Ticks())
        self.assertEqual(limit_report['stop'], 'trial_limit')
        self.assertEqual(len(limit_report['trials']), 127)
        self.assertEqual(limit_report['trials'], full_report['trials'][:127])
        self.assertEqual(limit_calls, full_calls[:1 + 2 * 127])
        limit_attempted = {axis: [] for axis in declared_order}
        for axis, value, _ in full_expected[:127]:
            limit_attempted[axis].append(value)
        for axis in declared_order:
            entry = limit_report['coverage'][axis]
            self.assertEqual(entry['attempted'], limit_attempted[axis])
            self.assertEqual(entry['candidate_count'], len(limit_attempted[axis]))
            self.assertEqual(entry['deferred'], [
                {'value': v, 'reason': 'trial_limit'}
                for v in space[axis]
                if v != base[axis] and v not in limit_attempted[axis]
            ])

        short_plateau = 23
        short_runner, short_calls = tie_runner_factory()
        short_report = search(reorder(base, interleaved_keys),
                              reorder(space, interleaved_keys),
                              short_runner, strategy='coverage', max_trials=128,
                              plateau=short_plateau, clock=Ticks())
        self.assertEqual(short_report['stop'], 'plateau')
        self.assertEqual(len(short_report['trials']), short_plateau)
        self.assertEqual(short_report['trials'], full_report['trials'][:short_plateau])
        self.assertEqual(short_calls, full_calls[:1 + 2 * short_plateau])

        short_attempted = {axis: [] for axis in declared_order}
        for axis, value, _ in full_expected[:short_plateau]:
            short_attempted[axis].append(value)
        for axis in declared_order:
            entry = short_report['coverage'][axis]
            self.assertEqual(entry['attempted'], short_attempted[axis])
            self.assertEqual(entry['candidate_count'], len(short_attempted[axis]))
            self.assertEqual(entry['deferred'], [
                {'value': v, 'reason': 'plateau'}
                for v in space[axis]
                if v != base[axis] and v not in short_attempted[axis]
            ])
        self.assertEqual(short_report['coverage']['sched_autogroup_enabled']['deferred'], [])
        self.assertGreater(len(short_report['coverage']['engine']['deferred']), 0)

        # Replay each JSON round trip and reject tampered deferred values.
        full_replayed = json.loads(full_json)
        limit_replayed = json.loads(json.dumps(limit_report, sort_keys=True))
        short_replayed = json.loads(json.dumps(short_report, sort_keys=True))
        self.assertTrue(verify_report(full_replayed))
        self.assertTrue(verify_report(limit_replayed))
        self.assertTrue(verify_report(short_replayed))

        for label, report in (('trial_limit', limit_replayed), ('plateau', short_replayed)):
            with self.subTest(stop=label):
                tampered_drop = copy.deepcopy(report)
                tampered_drop['coverage']['model']['deferred'].pop()
                self.assertFalse(verify_report(tampered_drop))

                tampered_value = copy.deepcopy(report)
                tampered_value['coverage']['model']['deferred'][0]['value'] = base['model']
                self.assertFalse(verify_report(tampered_value))

                tampered_reason = copy.deepcopy(report)
                wrong_reason = 'plateau' if label == 'trial_limit' else 'trial_limit'
                tampered_reason['coverage']['model']['deferred'][0]['reason'] = wrong_reason
                self.assertFalse(verify_report(tampered_reason))

                tampered_extra = copy.deepcopy(report)
                tampered_extra['coverage']['engine']['deferred'].append(
                    {'value': base['engine'], 'reason': label})
                self.assertFalse(verify_report(tampered_extra))

                tampered_order = copy.deepcopy(report)
                deferred = tampered_order['coverage']['model']['deferred']
                deferred[0], deferred[1] = deferred[1], deferred[0]
                self.assertFalse(verify_report(tampered_order))

    def test_coverage_rejects_out_of_range_plans_without_dispatch(self):
        base_16 = {f'axis_{i:02d}': 0 for i in range(16)}
        space_16 = {key: [0, 1] for key in base_16}
        cases = (
            ('seventeen_axes', {**base_16, 'axis_16': 0}, {**space_16, 'axis_16': [0, 1]},
             dict(max_trials=1, plateau=1)),
            ('thirty_three_values', {'x': 0}, {'x': list(range(33))},
             dict(max_trials=1, plateau=1)),
            ('max_trials_over_limit', {'x': 0}, {'x': [0, 1]},
             dict(max_trials=129, plateau=1)),
            ('max_trials_negative', {'x': 0}, {'x': [0, 1]},
             dict(max_trials=-1, plateau=1)),
            ('plateau_over_limit', {'x': 0}, {'x': [0, 1]},
             dict(max_trials=1, plateau=129)),
            ('plateau_zero', {'x': 0}, {'x': [0, 1]},
             dict(max_trials=1, plateau=0)),
        )
        for name, base, space, limits in cases:
            with self.subTest(case=name):
                measured = CountingRunner()
                with self.assertRaises(ValueError):
                    search(base, space, measured, strategy='coverage',
                           clock=Ticks(), **limits)
                self.assertEqual(measured.calls, [])

if __name__ == '__main__':
    unittest.main()
