"""Tests for retrieval engine construction failures between action recording and assignment."""
from collections import defaultdict
from io import BytesIO
import json
from pathlib import Path
import sys
import tracemalloc
from types import SimpleNamespace
import unittest
from unittest.mock import patch

SKILL = Path(__file__).resolve().parents[1] / 'device-lab'
sys.path.insert(0, str(SKILL / 'scripts'))
import bench
import core
import protocol as wire
import retrieval as nn


class StepClock:
    """Deterministic monotonic clock advancing by one tick per read."""

    def __init__(self, tick=1):
        self.tick = tick
        self.value = 0

    def __call__(self):
        self.value += self.tick
        return self.value


class RetrievalConstructionFailureTests(unittest.TestCase):
    """Cover the gap between recording state['action'] and assigning control.active."""

    FLAGS = SimpleNamespace(isolated=1, dont_write_bytecode=1, optimize=0)

    @classmethod
    def setUpClass(cls):
        clock = StepClock(tick=wire.prepare().context['environment']['tick_ns'])
        with patch.object(bench.sys, 'platform', 'linux'), \
             patch.object(bench.sys, 'flags', cls.FLAGS), \
             patch.object(bench, 'clock', clock):
            cls.baseline = bench.experiment('scan', BytesIO(), bench.initial_state())
        cls.raw = wire.seal(cls.baseline)
        cls.entry = wire.expected_control(cls.baseline['context'])

    def run_main(self, args, stdin, stdout):
        stderr = BytesIO()
        old_handler = object()
        calls = []

        def signal_call(which, handler):
            calls.append(('signal', which, handler))
            return old_handler

        def timer_call(which, seconds):
            calls.append(('timer', which, seconds))
            return (0, 0)

        with patch.object(bench.sys, 'platform', 'linux'), \
             patch.object(bench.sys, 'flags', self.FLAGS), \
             patch.object(bench.signal, 'signal', side_effect=signal_call), \
             patch.object(bench.signal, 'setitimer', side_effect=timer_call), \
             patch.object(bench.sys, 'stdin', type('Input', (), {'buffer': stdin})()), \
             patch.object(bench.sys, 'stdout', type('Output', (), {'buffer': stdout})()), \
             patch.object(bench.sys, 'stderr', type('Error', (), {'buffer': stderr})()):
            code = bench.main(args)
        return code, stdout.getvalue(), stderr.getvalue(), calls, old_handler

    def assert_watchdog_restored(self, calls, old_handler):
        self.assertEqual(calls, [
            ('signal', bench.signal.SIGALRM, bench.deadline),
            ('timer', bench.signal.ITIMER_REAL, bench.LIMITS['wall_seconds']),
            ('timer', bench.signal.ITIMER_REAL, 0),
            ('signal', bench.signal.SIGALRM, old_handler),
        ])

    def _run_scenario(self, plan, exc, *, mode='experiment', readback_mode='match'):
        """Inject a partially initialized trial constructor failure and record calls."""
        engine_type = nn.PLANS[plan]
        args = ['baseline'] if plan == 'scan' else ['compare', '--candidate', plan]
        source = BytesIO() if plan == 'scan' else BytesIO(self.raw)
        clock = StepClock(tick=self.baseline['context']['environment']['tick_ns'])
        bad_digest = core.digest('mismatched_control')

        scan_inits = []
        trial_inits = []
        trial_predictions = []
        probes = []
        incumbent = []

        original_scan_init = nn.Scan.__init__
        original_scan_predict = nn.Scan.predict
        original_readback = bench.Control.readback

        def partial_init(engine, docs):
            nn.Engine.__init__(engine, docs)
            if plan == 'cached':
                engine.terms = [frozenset(docs[0][1].split())]
                engine.splits = 1
            elif plan == 'index':
                postings = defaultdict(list)
                for word in set(docs[0][1].split()):
                    postings[word].append(0)
                engine.postings = postings
                engine.splits = 1
            else:
                engine.splits = 1
                engine.visits = 1
                engine._partial_terms = [frozenset(docs[0][1].split())]
            trial_inits.append(engine)
            raise exc

        def scan_init(engine, docs):
            scan_inits.append(engine)
            if plan == 'scan' and len(scan_inits) >= 2:
                return partial_init(engine, docs)
            return original_scan_init(engine, docs)

        def scan_predict(engine, query):
            if incumbent and engine is not incumbent[0]:
                trial_predictions.append((engine, query))
            return original_scan_predict(engine, query)

        def candidate_predict(engine, query):
            trial_predictions.append((engine, query))
            raise AssertionError('incomplete trial engine predicted')

        def readback(control, task):
            probes.append(control.active)
            if len(probes) == 1:
                incumbent.append(control.active)
                return original_readback(control, task)
            if readback_mode == 'mismatch':
                return bad_digest
            if readback_mode == 'raise':
                raise RuntimeError('private readback sentinel')
            return original_readback(control, task)

        with patch.object(bench.sys, 'platform', 'linux'), \
             patch.object(bench.sys, 'flags', self.FLAGS), \
             patch.object(bench, 'clock', clock), \
             patch.object(bench.Control, 'readback', readback), \
             patch.object(bench, 'grade', side_effect=AssertionError('grade called')) as grade, \
             patch.object(bench, 'decision', side_effect=AssertionError('decision called')) as decision, \
             patch.object(nn.Scan, '__init__', scan_init), \
             patch.object(nn.Scan, 'predict', scan_predict):
            if plan == 'scan':
                if mode == 'experiment':
                    state = bench.initial_state()
                    with self.assertRaises(core.Invalid if readback_mode == 'mismatch'
                                           else (RuntimeError if readback_mode == 'raise' else type(exc))) as caught:
                        bench.experiment(plan, source, state)
                    outcome = (state, caught.exception)
                else:
                    outcome = self.run_main(args, source, BytesIO())
            else:
                with patch.object(engine_type, '__init__', partial_init), \
                     patch.object(engine_type, 'predict', candidate_predict):
                    if mode == 'experiment':
                        state = bench.initial_state()
                        with self.assertRaises(core.Invalid if readback_mode == 'mismatch'
                                               else (RuntimeError if readback_mode == 'raise' else type(exc))) as caught:
                            bench.experiment(plan, source, state)
                        outcome = (state, caught.exception)
                    else:
                        outcome = self.run_main(args, source, BytesIO())

        # Common structural invariants across every scenario.
        self.assertEqual(len(incumbent), 1)
        self.assertEqual(len(probes), 2)
        self.assertIs(probes[0], incumbent[0])
        self.assertIs(probes[1], incumbent[0])
        self.assertEqual(len(trial_inits), 1)
        self.assertIsNot(trial_inits[0], incumbent[0])
        self.assertEqual(len(scan_inits), 2 if plan == 'scan' else 1)
        self.assertIs(scan_inits[0], incumbent[0])
        self.assertEqual(trial_predictions, [])
        grade.assert_not_called()
        decision.assert_not_called()
        self.assertFalse(tracemalloc.is_tracing())

        # Verify partial initialization actually occurred on the discarded engine.
        incomplete = trial_inits[0]
        if plan == 'cached':
            self.assertEqual(len(incomplete.terms), 1)
        elif plan == 'index':
            self.assertTrue(incomplete.postings)
        else:
            self.assertEqual(len(incomplete._partial_terms), 1)
        self.assertEqual(incomplete.splits, 1)

        return outcome, bad_digest

    def test_trial_construction_failures_restore_incumbent_and_release_tracer(self):
        cases = (
            ('memory', lambda: MemoryError('private memory sentinel')),
            ('runtime', lambda: RuntimeError('private runtime sentinel')),
            ('interrupt', lambda: KeyboardInterrupt('private interrupt sentinel')),
        )
        for plan in ('scan', 'cached', 'index'):
            for label, make_exc in cases:
                with self.subTest(plan=plan, error=label):
                    (state, _), _ = self._run_scenario(plan, make_exc(), mode='experiment', readback_mode='match')
                    self.assertEqual(state['action'], 'local_' + plan)
                    self.assertEqual(state['restoration'], {
                        'status': 'match',
                        'entry_sha256': self.entry,
                        'readback_sha256': self.entry,
                    })
                    self.assertEqual(state['cleanup'], 'released_no_persistence')

    def test_main_trial_construction_failures_emit_sanitized_diagnostics(self):
        cases = (
            ('memory', lambda: MemoryError('private memory sentinel'), 1, 'failed', 'allocation_limit'),
            ('runtime', lambda: RuntimeError('private runtime sentinel'), 1, 'failed', 'local_check_failed'),
            ('interrupt', lambda: KeyboardInterrupt('private interrupt sentinel'), 130, 'interrupted', 'budget_or_stop'),
        )
        for plan in ('scan', 'cached', 'index'):
            for label, make_exc, code_expected, outcome_expected, reason_expected in cases:
                with self.subTest(plan=plan, error=label):
                    (code, raw, err, calls, old), _ = self._run_scenario(
                        plan, make_exc(), mode='main', readback_mode='match')
                    self.assertEqual(code, code_expected)
                    self.assertEqual(raw, b'')
                    self.assertNotIn(b'private', err)
                    error = json.loads(err)
                    self.assertEqual(error['schema'], 'device-lab/error/1')
                    self.assertEqual(error['outcome'], outcome_expected)
                    self.assertEqual(error['reason'], reason_expected)
                    self.assertEqual(error['origin'], 'unknown')
                    self.assertEqual(error['action'], 'local_' + plan)
                    self.assertEqual(error['cleanup'], 'released_no_persistence')
                    self.assertEqual(error['restoration'], {
                        'status': 'match',
                        'entry_sha256': self.entry,
                        'readback_sha256': self.entry,
                    })
                    self.assertIsNone(error['result'])
                    self.assertIsNone(error['grading'])
                    self.assertEqual(error['decision'], 'stop')
                    self.assertEqual(error['authority'], 'none')
                    self.assertEqual(error['confirmation'], 'not_verified')
                    self.assertEqual(error['confirmed_frontier'], [])
                    self.assertEqual(error['persistence'], 'none')
                    self.assert_watchdog_restored(calls, old)

    def test_construction_failure_with_mismatched_restoration_readback(self):
        cases = (
            ('memory', lambda: MemoryError('private memory sentinel')),
            ('runtime', lambda: RuntimeError('private runtime sentinel')),
            ('interrupt', lambda: KeyboardInterrupt('private interrupt sentinel')),
        )
        for plan in ('scan', 'cached', 'index'):
            for label, make_exc in cases:
                with self.subTest(plan=plan, error=label):
                    (code, raw, err, calls, old), bad_digest = self._run_scenario(
                        plan, make_exc(), mode='main', readback_mode='mismatch')
                    self.assertEqual(code, 1)
                    self.assertEqual(raw, b'')
                    self.assertNotIn(b'private', err)
                    error = json.loads(err)
                    self.assertEqual(error['schema'], 'device-lab/error/1')
                    self.assertEqual(error['outcome'], 'failed')
                    self.assertEqual(error['reason'], 'control_readback_failed')
                    self.assertEqual(error['action'], 'local_' + plan)
                    self.assertEqual(error['cleanup'], 'released_readback_unverified')
                    self.assertEqual(error['restoration'], {
                        'status': 'mismatch',
                        'entry_sha256': self.entry,
                        'readback_sha256': bad_digest,
                    })
                    self.assertIsNone(error['result'])
                    self.assertIsNone(error['grading'])
                    self.assertEqual(error['decision'], 'stop')
                    self.assert_watchdog_restored(calls, old)

    def test_construction_failure_with_raised_restoration_readback(self):
        cases = (
            ('memory', lambda: MemoryError('private memory sentinel')),
            ('runtime', lambda: RuntimeError('private runtime sentinel')),
            ('interrupt', lambda: KeyboardInterrupt('private interrupt sentinel')),
        )
        for plan in ('scan', 'cached', 'index'):
            for label, make_exc in cases:
                with self.subTest(plan=plan, error=label):
                    (code, raw, err, calls, old), _ = self._run_scenario(
                        plan, make_exc(), mode='main', readback_mode='raise')
                    self.assertEqual(code, 1)
                    self.assertEqual(raw, b'')
                    self.assertNotIn(b'private', err)
                    error = json.loads(err)
                    self.assertEqual(error['schema'], 'device-lab/error/1')
                    self.assertEqual(error['outcome'], 'failed')
                    self.assertEqual(error['reason'], 'local_check_failed')
                    self.assertEqual(error['action'], 'local_' + plan)
                    self.assertEqual(error['cleanup'], 'released_readback_unverified')
                    self.assertEqual(error['restoration'], {
                        'status': 'unknown',
                        'entry_sha256': self.entry,
                        'readback_sha256': None,
                    })
                    self.assertIsNone(error['result'])
                    self.assertIsNone(error['grading'])
                    self.assertEqual(error['decision'], 'stop')
                    self.assert_watchdog_restored(calls, old)

    def test_recovery_after_construction_failure_completes_clean_baseline(self):
        self._run_scenario('index', MemoryError('private memory sentinel'),
                           mode='experiment', readback_mode='match')
        clock = StepClock(tick=self.baseline['context']['environment']['tick_ns'])
        with patch.object(bench.sys, 'platform', 'linux'), \
             patch.object(bench.sys, 'flags', self.FLAGS), \
             patch.object(bench, 'clock', clock):
            clean = bench.experiment('scan', BytesIO(), bench.initial_state())
        self.assertEqual(clean['kind'], 'baseline')
        self.assertEqual(clean['after']['outcome'], 'completed')
        self.assertEqual(clean['restoration']['status'], 'match')
        self.assertEqual(clean['cleanup'], 'released_no_persistence')
        self.assertFalse(tracemalloc.is_tracing())


if __name__ == '__main__':
    unittest.main(verbosity=2)
