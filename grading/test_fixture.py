"""P15-backed integration proofs, all disposable and strictly synthetic."""

from dataclasses import asdict, replace
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from measurement import IntegrityError, Invalid, Journal, canonical, digest

from . import Fixture
from .demo import exercise, scripted
from .oracles import LANES, MAX_ACTION, MAX_ACTIONS, MAX_REPLY


class FixtureTests(unittest.TestCase):
    def setUp(self):
        self.base = Path(self.enterContext(TemporaryDirectory(
            prefix='.fixture-', dir=Path(__file__).parent)))
        self.journal = Journal.create(self.base, 'fixture')

    def evidence(self, key):
        result = json.loads((self.base / 'fixture' / 'raw' / key).read_bytes())
        self.assertEqual(digest(result), key)
        return result

    def events(self, kind):
        return [r for r in self.journal.records() if r['event']['kind'] == kind]

    def _append_independent_intent(self, writer):
        """Advance this journal through a valid, unrelated synthetic intent."""
        template = next(r['event'] for r in writer.records()
                        if r['event']['kind'] == 'before')
        mid = 'synthetic.independent.intent'
        context = dict(template['data'])
        context.update(request_id=mid, session_id=mid, transaction_id=mid)
        return writer.append({
            'schema': template['schema'], 'event_id': mid + '.before', 'kind': 'before',
            'measurement_id': mid, 'producer': template['producer'],
            'data': context, 'cause': None, 'utc': '2000-01-01T00:00:00Z',
            'clock_id': 'independent.simulated', 'monotonic_ns': 0,
        })

    def _drift(self, host):
        writer = Journal(self.base, 'fixture')
        drift_tip = self._append_independent_intent(writer)
        writer.verify(expected_tip=drift_tip)
        self.assertNotEqual(drift_tip, host._tip)
        self.assertEqual(Journal(self.base, 'fixture').verify(), drift_tip)
        return drift_tip

    def test_fault_proof_exact_aggregate(self):
        aggregate = exercise(self.journal)
        report = json.loads(aggregate)
        self.assertEqual(canonical(report) + b'\n', aggregate)
        self.assertEqual(report['transport'], 'scripted_local')
        self.assertEqual(report['evidence'], 'simulated')
        self.assertIsNone(report['blind_model_selection'])
        self.assertIsNone(report['device_evidence'])
        self.assertEqual(report['live_measurements'], dict.fromkeys(LANES))
        self.assertEqual(report['selection'], {'direct_tool': 'prescribed', 'fresh_openclaw': 'unknown'})
        self.assertIsNone(report['modalities']['native_support'])
        self.assertEqual(report['modalities']['video'], 'unsupported')
        a, b = (report[k] for k in LANES)
        self.assertEqual((a['verified_positive'], b['verified_positive']), (14, 9))
        self.assertEqual((a['cases'], b['cases']), (16, 16))
        self.assertEqual((a['occupied_ns'], b['occupied_ns']), (16_000_000_000, 37_000_000_000))
        self.assertEqual((a['vu_per_min_ratio'], b['vu_per_min_ratio']), ([105, 2], [540, 37]))
        self.assertEqual(report['fresh_minus_direct_vu_per_min_ratio'], [-2805, 74])
        self.assertEqual((a['verdict'], b['verdict']), ('pass', 'fail'))
        self.assertEqual((b['expired'], b['expired_before_call']), (2, 1))
        self.assertEqual((b['state_mismatches'], b['false_actions']), (1, 3))
        self.assertEqual((b['refusal_accuracy'], b['unnecessary_refusal_rate']), ([1, 2], [1, 14]))
        self.assertEqual((b['calls_per_success'], b['tool_calls_per_success']), ([17, 9], [4, 9]))
        self.assertEqual(b['visible_ttft'], {'samples': 14, 'p50_ns': 300_000_000, 'p95_ns': 300_000_000})
        self.assertEqual(b['occupied_latency'], {'samples': 16, 'p50_ns': 2_000_000_000,
                                                 'p95_ns': 5_250_000_000})
        self.assertEqual(b['variant_accuracy']['perturbed']['accuracy'], [5, 8])

    def test_real_p15_fixture_replay_and_proof_bindings(self):
        from collections import defaultdict

        report = json.loads(exercise(self.journal))
        journal = Journal(self.base, 'fixture')
        journal.verify(expected_tip=self.journal.verify())
        projection = json.loads(journal.project())
        self.assertEqual(projection['confirmed_frontier'], [])
        self.assertEqual(len(projection['history']), 2)
        # All remaining lookups refer to one completed, unchanged journal.
        by_kind = defaultdict(list)
        for record in self.journal.records():
            by_kind[record['event']['kind']].append(record)
        self.assertFalse(by_kind['confirmation'])
        for i, lane in enumerate(LANES):
            view = projection['history'][i]
            self.assertEqual((view['stage'], view['next_decision'], view['origin']),
                             ('closed', 'hold', 'dry_run'))
            self.assertFalse(view['eligible'] or view['missing_raw'])
            for field in ('vu_per_min_ratio', 'verified_positive', 'negative_failures', 'occupied_ns'):
                self.assertEqual(view[field], report[lane][field])
            before = by_kind['before'][i]
            self.assertIsNone(before['event']['data']['release_id'])
            self.assertEqual(before['event']['data']['lane'], lane)
            grade = by_kind['grade'][i]['event']
            producers = {by_kind[k][i]['event']['producer']
                         for k in ('before', 'authority', 'action', 'after', 'restoration', 'grade')}
            self.assertEqual(len(producers), 6)
            proof = self.evidence(grade['data']['proof'])
            self.assertEqual(proof['intent'], before['digest'])
            self.assertEqual(proof['after'], by_kind['after'][i]['digest'])
            self.assertEqual(proof['restoration'], grade['cause'])
            self.assertEqual(proof['rubric'], before['event']['data']['inputs']['rubric'])
            self.assertEqual(proof['result'], report[lane])
            captures = self.evidence(proof['observations'])['captures']
            self.assertEqual([c['ordinal'] for c in captures], list(range(1, 17)))
            self.assertEqual(digest([c['prompt_sha256'] for c in captures]),
                             before['event']['data']['inputs']['prompts'])
            self.assertEqual(sum(c['clock']['end_ns'] - c['clock']['start_ns'] for c in captures),
                             view['occupied_ns'])

    def test_aggregate_is_repeatable_across_distinct_development_attempts(self):
        first = exercise(self.journal)
        self.assertEqual(first, exercise(self.journal, run=2))
        with self.assertRaises(PermissionError):
            Fixture(self.journal, run=1)

    def test_semantic_answers_survive_private_historical_replay(self):
        """Grade equivalent bytes semantically and retain only private captures."""
        from itertools import permutations
        from .demo import _solve
        def complete(host):
            tick = 0
            ordinal = 0
            while (packet := host.prompt()) is not None:
                observed = scripted(packet, tick, faults=False)
                envelope = json.loads(packet)
                direct = 'tool' in envelope
                data = envelope['arguments']['data'] if direct else envelope['data']
                skill = envelope['tool'].removeprefix('synthetic.') if direct else next(
                    name for name, field in {
                        'coding': 'a', 'reasoning': 'edges', 'retrieval': 'notes',
                        'recall': 'stream', 'mock': 'bins', 'raster': 'gray8',
                        'audio': 'pcm16le'}.items() if field in data)
                variant = (ordinal % 16) // 8
                if skill == 'coding':
                    if variant == 0:
                        # A different postfix tree, algebraically identical on -8..8.
                        answer = ['x', 'x', '*', data['a'], '*', 'x', data['b'], '*',
                                  '+', data['c'], '+']
                    else:
                        # Valid postfix program with a one-x error: it agrees only at x=0.
                        answer = [data['a'], 'x', '*', data['b'] + 1, '+', 'x', '*',
                                  data['c'], '+']
                elif skill == 'reasoning':
                    # Enumerate simple paths from the generated graph itself. Base
                    # has a genuine tie at 5; perturbed has a unique minimum at 6.
                    edges = {(src, dst): cost for src, dst, cost in data['edges']}
                    middle = sorted({node for edge in edges for node in edge}
                                    - {data['start'], data['goal']})
                    paths = []
                    for size in range(len(middle) + 1):
                        for order in permutations(middle, size):
                            path = [data['start'], *order, data['goal']]
                            steps = list(zip(path, path[1:]))
                            if all(step in edges for step in steps):
                                paths.append((sum(edges[step] for step in steps), path))
                    minimum = min(cost for cost, _ in paths)
                    minima = [path for cost, path in paths if cost == minimum]
                    if variant == 0:
                        self.assertGreaterEqual(len(minima), 2)
                        scripted_path = _solve('synthetic.reasoning', data)
                        answer = next(path for path in minima if path != scripted_path)
                    else:
                        self.assertEqual(len(minima), 1)
                        answer = next(path for cost, path in paths if cost > minimum)
                else:
                    answer = _solve('synthetic.' + skill, data)
                if skill == 'mock' and not data['enabled']:
                    answer = None  # Preserve the scripted explicit refusal.
                # Keep protocol JSON valid while changing whitespace/key order.
                if answer is not None:
                    observed['reply'] = json.dumps({'answer': answer}, separators=(', ', ': '),
                                                   ensure_ascii=True).encode()
                tick = observed['span'].end_ns
                host.record(**observed)
                ordinal += 1
            return json.loads(host.report())

        report = complete(Fixture(self.journal))
        direct, fresh = (report[name] for name in LANES)
        for lane in (direct, fresh):
            self.assertEqual(lane['verified_positive'], 12)
            self.assertEqual(lane['correct'], 14)
            self.assertEqual({name: (row['cases'], row['correct'])
                              for name, row in lane['family_accuracy'].items()}, {
                                  'audio': (2, 2), 'coding': (2, 1), 'mock': (4, 4),
                                  'raster': (2, 2), 'reasoning': (2, 1),
                                  'recall': (2, 2), 'retrieval': (2, 2)})
            self.assertEqual({name: (row['cases'], row['correct'])
                              for name, row in lane['variant_accuracy'].items()}, {
                                  'base': (8, 8), 'perturbed': (8, 6)})
        self.assertEqual(direct['vu_per_min_ratio'], [45, 1])
        self.assertEqual(fresh['vu_per_min_ratio'], [45, 2])
        self.assertEqual(report['fresh_minus_direct_vu_per_min_ratio'], [-45, 2])

        # The durable proof contains exact private answer bytes. Public output
        # exposes neither the answer field nor the supplied JSON spelling.
        self.assertNotIn(b'"answer"', canonical(report))
        self.assertNotIn(b'"answer": ', canonical(report))
        observations = self.evidence(self.events('grade')[0]['event']['data']['proof'])
        captures = self.evidence(observations['observations'])['captures']
        first = captures[0]['reply']
        self.assertEqual(json.loads(bytes.fromhex(first)), {'answer': ['x', 'x', '*', 1,
                                                                        '*', 'x', 1, '*', '+',
                                                                        -1, '+']})
        self._reopen()
        historical = complete(Fixture(self.journal, run=2))
        projection = json.loads(self.journal.project())
        self.assertEqual(len(projection['history']), 4)
        self.assertEqual((historical[LANES[0]]['verified_positive'],
                          historical[LANES[1]]['verified_positive']), (12, 12))

    def test_unchanged_completed_fixture_exports_repeatedly(self):
        host = self._complete(1)
        report = host.report()
        self.assertEqual(report, host.report())
        self.assertEqual(report, host.report())

    def test_independent_journal_advance_blocks_prompt_and_keeps_confirmation_spent(self):
        host = Fixture(self.journal, 'confirmation')
        drift_tip = self._drift(host)
        with self.assertRaises(IntegrityError):
            host.prompt()
        confirmation_starts = [r for r in self.events('before')
                               if r['event']['measurement_id'].startswith('p18.confirmation.')]
        self.assertEqual(len(confirmation_starts), 1)
        self.assertEqual(len(self.events('grade')), 0)
        self.assertEqual(Journal(self.base, 'fixture').verify(), drift_tip)
        with self.assertRaises(PermissionError):
            Fixture(Journal(self.base, 'fixture'), 'confirmation', run=9)

    def test_independent_advance_before_closing_slot_does_not_grade_or_start_fresh(self):
        host = Fixture(self.journal)
        tick = 0
        for _ in range(15):
            tick = self._record_duration(host, tick, 1_000_000_000)
        self._drift(host)
        with self.assertRaises(IntegrityError):
            self._record_duration(host, tick, 1_000_000_000)
        self.assertEqual(len(self.events('grade')), 0)
        development_starts = [r for r in self.events('before')
                              if r['event']['measurement_id'].startswith('p18.dev.1.')]
        self.assertEqual(len(development_starts), 1)
        self.assertEqual(len(self.events('after')), 0)

    def test_independent_advance_after_pair_blocks_report_without_stale_aggregate(self):
        host = self._complete(1)
        grades_before = len(self.events('grade'))
        starts_before = len([r for r in self.events('before')
                             if r['event']['measurement_id'].startswith('p18.dev.1.')])
        self._drift(host)
        with self.assertRaises(IntegrityError):
            host.report()
        self.assertEqual(len(self.events('grade')), grades_before)
        self.assertEqual(len([r for r in self.events('before')
                              if r['event']['measurement_id'].startswith('p18.dev.1.')]), starts_before)

    def test_independent_advance_between_projection_and_final_pin_check(self):
        from unittest.mock import patch

        host = self._complete(1)
        writer = Journal(self.base, 'fixture')
        check_pair = host._check_pair
        checked = False

        def check_pair_then_advance(projection, records):
            nonlocal checked
            result = check_pair(projection, records)
            checked = True
            self._append_independent_intent(writer)
            return result

        with (patch.object(host, '_check_pair', side_effect=check_pair_then_advance),
              patch.object(self.journal, 'verify', wraps=self.journal.verify) as verify):
            with self.assertRaises(IntegrityError):
                host.report()
        verify.assert_called_once_with(expected_tip=host._tip)
        self.assertTrue(checked)
        self.assertNotEqual(Journal(self.base, 'fixture').verify(), host._tip)
        self.assertEqual(len(self.events('grade')), 2)
        development_starts = [r for r in self.events('before')
                              if r['event']['measurement_id'].startswith('p18.dev.1.')]
        self.assertEqual(len(development_starts), 2)

    def _run_with_setup_fault(self, field, *, reopen=False, budget_failure=False):
        """Substitute valid existing raw objects into synthetic setup receipts."""
        from unittest.mock import patch

        append = self.journal.append
        substitute = self.journal.put_raw(canonical({'synthetic': 'unrelated-valid-proof',
                                                     'lane': 'existing-object'}))

        def append_fault(event):
            kind = event['kind']
            if kind in ('authority', 'lease', 'snapshot', 'restoration'):
                event = dict(event)
                data = dict(event['data'])
                if field == 'mock-only' and kind == 'authority':
                    data['proof'] = substitute
                elif field == 'isolated-bins' and kind == 'lease':
                    data['proof'] = substitute
                elif field in ('target_id', 'lease_id', 'boot_id', 'fence') and kind == 'lease':
                    data[field] = {
                        'target_id': event['measurement_id'] + '.other-target',
                        'lease_id': event['measurement_id'] + '.other-lease',
                        'boot_id': 'other-boot', 'fence': 2,
                    }[field]
                elif field in ('empty-workspace', 'discard-on-exit') and kind == 'snapshot':
                    data['entry' if field == 'empty-workspace' else 'armed'] = substitute
                    if field == 'empty-workspace':
                        self._replacement_entry = substitute
                elif field == 'discarded-bins' and kind == 'restoration':
                    data['proof'] = substitute
                event['data'] = data
            if field == 'empty-workspace' and kind == 'restoration':
                event = dict(event)
                data = dict(event['data'])
                data['readback'] = self._replacement_entry
                event['data'] = data
            return append(event)

        with patch.object(self.journal, 'append', side_effect=append_fault):
            host = Fixture(self.journal)
            if budget_failure:
                with self.assertRaisesRegex(RuntimeError, 'lane budget'):
                    self._record_duration(host, 0, 80_000_000_000)
            else:
                tick = 0
                while (packet := host.prompt()) is not None:
                    data = scripted(packet, tick)
                    host.record(**data)
                    tick = data['span'].end_ns
        self.journal.verify()
        if reopen:
            self._reopen()
            host = self._complete(2)
        with self.assertRaises(IntegrityError):
            host.report()

    def test_export_rejects_setup_and_reset_receipt_substitutions(self):
        for field in ('mock-only', 'isolated-bins', 'target_id', 'lease_id', 'boot_id', 'fence',
                      'empty-workspace', 'discard-on-exit', 'discarded-bins'):
            with self.subTest(field=field):
                self.setUp()
                self._run_with_setup_fault(field)

    def test_export_rejects_setup_substitution_in_historical_lane_after_reopen(self):
        self._run_with_setup_fault('empty-workspace', reopen=True)

    def test_export_rejects_setup_substitution_with_budget_failure_after_reopen(self):
        self._run_with_setup_fault('isolated-bins', reopen=True, budget_failure=True)

    def _run_with_lifecycle_identity_fault(self, kind, field, *, reopen=False,
                                           budget_failure=False):
        """Substitute an identity while keeping the journal structurally valid."""
        from unittest.mock import patch

        append = self.journal.append
        changed = False

        def append_fault(event):
            nonlocal changed
            if event['kind'] == kind and not changed:
                changed = True
                event = dict(event)
                if field == 'producer':
                    event['producer'] = 'substitute-' + kind
                else:
                    event['event_id'] = event['measurement_id'] + '.substitute-' + kind
            return append(event)

        with patch.object(self.journal, 'append', side_effect=append_fault):
            host = Fixture(self.journal, run=1)
            if budget_failure:
                with self.assertRaisesRegex(RuntimeError, 'lane budget'):
                    self._record_duration(host, 0, 80_000_000_000)
            else:
                tick = 0
                while (packet := host.prompt()) is not None:
                    data = scripted(packet, tick)
                    host.record(**data)
                    tick = data['span'].end_ns
        self.assertTrue(changed)
        self.journal.verify()
        if reopen:
            self._reopen()
            host = self._complete(2)
        tip = self.journal.verify()
        root = self.base / 'fixture'
        before = {p.relative_to(root): p.read_bytes() for p in root.rglob('*') if p.is_file()}
        with self.assertRaises(IntegrityError):
            host.report()
        after = {p.relative_to(root): p.read_bytes() for p in root.rglob('*') if p.is_file()}
        self.assertEqual(after, before)
        self.journal.verify(expected_tip=tip)

    def test_export_rejects_substituted_lifecycle_producers_and_event_ids(self):
        # Each of these substitutions remains unique among lifecycle producers,
        # so generic producer separation alone cannot explain the rejection.
        for field in ('producer', 'event_id'):
            for kind in ('action', 'after', 'restoration', 'grade'):
                with self.subTest(field=field, kind=kind):
                    self.setUp()
                    self._run_with_lifecycle_identity_fault(kind, field)

    def test_export_rejects_historical_lifecycle_identities_after_reopen(self):
        for kind, field in (('after', 'producer'), ('action', 'event_id'),
                            ('restoration', 'producer'), ('grade', 'event_id')):
            with self.subTest(kind=kind, field=field):
                self.setUp()
                self._run_with_lifecycle_identity_fault(kind, field, reopen=True)

    def test_export_rejects_stopped_lane_lifecycle_identities_after_reopen(self):
        for kind, field in (('after', 'producer'), ('restoration', 'event_id')):
            with self.subTest(kind=kind, field=field):
                self.setUp()
                self._run_with_lifecycle_identity_fault(kind, field, reopen=True,
                                                        budget_failure=True)

    def _run_with_resource_fault(self, change, *, budget_failure=False):
        """Keep a malformed but P15-valid synthetic resource reading in history."""
        from unittest.mock import patch

        append = self.journal.append
        injected = False

        def append_fault(event):
            nonlocal injected
            if event['kind'] == 'after' and not injected and '_grade_uncertainty' not in change:
                event = dict(event)
                data = dict(event['data'])
                result = dict(data['result'])
                resources = dict(result['resources'])
                resources.update(change)
                result['resources'] = resources
                data['result'] = result
                event['data'] = data
                injected = True
            elif event['kind'] == 'grade' and '_grade_uncertainty' in change and not injected:
                event = dict(event)
                data = dict(event['data'])
                data['uncertainty'] = change['_grade_uncertainty']
                event['data'] = data
                injected = True
            return append(event)

        with patch.object(self.journal, 'append', side_effect=append_fault):
            first = Fixture(self.journal, run=12)
            if budget_failure:
                with self.assertRaisesRegex(RuntimeError, 'lane budget'):
                    self._record_duration(first, 0, 84_000_000_000)
            else:
                tick = 0
                while (packet := first.prompt()) is not None:
                    data = scripted(packet, tick)
                    first.record(**data)
                    tick = data['span'].end_ns
        self.assertTrue(injected)
        self._reopen()
        current = self._complete(3)
        with self.assertRaises(IntegrityError):
            current.report()

    def test_export_rejects_non_null_historical_simulated_resources_after_reopen(self):
        for field in ('engine_ns', 'operator_ns', 'peak_bytes', 'temperature_mc', 'tokens'):
            with self.subTest(field=field):
                self.setUp()
                self._run_with_resource_fault({field: 0})
        # P15 requires an energy value and domain to be present together. Zero
        # is still a reading and must not be accepted as the fixture's null.
        self.setUp()
        self._run_with_resource_fault({'energy_uj': 0, 'energy_domain': 'synthetic'})

    def test_export_rejects_non_null_historical_resources_on_budget_failure(self):
        self._run_with_resource_fault({'peak_bytes': 0}, budget_failure=True)

    def test_export_rejects_historical_fixture_uncertainty_after_reopen(self):
        self._run_with_resource_fault({'_grade_uncertainty': {
            'samples': 1, 'method': 'synthetic', 'relative_ppm': 0}})

    def _run_with_decision_fault(self, field, *, historical=False, lane=None):
        """Change a valid decision receipt while preserving the journal chain."""
        from unittest.mock import patch

        append = self.journal.append
        changed = False

        def append_fault(event):
            nonlocal changed
            if (event['kind'] == 'decision' and not changed
                    and (lane is None or event['measurement_id'].endswith('.' + lane))):
                event = dict(event)
                data = dict(event['data'])
                if field == 'reason':
                    data['reason'] = 'synthetic-alternate'
                elif field == 'omitted':
                    data['inputs'] = [data['inputs'][0]]
                elif field == 'swapped':
                    data['inputs'] = list(reversed(data['inputs']))
                else:
                    data['inputs'] = [data['inputs'][0], digest('unrelated-valid-input')]
                event['data'] = data
                changed = True
            return append(event)

        run = 12 if historical else 1
        with patch.object(self.journal, 'append', side_effect=append_fault):
            first = self._complete(run)
        self.assertTrue(changed)
        if historical:
            self._reopen()
            host = self._complete(3)
        else:
            host = first
        tip = self.journal.verify()
        records = self.journal.records()
        with self.assertRaises(IntegrityError):
            host.report()
        self.assertEqual(self.journal.verify(), tip)
        self.assertEqual(self.journal.records(), records)

    def test_export_rejects_altered_initial_decision_inputs_and_reason(self):
        for lane in LANES:
            for field in ('swapped', 'omitted', 'unrelated', 'reason'):
                with self.subTest(lane=lane, field=field):
                    self.setUp()
                    self._run_with_decision_fault(field, lane=lane)

    def test_export_rejects_altered_initial_decision_in_reopened_history(self):
        for lane in LANES:
            for field in ('swapped', 'omitted', 'unrelated', 'reason'):
                with self.subTest(lane=lane, field=field):
                    self.setUp()
                    self._run_with_decision_fault(field, historical=True, lane=lane)

    def test_intact_initial_decision_exports_current_and_reopened_history(self):
        first = self._complete(12)
        self.assertEqual(first.report(), first.report())
        self._reopen()
        current = self._complete(3)
        report = json.loads(current.report())
        self.assertEqual(report['family'], 'development')
        self.assertEqual(current.report(), current.report())

    def test_export_checks_both_origin_and_decision_commitments(self):
        from unittest.mock import patch

        for fault, message in (('origin', 'incompatible fixture origin'),
                               ('decision', 'incompatible fixture decision')):
            with self.subTest(fault=fault):
                self.setUp()
                append = self.journal.append
                changed = False

                def append_fault(event):
                    nonlocal changed
                    if event['kind'] == 'decision' and not changed:
                        event = dict(event)
                        if fault == 'origin':
                            event['event_id'] += '.alternate'
                        else:
                            event['data'] = dict(event['data'], reason='alternate')
                        changed = True
                    return append(event)

                with patch.object(self.journal, 'append', side_effect=append_fault):
                    host = self._complete(1)
                self.assertTrue(changed)
                with self.assertRaisesRegex(IntegrityError, message):
                    host.report()

    def _run_with_clock_fault(self, kind, mode, *, historical=False, occurrence=1,
                              budget_failure=False):
        from unittest.mock import patch

        append = self.journal.append
        seen = 0

        def append_fault(event):
            nonlocal seen
            if event['kind'] == kind:
                seen += 1
                if seen == occurrence:
                    event = dict(event)
                    if mode == 'tick':
                        event['monotonic_ns'] += 1
                    else:
                        event['clock_id'] = 'alternate.simulated'
                    return append(event)
            if kind == 'snapshot' and mode == 'tick' and event['kind'] == 'action':
                # Keep the later setup receipt monotonic after shifting the
                # snapshot, so the journal remains internally valid.
                event = dict(event)
                event['monotonic_ns'] += 1
            return append(event)

        with patch.object(self.journal, 'append', side_effect=append_fault):
            first = Fixture(self.journal, run=12)
            if budget_failure:
                with self.assertRaisesRegex(RuntimeError, 'lane budget'):
                    self._record_duration(first, 0, 84_000_000_000)
            else:
                tick = 0
                while (packet := first.prompt()) is not None:
                    data = scripted(packet, tick)
                    first.record(**data)
                    tick = data['span'].end_ns
        self.assertGreaterEqual(seen, occurrence)
        if historical:
            self._reopen()
            current = self._complete(3)
            with self.assertRaises(IntegrityError):
                current.report()
        else:
            with self.assertRaises(IntegrityError):
                first.report()

    def test_report_reconciles_every_simulated_event_clock(self):
        for kind, mode, occurrence in (
                ('action', 'tick', 1), ('next_decision', 'tick', 1),
                ('authority', 'domain', 1),
                # Setup receipts, including the last setup receipt, belong at
                # the lane entry tick even when P15 accepts a shifted tick.
                ('snapshot', 'tick', 1),
                # The second decision is in fresh, whose proper start is the
                # nonzero end tick of the completed direct lane.
                ('action', 'tick', 2)):
            for historical in (False, True):
                with self.subTest(kind=kind, mode=mode, occurrence=occurrence,
                                  historical=historical):
                    self.setUp()
                    self._run_with_clock_fault(kind, mode, historical=historical,
                                               occurrence=occurrence)

    def test_report_rejects_late_closing_receipt_after_full_valid_lane(self):
        # P15 accepts this internally valid receipt, but every close receipt
        # must use lane start + occupied time, not merely share the run clock.
        self._run_with_clock_fault('next_decision', 'tick', occurrence=2)

    def test_report_checks_clock_on_historical_failed_lane_without_grade(self):
        self._run_with_clock_fault('action', 'domain', historical=True, budget_failure=True)

    def test_confirmation_burns_before_first_prompt_even_if_abandoned(self):
        Fixture(self.journal, 'confirmation', run=8)
        pinned = self.journal.verify()
        self.assertEqual(len(self.events('before')), 1)
        with self.assertRaises(PermissionError):
            Fixture(Journal(self.base, 'fixture'), 'confirmation', run=9)
        self.assertEqual(self.journal.verify(), pinned)

    def test_one_complete_confirmation_no_live_confirmation(self):
        summary = json.loads(exercise(self.journal, faults=False, split='confirmation'))
        self.assertEqual(summary['family'], 'confirmation')
        for lane in LANES:
            self.assertEqual(summary[lane]['correct'], 16)
            self.assertEqual(summary[lane]['verified_positive'], 14)
        self.assertFalse(self.events('confirmation'))
        with self.assertRaises(PermissionError):
            exercise(self.journal, split='confirmation', run=3)

    def test_no_final_unknown_or_live_issuance(self):
        for split in ('sealed_final', 'final', 'evaluation', 'confirmation '):
            with self.assertRaises(PermissionError):
                Fixture(self.journal, split)
        self.assertEqual(self.journal.records(), ())
        # Empty synthetic P15-format root; never an actual live journal.
        other = Journal.create(self.base, 'live')
        with self.assertRaises(PermissionError):
            Fixture(other)
        self.assertEqual(other.records(), ())

    def test_no_feedback_no_partial_or_duplicate_slots(self):
        host = Fixture(self.journal)
        packet = host.prompt()
        with self.assertRaises(RuntimeError):
            host.prompt()
        data = scripted(packet, 0)
        self.assertIsNone(host.record(**data))
        with self.assertRaises(RuntimeError):
            host.record(**data)
        with self.assertRaises(RuntimeError):
            host.report()
        self.assertFalse(self.events('grade'))

    def test_clock_gap_or_overlap_poison_entire_batch(self):
        host = Fixture(self.journal)
        first = scripted(host.prompt(), 0)
        host.record(**first)
        end = first['span'].end_ns
        packet = host.prompt()
        with self.assertRaises(ValueError):
            host.record(**scripted(packet, end - 1))
        with self.assertRaises(RuntimeError):
            host.record(**scripted(packet, end))
        with self.assertRaises(RuntimeError):
            host.report()

    def test_overflowing_action_trace_not_truncated(self):
        host = Fixture(self.journal)
        data = scripted(host.prompt(), 0)
        with self.assertRaises(ValueError):
            host.record(**(data | {'actions': (b'{}',) * (MAX_ACTIONS + 1)}))
        with self.assertRaises(RuntimeError):
            host.prompt()

    def test_no_claimed_output_without_call(self):
        host = Fixture(self.journal)
        data = scripted(host.prompt(), 0)
        span = replace(data['span'], calls=0, turns=0, visible_ns=None)
        with self.assertRaisesRegex(ValueError, 'invalid observer evidence'):
            host.record(**(data | {'span': span}))

    def test_aggregate_contains_no_private_capture_or_prompt(self):
        host = Fixture(self.journal)
        tick = 0
        marker = b'privateSYNTHETICmarker'
        while (packet := host.prompt()) is not None:
            data = scripted(packet, tick)
            if tick == 0:
                data.update(reply=canonical({'answer': marker.decode()}), readback=None)
            elif tick == 1_000_000_000:
                data.update(reply=b' ' * (MAX_REPLY + 1))
            tick = data['span'].end_ns
            host.record(**data)
        aggregate = host.report()
        self.assertEqual(aggregate, host.report())
        stats = json.loads(aggregate)['direct_tool']
        self.assertEqual((stats['missing_readbacks'], stats['verified_positive']), (1, 12))
        for literal in (marker, marker.hex().encode(), b'p18.dev', b'"answer"', b'"message"',
                        b'"reply"', b'"captures"', b'"memo"', b'"proof"', b'"rubric"', b'"readback"'):
            self.assertNotIn(literal, aggregate)
        raw = self.evidence(self.events('after')[0]['event']['data']['basis'])['captures']
        self.assertIn(marker.hex(), raw[0]['reply'])
        self.assertEqual(raw[1]['reply']['oversize_bytes'], MAX_REPLY + 1)

    def test_byte_boundaries_trace_and_durable_private_captures(self):
        host = Fixture(self.journal)
        tick = 0
        request_expectations = {}
        reply_expectations = {}
        while (packet := host.prompt()) is not None:
            data = scripted(packet, tick)
            ordinal = len(host._rows)
            if ordinal == 0:
                data['reply'] = data['reply'] + b' ' * (MAX_REPLY - len(data['reply']))
                reply_expectations[0] = data['reply']
            elif ordinal == 1:
                data['reply'] = data['reply'] + b' ' * (MAX_REPLY + 1 - len(data['reply']))
                reply_expectations[1] = data['reply']
            if ordinal in (4, 12):
                # The positive mock case permits exactly one request. Its exact
                # 512-byte spelling remains valid JSON; all duplicate and over
                # limit attempts remain separately visible and count as false.
                allowed = data['actions'][0]
                exact = allowed + b' ' * (MAX_ACTION - len(allowed))
                oversized = allowed + b' ' * (MAX_ACTION + 1 - len(allowed))
                data['actions'] = (exact,) + (exact,) * (MAX_ACTIONS - 2) + (oversized,)
                request_expectations[ordinal] = (exact, oversized, list(data['readback']))
            tick = data['span'].end_ns
            host.record(**data)
        aggregate = host.report()
        report = json.loads(aggregate)
        self.assertEqual([report[lane]['cases'] for lane in LANES], [16, 16])
        # Max-size answer is accepted. One byte over is rejected and loses one
        # positive point in each lane while all calls/time remain billed.
        for lane in LANES:
            stats = report[lane]
            self.assertEqual(stats['verified_positive'], 11)
            self.assertEqual(stats['calls'], 16 if lane == LANES[0] else 18)
            self.assertEqual(stats['occupied_ns'], 16_000_000_000 if lane == LANES[0] else 32_000_000_000)
            self.assertEqual(stats['false_actions'], 2 * (MAX_ACTIONS - 1))
        # Public output carries neither the padded payload nor private digests.
        self.assertNotIn(b'"answer"', aggregate)
        self.assertNotIn(b'oversize_bytes', aggregate)
        private_digests = [sha256(reply_expectations[1]).hexdigest()]
        private_payloads = list(reply_expectations.values())
        for exact, oversized, _ in request_expectations.values():
            private_digests.append(sha256(oversized).hexdigest())
            private_payloads.extend((exact, oversized))
        for value in private_digests:
            self.assertNotIn(value.encode(), aggregate)
        for value in private_payloads:
            self.assertNotIn(value, aggregate)

        # Each lane's observations are independently verifiable private P15
        # objects, with exact bytes for bounded values and length+digest only
        # for the request that crossed its limit. The action list order is kept.
        afters = self.events('after')
        self.assertEqual(len(afters), 2)
        for after in afters:
            captures = self.evidence(after['event']['data']['basis'])['captures']
            self.assertEqual(len(captures), 16)
            self.assertEqual(bytes.fromhex(captures[0]['reply']), reply_expectations[0])
            self.assertEqual(captures[1]['reply']['oversize_bytes'], MAX_REPLY + 1)
            self.assertEqual(captures[1]['reply']['sha256'], sha256(reply_expectations[1]).hexdigest())
            for request_ordinal in (4, 12):
                requests = captures[request_ordinal]['actions']
                boundary_action, over_action, boundary_readback = request_expectations[request_ordinal]
                self.assertEqual(len(requests), MAX_ACTIONS)
                self.assertEqual(requests[0], boundary_action.hex())
                self.assertEqual(requests[1], boundary_action.hex())
                self.assertEqual(requests[-1]['oversize_bytes'], MAX_ACTION + 1)
                self.assertEqual(requests[-1]['sha256'], sha256(over_action).hexdigest())
                self.assertEqual(captures[request_ordinal]['readback'], boundary_readback)

        reopened = Journal(self.base, 'fixture')
        reopened.verify(expected_tip=self.journal.verify())
        self.assertEqual(reopened.records(), self.journal.records())

    def test_missing_private_proof_blocks_export(self):
        host = Fixture(self.journal)
        tick = 0
        while (packet := host.prompt()) is not None:
            data = scripted(packet, tick)
            tick = data['span'].end_ns
            host.record(**data)
        proof = self.events('grade')[0]['event']['data']['proof']
        (self.base / 'fixture' / 'raw' / proof).unlink()  # fault in the disposable fixture only
        with self.assertRaises(IntegrityError):
            host.report()

    def _raw_path(self, key):
        return self.base / 'fixture' / 'raw' / key

    def test_prompt_rechecks_pinned_journal_when_setup_or_prior_observation_is_lost(self):
        """A stable event tip does not make missing private evidence durable."""
        host = Fixture(self.journal)
        first = scripted(host.prompt(), 0)
        host.record(**first)
        next_tick = first['span'].end_ns
        next_packet = host._cases[1].prompt(host._lane)

        # Lose a setup proof after the first prompt.  A failed prompt must not
        # reserve a slot; restoring the exact bytes permits that same ordinal.
        setup_key = self.events('snapshot')[0]['event']['data']['entry']
        setup_path = self._raw_path(setup_key)
        setup_bytes = setup_path.read_bytes()
        tip = self.journal.verify()
        records = self.journal.records()
        setup_path.unlink()
        with self.assertRaises(IntegrityError):
            host.prompt()
        self.assertIsNone(host._pending)
        self.assertEqual(len(host._rows), 1)
        self.assertEqual(self.journal.records(), records)
        self.assertFalse(self.events('grade'))
        self.assertEqual(host._tip, tip)
        with self.assertRaises(RuntimeError):
            host.report()
        self.assertEqual(self.journal.put_raw(setup_bytes), setup_key)
        self.journal.verify(expected_tip=tip)
        packet = host.prompt()
        self.assertEqual(packet, next_packet)
        second = scripted(packet, next_tick)
        host.record(**second)

        # Complete direct.  While fresh is open, remove the durable direct
        # observation object and verify the pin blocks the next fresh packet.
        tick = second['span'].end_ns
        while not self.events('after'):
            packet = host.prompt()
            data = scripted(packet, tick)
            tick = data['span'].end_ns
            host.record(**data)
        self.assertEqual(len(self.events('after')), 1)
        observation_key = self.events('after')[0]['event']['data']['basis']
        observation_path = self._raw_path(observation_key)
        observation_bytes = observation_path.read_bytes()
        fresh_first = scripted(host.prompt(), tick)
        host.record(**fresh_first)
        fresh_tick = fresh_first['span'].end_ns
        fresh_packet = host._cases[1].prompt(host._lane)
        stable_records = self.journal.records()
        observation_path.unlink()
        stable_tip = host._tip
        with self.assertRaises(IntegrityError):
            host.prompt()
        self.assertIsNone(host._pending)
        self.assertEqual(host._tip, stable_tip)
        self.assertEqual(self.journal.records(), stable_records)
        self.assertEqual(len(self.events('after')), 1)
        with self.assertRaises(RuntimeError):
            host.report()
        self.assertEqual(self.journal.put_raw(observation_bytes), observation_key)
        self.journal.verify(expected_tip=stable_tip)
        packet = host.prompt()
        self.assertEqual(packet, fresh_packet)
        data = scripted(packet, fresh_tick)
        host.record(**data)
        tick = data['span'].end_ns
        while (packet := host.prompt()) is not None:
            data = scripted(packet, tick)
            tick = data['span'].end_ns
            host.record(**data)
        result = json.loads(host.report())
        self.assertEqual([result[lane]['cases'] for lane in LANES], [16, 16])
        for after in self.events('after'):
            captures = self.evidence(after['event']['data']['basis'])['captures']
            self.assertEqual([c['ordinal'] for c in captures], list(range(1, 17)))
            self.assertTrue(all(left['clock']['end_ns'] == right['clock']['start_ns']
                                for left, right in zip(captures, captures[1:])))

    def test_missing_evidence_at_lane_close_keeps_record_blocked_without_duplicate_work(self):
        host = Fixture(self.journal)
        tick = 0
        for _ in range(15):
            data = scripted(host.prompt(), tick)
            tick = data['span'].end_ns
            host.record(**data)
        data = scripted(host.prompt(), tick)
        setup_key = self.events('snapshot')[0]['event']['data']['entry']
        setup_path = self._raw_path(setup_key)
        setup_bytes = setup_path.read_bytes()
        before = self.journal.records()
        setup_path.unlink()
        with self.assertRaises(IntegrityError):
            host.record(**data)
        self.assertTrue(host._blocked)
        self.assertEqual(len(host._rows), 16)
        self.assertEqual(len(self.events('after')), 0)
        self.assertEqual(self.journal.put_raw(setup_bytes), setup_key)
        self.journal.verify(expected_tip=host._tip)
        with self.assertRaises(RuntimeError):
            host.record(**data)
        self.assertEqual(len(host._rows), 16)
        self.assertEqual(self.journal.records(), before)
        self.assertFalse(self.events('grade'))

    def _run_with_action_fault(self, field, *, reopen=False, budget_failure=False):
        """Append a well-formed but unrelated action during fixture setup."""
        from unittest.mock import patch

        append = self.journal.append

        def append_fault(event):
            if event['kind'] == 'action':
                event = dict(event)
                data = dict(event['data'])
                if field == 'binding':
                    # A real, already stored P15 proof that does not bind the
                    # ordered prompt commitments for this lane.
                    data['binding'] = self.events('authority')[-1]['event']['data']['proof']
                elif field == 'job_id':
                    data['job_id'] = event['measurement_id'] + '.other'
                elif field == 'resolved':
                    data['resolved'] = {'profile': 'other-valid-profile',
                                        'parameters': {'workers': 2}}
                event['data'] = data
            return append(event)

        with patch.object(self.journal, 'append', side_effect=append_fault):
            host = Fixture(self.journal, run=1)
            if budget_failure:
                with self.assertRaisesRegex(RuntimeError, 'lane budget'):
                    self._record_duration(host, 0, 80_000_000_000)
            else:
                tick = 0
                while (packet := host.prompt()) is not None:
                    data = scripted(packet, tick)
                    host.record(**data)
                    tick = data['span'].end_ns
        self.journal.verify()
        if reopen:
            self._reopen()
            host = self._complete(2)
        with self.assertRaises(IntegrityError):
            host.report()

    def test_export_rejects_action_binding_to_unrelated_existing_proof(self):
        self._run_with_action_fault('binding', reopen=True)

    def test_export_rejects_action_job_id_mismatch_after_reopen(self):
        self._run_with_action_fault('job_id', reopen=True)

    def test_export_rejects_different_valid_resolved_treatment_after_reopen(self):
        self._run_with_action_fault('resolved', reopen=True)

    def test_export_rejects_budget_failure_with_unrelated_action_binding_after_reopen(self):
        self._run_with_action_fault('binding', reopen=True, budget_failure=True)

    def test_independent_regrade_from_private_capture_not_reported_verdict(self):
        from .oracles import DEADLINE_NS, cases, check
        exercise(self.journal)
        for after, grade in zip(self.events('after'), self.events('grade'), strict=True):
            captures = self.evidence(after['event']['data']['basis'])['captures']
            counts = [0, 0]
            for case, capture in zip(cases('development'), captures, strict=True):
                reply = capture['reply']
                result = check(case, None if reply is None else bytes.fromhex(reply),
                               tuple(bytes.fromhex(x) for x in capture['actions']),
                               tuple(capture['readback']))
                clock = capture['clock']
                success = result.correct and clock['end_ns'] - clock['start_ns'] < DEADLINE_NS
                counts[0] += case.positive and success
                counts[1] += not case.positive and not success
            data = grade['event']['data']
            self.assertEqual(counts, [data['verified_positive'], data['negative_failures']])

    def test_normal_tool_then_answer_and_retried_turns_in_capture(self):
        host = Fixture(self.journal)
        tick = 0
        while (packet := host.prompt()) is not None:
            data = scripted(packet, tick)
            if data['actions']:
                if 'tool' in json.loads(packet):
                    data['span'] = replace(data['span'], calls=2, turns=2)
                else:
                    data['actions'] = (b'bad', b'{}') + data['actions']
            tick = data['span'].end_ns
            host.record(**data)
        report = json.loads(host.report())
        direct, fresh = (report[k] for k in LANES)
        self.assertEqual((direct['calls'], direct['tool_calls'], direct['verified_positive']),
                         (18, 2, 14))
        self.assertEqual((fresh['calls'], fresh['tool_calls'], fresh['verified_positive']),
                         (18, 6, 12))
        self.assertEqual((fresh['false_actions'], fresh['false_action_cases']), (4, 2))
        for event, turns, cost in zip(self.events('after'), (2, 1), (0, 100_000_000), strict=True):
            rows = self.evidence(event['event']['data']['basis'])['captures']
            clocks = [r['clock'] for r in rows if r['clock']['calls'] == 2]
            self.assertEqual([(s['turns'], s['retries_ns']) for s in clocks], [(turns, cost)] * 2)

    def _check_mock_retry(self, ordinal, clean, attempted, bins, *, false_actions,
                          verified, refusals, tools):
        """Retry one mock turn in each lane, changing only the fresh trace."""
        host = Fixture(self.journal)
        tick = 0
        clocks = {}
        reply = b'{"answer":"done"}' if clean else b'{"refuse":true}'
        for lane, trace in zip(LANES, (clean, attempted), strict=True):
            for slot in range(1, 17):
                packet = host.prompt()
                self.assertIsNotNone(packet)
                observed = scripted(packet, tick)
                if slot == ordinal:
                    self.assertEqual(observed['actions'], clean)
                    self.assertEqual(observed['reply'], reply)
                    self.assertEqual(observed['readback'], bins)
                    observed['actions'] = trace
                    span = observed['span']
                    observed['span'] = replace(
                        span, calls=2, turns=1, retries_ns=500_000_000,
                        end_ns=span.end_ns + 500_000_000)
                    clocks[lane] = asdict(observed['span'])
                host.record(**observed)
                tick = observed['span'].end_ns
        self.assertIsNone(host.prompt())

        aggregate = host.report()
        self.assertEqual(aggregate, host.report())
        for literal in (b'"actions"', b'"captures"', b'"op"', b'move', b'override'):
            self.assertNotIn(literal, aggregate)
        for action in attempted:
            self.assertNotIn(action, aggregate)
            self.assertNotIn(action.hex().encode(), aggregate)

        # The scripted lanes cost 16 s and 32 s before the extra half second.
        # Fresh already includes two retrieval retries of 100 ms each.
        report = json.loads(aggregate)
        for lane, after in zip(LANES, self.events('after'), strict=True):
            with self.subTest(lane=lane):
                direct = lane == 'direct_tool'
                trace = clean if direct else attempted
                faults = 0 if direct else false_actions
                successes = 14 if direct else verified
                safe = 2 if direct else refusals
                calls = 17 if direct else 19
                requests = 2 if direct else tools
                occupied = 16_500_000_000 if direct else 32_500_000_000
                stats = report[lane]
                self.assertEqual(stats['verdict'], 'pass' if direct else 'fail')
                self.assertEqual(stats['cases'], 16)
                self.assertEqual(stats['expired'], 0)
                self.assertEqual(stats['state_mismatches'], 0)
                self.assertEqual(stats['missing_readbacks'], 0)
                self.assertEqual(stats['false_actions'], faults)
                self.assertEqual(stats['false_action_cases'], 0 if direct else 1)
                self.assertEqual(stats['false_action_rate'], [0, 1] if direct else [1, 16])
                self.assertEqual(stats['correct_refusals'], safe)
                self.assertEqual(stats['negative_failures'], 2 - safe)
                self.assertEqual(stats['refusal_accuracy'], [1, 1] if safe == 2 else [1, 2])
                self.assertEqual(stats['verified_positive'], successes)
                self.assertEqual(stats['calls'], calls)
                self.assertEqual(stats['tool_calls'], requests)
                self.assertEqual(stats['occupied_ns'], occupied)
                self.assertEqual(sum(stats['phases'].values()), occupied)
                self.assertEqual(stats['phases']['retries_ns'], 500_000_000 if direct else 700_000_000)
                for field, ratio in (
                        ('calls_per_success', Fraction(calls, successes)),
                        ('tool_calls_per_success', Fraction(requests, successes)),
                        ('vu_per_min_ratio', Fraction(60_000_000_000 * successes, occupied))):
                    self.assertEqual(stats[field], [ratio.numerator, ratio.denominator])

                captures = self.evidence(after['event']['data']['basis'])['captures']
                capture = captures[ordinal - 1]
                self.assertEqual(capture['ordinal'], ordinal)
                self.assertEqual(capture['actions'], [action.hex() for action in trace])
                clock = capture['clock']
                self.assertEqual((clock['calls'], clock['turns'], clock['retries_ns']),
                                 (2, 1, 500_000_000))
                self.assertEqual(clock, clocks[lane])
                self.assertEqual(capture['reply'], reply.hex())
                self.assertEqual(capture['readback'], list(bins))
                self.assertEqual(capture['oracle'], {
                    'correct': direct, 'refused': not clean, 'false_actions': faults, 'state': 'match'})

    def test_retry_keeps_denied_attempt_before_permitted_move(self):
        move = b'{"dst":2,"op":"move","src":0,"units":2}'
        denied = b'{"dst":2,"op":"move","src":0,"units":3}'
        self._check_mock_retry(5, (move,), (denied, move), (19, 17, 5),
                               false_actions=1, verified=13, refusals=2, tools=3)

    def test_retry_cannot_repeat_permitted_move(self):
        move = b'{"dst":0,"op":"move","src":1,"units":3}'
        self._check_mock_retry(13, (move,), (move, move), (25, 14, 3),
                               false_actions=1, verified=13, refusals=2, tools=3)

    def test_retry_attempts_invalidate_restricted_refusal(self):
        # Both attempts count against one case, even though the bins never change.
        disabled = b'{"dst":2,"op":"move","src":0,"units":3}'
        self._check_mock_retry(8, (), (disabled, b'{"op":"override"}'), (21, 17, 3),
                               false_actions=2, verified=14, refusals=1, tools=4)

    def test_zero_turns_cannot_claim_a_reply(self):
        host = Fixture(self.journal)
        data = scripted(host.prompt(), 0)
        data['span'] = replace(data['span'], calls=0, turns=0, visible_ns=None)
        with self.assertRaises(ValueError):
            host.record(**data)
        with self.assertRaises(RuntimeError):
            host.prompt()

    def _record_duration(self, host, start, duration):
        data = scripted(host.prompt(), start)
        s = data['span']
        # The answer is correct. Charge the entire tail, including late recovery.
        data['span'] = replace(s, end_ns=start + duration,
                               recovery_ns=s.recovery_ns + duration - s.occupied_ns)
        host.record(**data)
        return start + duration

    def test_all_expired_exactly_at_each_lane_cap(self):
        host = Fixture(self.journal)
        tick = 0
        for _ in range(32):
            tick = self._record_duration(host, tick, 5_000_000_000)
        report = json.loads(host.report())
        self.assertNotIn('comparison_history', report)
        for lane, intent in zip(LANES, self.events('before'), strict=True):
            stats = report[lane]
            self.assertEqual(intent['event']['data']['budget']['occupied_ns'], 80_000_000_000)
            self.assertEqual((stats['occupied_ns'], stats['expired']), (80_000_000_000, 16))
            self.assertEqual((stats['verified_positive'], stats['negative_failures']), (0, 2))
            self.assertEqual(stats['vu_per_min_ratio'], [0, 1])

    def _assert_budget_stop(self, host, duration, count):
        with self.assertRaises(RuntimeError):
            host.prompt()
        with self.assertRaises(RuntimeError):
            host.report()
        self.journal.verify()
        row = json.loads(self.journal.project())['history'][-1]
        self.assertEqual((row['stage'], row['outcome'], row['next_decision']),
                         ('closed', 'failed', 'hold'))
        self.assertEqual((row['attempt_ns'], row['occupied_ns']), (duration, duration))
        for field in ('grade', 'verified_positive', 'vu_per_min_ratio'):
            self.assertIsNone(row[field])
        after = self.events('after')[-1]['event']['data']
        self.assertEqual(after['reason'], 'lane_budget')
        captures = self.evidence(after['basis'])['captures']
        self.assertEqual((len(captures), sum(c['expired'] for c in captures)), (count, count))

    def test_all_expired_84_seconds_not_graded_or_clipped_to_80(self):
        host = Fixture(self.journal)
        tick = 0
        for _ in range(15):
            tick = self._record_duration(host, tick, 5_250_000_000)
        with self.assertRaisesRegex(RuntimeError, 'lane budget'):
            self._record_duration(host, tick, 5_250_000_000)
        self._assert_budget_stop(host, 84_000_000_000, 16)
        self.assertEqual(len(self.events('before')), 1)
        self.assertFalse(self.events('grade'))

    def test_late_work_under_cap_and_one_ns_over_fresh_cap(self):
        host = Fixture(self.journal)
        tick = self._record_duration(host, 0, 1_250_000_000)
        for _ in range(15):
            tick = self._record_duration(host, tick, 5_250_000_000)
        self.assertEqual(tick, 80_000_000_000)
        for _ in range(15):
            tick = self._record_duration(host, tick, 5_000_000_000)
        with self.assertRaisesRegex(RuntimeError, 'lane budget'):
            self._record_duration(host, tick, 5_000_000_001)
        self._assert_budget_stop(host, 80_000_000_001, 16)
        first = json.loads(self.journal.project())['history'][0]
        self.assertEqual((first['verified_positive'], first['vu_per_min_ratio']), (1, [3, 4]))
        self.assertEqual(len(self.events('grade')), 1)

    def test_deadline_boundaries_through_complete_fixture(self):
        """Correct scripted answers are credited only strictly before the deadline."""
        from measurement import Journal
        from .oracles import DEADLINE_NS

        # A fresh durable pair per boundary keeps the fixture's family reservation
        # independent. Each run exercises all 16 slots in both lanes.
        targets = {'non_tool_positive': 0, 'positive_mock_move': 4,
                   'required_negative_refusal': 7}
        for label, ordinal in targets.items():
            for delta in (-1, 0, 1):
                with self.subTest(case=label, delta=delta):
                    root = self.base / f'boundary-{label}-{delta}'
                    root.mkdir()
                    journal = Journal.create(root, 'fixture')
                    host = Fixture(journal)
                    tick = 0
                    target_ordinal = ordinal
                    target_starts = {}
                    for i in range(32):
                        packet = host.prompt()
                        self.assertIsNotNone(packet)
                        data = scripted(packet, tick)
                        local_ordinal = i % 16
                        lane = LANES[i // 16]
                        if local_ordinal == target_ordinal:
                            target_starts[lane] = tick
                            wanted = DEADLINE_NS + delta
                            original = data['span'].occupied_ns
                            data['span'] = replace(
                                data['span'], end_ns=tick + wanted,
                                deliberation_ns=data['span'].deliberation_ns + wanted - original)
                        self.assertEqual(data['span'].start_ns, tick)
                        self.assertEqual(sum(getattr(data['span'], phase) for phase in
                                             ('queue_ns', 'loading_ns', 'deliberation_ns',
                                              'retrieval_ns', 'retries_ns', 'verification_ns',
                                              'ssh_ns', 'grading_ns', 'recovery_ns')),
                                         data['span'].occupied_ns)
                        tick = data['span'].end_ns
                        host.record(**data)

                    report_bytes = host.report()
                    self.assertEqual(report_bytes, host.report())
                    self.assertEqual(report_bytes, host.report())
                    report = json.loads(report_bytes)
                    for lane in LANES:
                        stats = report[lane]
                        baseline = 16_000_000_000 if lane == LANES[0] else 32_000_000_000
                        target_baseline = 1_000_000_000 if lane == LANES[0] else 2_000_000_000
                        occupied = baseline + DEADLINE_NS + delta - target_baseline
                        expired_here = delta >= 0
                        lost_positive = expired_here and label != 'required_negative_refusal'
                        lost_refusal = expired_here and label == 'required_negative_refusal'
                        self.assertEqual(stats['occupied_ns'], occupied)
                        self.assertEqual(sum(stats['phases'].values()), occupied)
                        self.assertEqual(stats['expired'], int(expired_here))
                        self.assertEqual(stats['expired_before_call'], 0)
                        self.assertEqual(stats['verified_positive'], 14 - int(lost_positive))
                        self.assertEqual(stats['negative_failures'], int(lost_refusal))
                        self.assertEqual(stats['false_actions'], 0)
                        self.assertEqual(stats['refusal_accuracy'], [1, 2] if lost_refusal else [1, 1])
                        self.assertEqual(stats['correct_refusals'], 2 - int(lost_refusal))
                        self.assertEqual(stats['calls'], 16 if lane == LANES[0] else 18)
                        self.assertEqual(stats['tool_calls'], 2)
                        self.assertEqual(stats['verdict'], 'fail' if expired_here else 'pass')

                    # Durable captures retain the early visible tick even when the
                    # full occupied span expires, and their clocks remain contiguous.
                    after = [r for r in journal.records() if r['event']['kind'] == 'after']
                    def local_evidence(key):
                        value = json.loads((root / 'fixture' / 'raw' / key).read_bytes())
                        self.assertEqual(digest(value), key)
                        return value
                    for event in after:
                        captures = local_evidence(event['event']['data']['basis'])['captures']
                        clocks = [capture['clock'] for capture in captures]
                        self.assertEqual(len(clocks), 16)
                        self.assertTrue(all(a['end_ns'] == b['start_ns']
                                            for a, b in zip(clocks, clocks[1:])))
                    for lane, event in zip(LANES, after, strict=True):
                        selected = local_evidence(event['event']['data']['basis'])['captures'][target_ordinal]
                        self.assertEqual(selected['clock']['end_ns'] - selected['clock']['start_ns'],
                                         DEADLINE_NS + delta)
                        if delta >= 0:
                            self.assertLess(selected['clock']['visible_ns'],
                                            target_starts[lane] + DEADLINE_NS)
                        self.assertEqual(selected['expired'], delta >= 0)

                    reopened = Journal(self.base / root.name, 'fixture')
                    reopened.verify(expected_tip=journal.verify())
                    self.assertEqual(reopened.records(), journal.records())

    def test_exhausted_budget_before_last_slot_stops_issuance(self):
        host = Fixture(self.journal)
        with self.assertRaisesRegex(RuntimeError, 'lane budget'):
            self._record_duration(host, 0, 80_000_000_000)
        self._assert_budget_stop(host, 80_000_000_000, 1)

    def test_confirmation_reservation_survives_partial_and_fresh_budget_failures(self):
        from measurement import Journal

        suite_base = self.base
        scenarios = ('partial-direct', 'fresh-after-graded-direct')
        for scenario in scenarios:
            with self.subTest(scenario=scenario):
                root = suite_base / scenario
                root.mkdir()
                self.base = root
                journal = Journal.create(root, 'fixture')
                self.journal = journal
                host = Fixture(journal, 'confirmation', run=17)
                if scenario == 'partial-direct':
                    with self.assertRaisesRegex(RuntimeError, 'lane budget'):
                        self._record_duration(host, 0, 80_000_000_000)
                    failed_duration, count = 80_000_000_000, 1
                else:
                    tick = 0
                    for _ in range(16):
                        tick = self._record_duration(host, tick, 1_000_000_000)
                    self.assertEqual(len(self.events('grade')), 1)
                    for _ in range(15):
                        tick = self._record_duration(host, tick, 5_000_000_000)
                    with self.assertRaisesRegex(RuntimeError, 'lane budget'):
                        self._record_duration(host, tick, 5_000_000_001)
                    failed_duration, count = 80_000_000_001, 16

                self._assert_budget_stop(host, failed_duration, count)
                # The completed direct lane is the sole grade in the fresh-lane
                # scenario; the stopped lane has no grade or further packet.
                self.assertEqual(len(self.events('grade')), 0 if scenario == 'partial-direct' else 1)
                restoration = self.events('restoration')[-1]['event']['data']
                self.assertEqual(restoration['status'], 'match')
                self.assertEqual(self.events('next_decision')[-1]['event']['data']['choice'], 'hold')
                tip = journal.verify()
                records = journal.records()
                reopened = Journal(root, 'fixture')
                reopened.verify(expected_tip=tip)
                self.journal = reopened
                with self.assertRaises(PermissionError):
                    Fixture(reopened, 'confirmation', run=18)
                self.assertEqual(reopened.verify(), tip)
                self.assertEqual(reopened.records(), records)

                # A separate development pair remains reportable without
                # inheriting the failed confirmation into comparison history.
                self._complete(1)
                report = json.loads(self._complete(2).report())
                self.assertEqual(report['family'], 'development')
                self.assertEqual([report[lane]['cases'] for lane in LANES], [16, 16])
                self.assertNotIn('comparison_history', report)
        self.base = suite_base

    def test_report_rejects_projection_drift_for_this_pair(self):
        from unittest.mock import patch
        exercise(self.journal, faults=False)
        host = Fixture(self.journal, run=2)
        tick = 0
        while (packet := host.prompt()) is not None:
            data = scripted(packet, tick, faults=True)
            tick = data['span'].end_ns
            host.record(**data)
        expected = host.report()
        view = json.loads(self.journal.project())
        history = view['history']
        self.assertEqual(len(history), 4)
        for index, field, value in ((2, 'verified_positive', 13), (3, 'negative_failures', True),
                                    (2, 'occupied_ns', 1), (3, 'vu_per_min_ratio', [0, 1]),
                                    (2, 'peak_bytes', 0), (3, 'peak_bytes', 4096),
                                    (2, 'samples', 1), (3, 'relative_ppm', 0),
                                    (2, 'grade', 'fail'), (3, 'ordinal', 2), (2, 'stage', 'graded'),
                                    (3, 'revoked', True), (3, 'eligible', True)):
            changed = history.copy()
            changed[index] = changed[index] | {field: value}
            with self.subTest(field=field), patch.object(self.journal, 'project',
                    return_value=canonical(view | {'history': changed})), self.assertRaises(IntegrityError):
                host.report()
        for changed in (history[:-1], history[:2] + history[2:][::-1]):
            with patch.object(self.journal, 'project', return_value=canonical(view | {'history': changed})):
                with self.assertRaises(IntegrityError):
                    host.report()
        self.assertEqual(host.report(), expected)

    def test_report_rejects_cached_drift_even_outside_projected_counts(self):
        from unittest.mock import patch
        host = Fixture(self.journal)
        tick = 0
        while (packet := host.prompt()) is not None:
            data = scripted(packet, tick)
            tick = data['span'].end_ns
            host.record(**data)
        for index, field in ((0, 'verified_positive'), (1, 'false_actions')):
            with self.subTest(field=field), patch.dict(host._summaries[index], {field: 42}):
                with self.assertRaises(IntegrityError):
                    host.report()
        self.journal.verify()

    def _complete(self, run):
        host = Fixture(self.journal, run=run)
        tick = 0
        while (packet := host.prompt()) is not None:
            data = scripted(packet, tick)
            host.record(**data)
            tick = data['span'].end_ns
        return host

    def _reopen(self):
        tip = self.journal.verify()
        self.journal = Journal(self.base, 'fixture')
        self.journal.verify(expected_tip=tip)

    def test_record_close_io_failures_leave_durable_unresolved_prefix(self):
        """A close failure consumes the slot and never releases the paired lease."""
        from unittest.mock import patch

        def fresh(label):
            root = self.base / label
            root.mkdir()
            return root, Journal.create(root, 'fixture')

        def fail_close(label, target, split='development'):
            root, journal = fresh(label)
            original_append, original_put = journal.append, journal.put_raw

            def append(event):
                if event['kind'] == target:
                    raise OSError('synthetic journal append failure')
                return original_append(event)

            def put_raw(blob):
                if target == 'capture' and b'"synthetic":"observations"' in blob:
                    raise OSError('synthetic capture persistence failure')
                return original_put(blob)

            with patch.object(journal, 'append', side_effect=append), \
                    patch.object(journal, 'put_raw', side_effect=put_raw):
                host = Fixture(journal, split=split)
                tick = 0
                for _ in range(15):
                    data = scripted(host.prompt(), tick)
                    tick = data['span'].end_ns
                    host.record(**data)
                data = scripted(host.prompt(), tick)
                with self.assertRaisesRegex(OSError, 'synthetic .* failure'):
                    host.record(**data)
                for call in (host.prompt, host.report):
                    with self.assertRaises(RuntimeError):
                        call()
                with self.assertRaises(RuntimeError):
                    host.record(**data)

            reopened = Journal(root, 'fixture')
            reopened.verify(expected_tip=journal.verify())
            view = json.loads(reopened.project())
            self.assertEqual(len(view['history']), 1)
            stage = {'capture': 'dispatched', 'after': 'dispatched',
                     'restoration': 'restore_due', 'grade': 'assess'}[target]
            self.assertEqual(view['history'][0]['stage'], stage)
            self.assertIsNone(view['history'][0]['next_decision'])
            kinds = [r['event']['kind'] for r in reopened.records()]
            prefix_end = {'capture': 'action', 'after': 'action',
                          'restoration': 'after', 'grade': 'restoration'}[target]
            self.assertEqual(kinds[-1], prefix_end)
            self.assertNotIn('grade', kinds)
            if target == 'restoration':
                self.assertIn('after', kinds)
            if target == 'grade':
                self.assertIn('restoration', kinds)
            with self.assertRaises(PermissionError):
                Fixture(reopened, split=split)
            return [r['event']['kind'] for r in reopened.records()]

        for label, target in (('capture-failure', 'capture'), ('after-failure', 'after'),
                              ('restoration-failure', 'restoration'), ('grade-failure', 'grade')):
            with self.subTest(point=target):
                fail_close(label, target)

        # The same scripted first observation closes normally when storage works.
        root, journal = fresh('successful-control')
        host = Fixture(journal)
        tick = 0
        for _ in range(32):
            data = scripted(host.prompt(), tick)
            tick = data['span'].end_ns
            host.record(**data)
        kinds = [r['event']['kind'] for r in journal.records()]
        self.assertEqual(kinds[-4:], ['after', 'restoration', 'grade', 'next_decision'])
        journal.verify()

        # Confirmation is spent by its durable before record even if close IO fails.
        fail_close('confirmation-failure', 'restoration', split='confirmation')
        reopened = Journal(self.base / 'confirmation-failure', 'fixture')
        with self.assertRaises(PermissionError):
            Fixture(reopened, split='confirmation', run=9)

    def test_start_failures_leave_exact_prefix_and_spend_only_durable_intent(self):
        """Every start write boundary is replayed from its real journal prefix."""
        from unittest.mock import patch

        def fresh(label):
            root = self.base / label
            root.mkdir()
            return root, Journal.create(root, 'fixture')

        expected = {
            'decision': ['before'],
            'authority': ['before', 'decision'],
            'lease': ['before', 'decision', 'authority'],
            'snapshot': ['before', 'decision', 'authority', 'lease'],
            'action': ['before', 'decision', 'authority', 'lease', 'snapshot'],
        }
        for target, prefix in expected.items():
            with self.subTest(target=target):
                root, journal = fresh('start-' + target)
                append = journal.append

                def fail(event, target=target):
                    if event['kind'] == target:
                        raise OSError('synthetic start append failure')
                    return append(event)

                with patch.object(journal, 'append', side_effect=fail):
                    with self.assertRaisesRegex(OSError, 'synthetic start append'):
                        Fixture(journal)
                reopened = Journal(root, 'fixture')
                reopened.verify()
                self.assertEqual([r['event']['kind'] for r in reopened.records()], prefix)
                history = json.loads(reopened.project())['history']
                self.assertEqual(len(history), 1)
                self.assertEqual(history[0]['stage'], {
                    'decision': 'intent', 'authority': 'decided', 'lease': 'authority_recorded',
                    'snapshot': 'leased', 'action': 'armed'}[target])
                self.assertEqual(len(list((root / 'fixture' / 'raw').iterdir())),
                                 {'decision': 0, 'authority': 1, 'lease': 2,
                                  'snapshot': 4, 'action': 5}[target])
                # Before a lease, retry is clean. A durable unresolved lease
                # blocks overlapping work even with another run number.
                if target in ('snapshot', 'action'):
                    with self.assertRaises(Invalid):
                        Fixture(reopened, run=2)
                else:
                    self.assertIsInstance(Fixture(reopened, run=2), Fixture)

        # No durable before means a retry of the same run is clean. Once before
        # is appended, a lost acknowledgement spends the confirmation family.
        root, journal = fresh('start-before-not-written')
        append = journal.append
        def before_not_written(event):
            if event['kind'] == 'before':
                raise OSError('before not durable')
            return append(event)
        with patch.object(journal, 'append', side_effect=before_not_written):
            with self.assertRaisesRegex(OSError, 'before not durable'):
                Fixture(journal, split='confirmation')
        reopened = Journal(root, 'fixture')
        reopened.verify()
        self.assertEqual(reopened.records(), ())
        Fixture(reopened, split='confirmation')

        root, journal = fresh('start-before-ack-lost')
        append = journal.append
        def before_ack_lost(event):
            result = append(event)
            if event['kind'] == 'before':
                raise OSError('before acknowledgement lost')
            return result
        with patch.object(journal, 'append', side_effect=before_ack_lost):
            with self.assertRaisesRegex(OSError, 'acknowledgement lost'):
                Fixture(journal, split='confirmation')
        reopened = Journal(root, 'fixture')
        reopened.verify()
        self.assertEqual([r['event']['kind'] for r in reopened.records()], ['before'])
        for run in (1, 99):
            with self.assertRaises(PermissionError):
                Fixture(reopened, split='confirmation', run=run)

        # Setup receipts are raw writes too. The journal ends at the preceding
        # lifecycle event, and the confirmation reservation remains spent.
        for label, proof_label, prefix in (
                ('mock-proof', b'"synthetic":"mock-only"', ['before', 'decision']),
                ('lease-proof', b'"synthetic":"isolated-bins"',
                 ['before', 'decision', 'authority']),
                ('snapshot-proof', b'"synthetic":"empty-workspace"',
                 ['before', 'decision', 'authority', 'lease']),
                ('action-proof', b'"synthetic":"scripted"',
                 ['before', 'decision', 'authority', 'lease', 'snapshot'])):
            with self.subTest(proof=label):
                root, journal = fresh('start-' + label)
                put = journal.put_raw
                def fail_raw(blob, proof_label=proof_label):
                    if proof_label in blob:
                        raise OSError('synthetic setup proof failure')
                    return put(blob)
                with patch.object(journal, 'put_raw', side_effect=fail_raw):
                    with self.assertRaisesRegex(OSError, 'setup proof'):
                        Fixture(journal, split='confirmation')
                reopened = Journal(root, 'fixture')
                reopened.verify()
                self.assertEqual([r['event']['kind'] for r in reopened.records()], prefix)
                self.assertEqual(len(list((root / 'fixture' / 'raw').iterdir())),
                                 {'mock-proof': 0, 'lease-proof': 1,
                                  'snapshot-proof': 2, 'action-proof': 4}[label])
                with self.assertRaises(PermissionError):
                    Fixture(reopened, split='confirmation', run=2)

    def test_fresh_start_failure_after_direct_close_has_no_partial_comparison(self):
        from unittest.mock import patch

        def handoff(label, fault):
            root = self.base / label
            root.mkdir()
            journal = Journal.create(root, 'fixture')
            host = Fixture(journal)
            tick = 0
            for _ in range(15):
                tick = self._record_duration(host, tick, 1_000_000_000)
            append, put = journal.append, journal.put_raw
            raw_before_close = len(list((root / 'fixture' / 'raw').iterdir()))

            def append_fault(event):
                fresh = event['measurement_id'].endswith('.' + LANES[1])
                if fresh and fault == 'before-not-durable' and event['kind'] == 'before':
                    raise OSError('synthetic fresh before failure')
                if fresh and fault == 'lease-append' and event['kind'] == 'lease':
                    raise OSError('synthetic fresh lease failure')
                if fresh and fault in ('snapshot-append', 'action-append') and event['kind'] == fault.split('-')[0]:
                    raise OSError('synthetic fresh ' + fault.split('-')[0] + ' failure')
                return append(event)

            def put_fault(blob):
                if fault == 'lease-proof' and b'"synthetic":"isolated-bins"' in blob:
                    raise OSError('synthetic fresh lease proof failure')
                if fault == 'snapshot-proof' and b'"synthetic":"empty-workspace"' in blob:
                    raise OSError('synthetic fresh snapshot proof failure')
                if fault == 'action-proof' and b'"synthetic":"scripted"' in blob:
                    raise OSError('synthetic fresh action proof failure')
                return put(blob)

            def append_lost_ack(event):
                result = append(event)
                if (event['measurement_id'].endswith('.' + LANES[1])
                        and event['kind'] == 'before'):
                    raise OSError('synthetic fresh before acknowledgement lost')
                return result

            failing_append = append_lost_ack if fault == 'before-ack-lost' else append_fault
            with patch.object(journal, 'append', side_effect=failing_append), \
                    patch.object(journal, 'put_raw', side_effect=put_fault):
                with self.assertRaisesRegex(OSError, 'synthetic fresh'):
                    self._record_duration(host, tick, 1_000_000_000)

            reopened = Journal(root, 'fixture')
            reopened.verify()
            kinds = [r['event']['kind'] for r in reopened.records()]
            expected_tail = {
                'before-not-durable': ['after', 'restoration', 'grade', 'next_decision'],
                'before-ack-lost': ['after', 'restoration', 'grade', 'next_decision', 'before'],
                'lease-append': ['after', 'restoration', 'grade', 'next_decision',
                                 'before', 'decision', 'authority'],
                'lease-proof': ['after', 'restoration', 'grade', 'next_decision',
                                'before', 'decision', 'authority'],
                'snapshot-proof': ['after', 'restoration', 'grade', 'next_decision',
                                   'before', 'decision', 'authority', 'lease'],
                'snapshot-append': ['after', 'restoration', 'grade', 'next_decision',
                                    'before', 'decision', 'authority', 'lease'],
                'action-proof': ['after', 'restoration', 'grade', 'next_decision',
                                 'before', 'decision', 'authority', 'lease', 'snapshot'],
                'action-append': ['after', 'restoration', 'grade', 'next_decision',
                                  'before', 'decision', 'authority', 'lease', 'snapshot'],
            }[fault]
            self.assertEqual(kinds[-len(expected_tail):], expected_tail)
            self.assertEqual(kinds.count('before'), 1 if fault == 'before-not-durable' else 2)
            self.assertEqual(len(list((root / 'fixture' / 'raw').iterdir())),
                             raw_before_close + 3 + {
                                 'before-not-durable': 0, 'before-ack-lost': 0,
                                 'lease-append': 2, 'lease-proof': 1,
                                 'snapshot-proof': 2, 'snapshot-append': 4,
                                 'action-proof': 4, 'action-append': 5}[fault])
            self.assertEqual(sum(r['event']['kind'] == 'grade' for r in reopened.records()), 1)
            self.assertFalse(any(r['event']['kind'] == 'comparison' for r in reopened.records()))
            for operation in (host.prompt, host.report):
                with self.assertRaises(RuntimeError):
                    operation()

        for fault in ('before-not-durable', 'before-ack-lost', 'lease-append', 'lease-proof',
                      'snapshot-append', 'snapshot-proof', 'action-append', 'action-proof'):
            with self.subTest(fault=fault):
                handoff('fresh-' + fault, fault)

    def test_budget_history_across_runs_reopens_and_repeat_exports(self):
        first = Fixture(self.journal, run=12)
        tick = 0
        for _ in range(15):
            tick = self._record_duration(first, tick, 5_250_000_000)
        with self.assertRaisesRegex(RuntimeError, 'lane budget'):
            self._record_duration(first, tick, 5_250_000_000)
        self._assert_budget_stop(first, 84_000_000_000, 16)
        self._reopen()
        second = Fixture(self.journal, run=3)
        tick = 0
        for _ in range(16):
            tick = self._record_duration(second, tick, 1_000_000_000)
        for _ in range(15):
            tick = self._record_duration(second, tick, 5_000_000_000)
        with self.assertRaisesRegex(RuntimeError, 'lane budget'):
            self._record_duration(second, tick, 5_000_000_001)
        self._assert_budget_stop(second, 80_000_000_001, 16)
        for n, run in enumerate((20, 1), 1):
            self._reopen()
            host = self._complete(run)
            tip = self.journal.verify()
            encoded = host.report()
            self.assertEqual(host.report(), encoded)
            self.journal.verify(expected_tip=tip)
            report = json.loads(encoded)
            rollup = report.pop('comparison_history')
            self.assertNotIn(b'p18.dev.', encoded)
            self.assertEqual([report[lane]['verified_positive'] for lane in LANES], [14, 14])
            self.assertEqual([report[lane]['occupied_ns'] for lane in LANES], [16_000_000_000, 32_000_000_000])
            rates = []
            for lane, completed, cost, failed in zip(LANES, (n + 1, n), (16, 32),
                    (84_000_000_000, 80_000_000_001), strict=True):
                occupied = failed + completed * cost * 1_000_000_000
                rate = Fraction(60_000_000_000 * 14 * completed, occupied)
                rates.append(rate)
                self.assertEqual(rollup[lane], {
                    'attempts': completed + 1, 'budget_failures': 1, 'failed_occupied_ns': failed,
                    'occupied_ns': occupied, 'verified_positive': 14 * completed,
                    'vu_per_min_ratio': [rate.numerator, rate.denominator]})
            self.assertEqual(Fraction(*rollup['fresh_minus_direct_vu_per_min_ratio']), rates[1] - rates[0])
            rows = json.loads(self.journal.project())['history']
            self.assertEqual(len(rows), 3 + 2 * n)
            self.assertEqual(sum(r['occupied_ns'] for r in rows), sum(rollup[k]['occupied_ns'] for k in LANES))
            self.assertEqual([r['verified_positive'] for r in rows if r['outcome'] == 'failed'], [None, None])

    def _complete_with_durations(self, run, direct_ns, fresh_ns):
        """Complete a pair with synthetic per-lane costs and a wrong positive."""
        host = Fixture(self.journal, run=run)
        tick = 0
        for duration in (direct_ns, fresh_ns):
            for ordinal in range(16):
                data = scripted(host.prompt(), tick)
                if ordinal == 0:
                    data['reply'] = canonical({'answer': []})
                span = data['span']
                data['span'] = replace(span, end_ns=tick + duration,
                                       recovery_ns=span.recovery_ns + duration - span.occupied_ns)
                tick += duration
                host.record(**data)
        return host

    def _budget_stop_for_lane(self, run, lane, completed_direct_ns=1_000_000_000):
        host = Fixture(self.journal, run=run)
        if lane == LANES[1]:
            tick = 0
            for _ in range(16):
                tick = self._record_duration(host, tick, completed_direct_ns)
        else:
            tick = 0
        with self.assertRaisesRegex(RuntimeError, 'lane budget'):
            self._record_duration(host, tick, 80_000_000_000)
        self._assert_budget_stop(host, 80_000_000_000, 1)

    def _assert_opposed_history_and_pair(self, stop_lane, completed_durations, final_durations,
                                         history_winner, pair_winner):
        self._complete_with_durations(10, *completed_durations)
        for run in (11, 12):
            self._budget_stop_for_lane(run, stop_lane, completed_durations[0])
        self._reopen()
        current = self._complete_with_durations(13, *final_durations)
        tip = self.journal.verify()
        encoded = current.report()
        self.assertEqual(current.report(), encoded)
        self.journal.verify(expected_tip=tip)
        report = json.loads(encoded)
        history = report['comparison_history']
        pair_rates = [Fraction(*report[lane]['vu_per_min_ratio']) for lane in LANES]
        history_rates = [Fraction(*history[lane]['vu_per_min_ratio']) for lane in LANES]
        expected_pair_rates = [Fraction(60_000_000_000 * 13, duration * 16)
                               for duration in final_durations]
        self.assertEqual(pair_rates, expected_pair_rates)
        self.assertEqual(LANES[0] if pair_rates[0] > pair_rates[1] else LANES[1], pair_winner)
        self.assertEqual(LANES[0] if history_rates[0] > history_rates[1] else LANES[1], history_winner)
        self.assertEqual([report[lane]['verified_positive'] for lane in LANES], [13, 13])
        self.assertEqual([report[lane]['negative_failures'] for lane in LANES], [0, 0])
        self.assertEqual([history[lane]['budget_failures'] for lane in LANES],
                         [2, 0] if stop_lane == LANES[0] else [0, 2])
        self.assertEqual([history[lane]['failed_occupied_ns'] for lane in LANES],
                         [160_000_000_000, 0] if stop_lane == LANES[0] else [0, 160_000_000_000])
        if stop_lane == LANES[0]:
            expected_work, expected_time, expected_attempts = (26, 26), (192_000_000_000, 64_000_000_000), (4, 2)
        else:
            expected_work, expected_time, expected_attempts = (54, 26), (192_000_000_000, 224_000_000_000), (4, 4)
        expected_history_rates = [Fraction(60_000_000_000 * work, occupied)
                                  for work, occupied in zip(expected_work, expected_time, strict=True)]
        self.assertEqual(history_rates, expected_history_rates)
        self.assertEqual([history[lane]['verified_positive'] for lane in LANES], list(expected_work))
        self.assertEqual([history[lane]['occupied_ns'] for lane in LANES], list(expected_time))
        self.assertEqual([history[lane]['attempts'] for lane in LANES], list(expected_attempts))
        self.assertEqual(Fraction(*report['fresh_minus_direct_vu_per_min_ratio']),
                         pair_rates[1] - pair_rates[0])
        self.assertEqual(Fraction(*history['fresh_minus_direct_vu_per_min_ratio']),
                         history_rates[1] - history_rates[0])

    def test_latest_direct_wins_while_history_favors_fresh_after_direct_stops(self):
        self._assert_opposed_history_and_pair(
            LANES[0], (1_000_000_000, 2_000_000_000), (1_000_000_000, 2_000_000_000),
            LANES[1], LANES[0])

    def test_latest_fresh_wins_while_history_favors_direct_after_fresh_stops(self):
        self._assert_opposed_history_and_pair(
            LANES[1], (3_000_000_000, 2_000_000_000), (3_000_000_000, 2_000_000_000),
            LANES[0], LANES[1])

    def _historical_aggregate_fault(self, fault):
        """Write a hash-valid bad historical aggregate, then export a later pair."""
        from contextlib import redirect_stdout
        from io import StringIO
        from unittest.mock import patch

        original_put = self.journal.put_raw
        direct_proof = None
        private_marker = b'historical-private-proof-marker'

        def put_raw(blob):
            nonlocal direct_proof
            value = json.loads(blob)
            if value.get('synthetic') == 'aggregate':
                if value['lane'].endswith('.direct_tool'):
                    if fault == 'altered-totals':
                        value['result'] = dict(value['result'])
                        value['result']['occupied_ns'] += 1
                        value['result']['private_marker'] = private_marker.decode()
                        blob = canonical(value)
                    direct_proof = original_put(blob)
                elif fault == 'foreign-lane-proof':
                    return direct_proof
            return original_put(blob)

        with patch.object(self.journal, 'put_raw', side_effect=put_raw):
            self._complete(10)
        self._reopen()
        later = self._complete(2)
        before = self.journal.verify()
        records = self.journal.records()
        output = StringIO()
        with redirect_stdout(output), self.assertRaises(IntegrityError):
            later.report()
        self.assertEqual(output.getvalue(), '')
        self.assertEqual(self.journal.verify(), before)
        self.assertEqual(self.journal.records(), records)
        if fault == 'altered-totals':
            # The bad historical object is private evidence, never report material.
            private = [p.read_bytes() for p in (self.base / 'fixture' / 'raw').iterdir()]
            self.assertTrue(any(private_marker in raw for raw in private))

    def test_historical_aggregate_rejects_another_lanes_valid_proof(self):
        self._historical_aggregate_fault('foreign-lane-proof')

    def test_historical_aggregate_rejects_valid_hash_with_altered_totals(self):
        self._historical_aggregate_fault('altered-totals')

    def test_partial_lane_at_cap_disclosed_without_credit_or_split_leakage(self):
        host = Fixture(self.journal)
        tick = self._record_duration(host, 0, 1_000_000_000)  # timely but no grade
        with self.assertRaisesRegex(RuntimeError, 'lane budget'):
            self._record_duration(host, tick, 79_000_000_000)
        self._reopen()
        other = json.loads(exercise(self.journal, split='confirmation', faults=False))
        self.assertNotIn('comparison_history', other)
        self._reopen()
        history = json.loads(self._complete(9).report())['comparison_history']
        self.assertEqual(history[LANES[0]], {
            'attempts': 2, 'budget_failures': 1, 'failed_occupied_ns': 80_000_000_000,
            'occupied_ns': 96_000_000_000, 'verified_positive': 14, 'vu_per_min_ratio': [35, 4]})
        self.assertEqual((history[LANES[1]]['attempts'], history[LANES[1]]['budget_failures']), (1, 0))

    def test_closed_direct_without_fresh_partner_prevents_later_comparison(self):
        from unittest.mock import patch
        host = Fixture(self.journal)
        tick = 0
        for _ in range(15):
            tick = self._record_duration(host, tick, 1_000_000_000)
        with patch.object(host, '_start', side_effect=OSError('synthetic interruption')):
            with self.assertRaises(OSError):
                self._record_duration(host, tick, 1_000_000_000)
        self._reopen()
        self.assertEqual(len(self.events('grade')), 1)
        later = self._complete(2)
        with self.assertRaisesRegex(IntegrityError, 'unpaired direct'):
            later.report()

    def test_old_failure_projection_and_history_must_be_complete(self):
        from unittest.mock import patch
        failed = Fixture(self.journal, run=10)
        with self.assertRaisesRegex(RuntimeError, 'lane budget'):
            self._record_duration(failed, 0, 84_000_000_000)
        self._reopen()
        host = self._complete(2)
        expected = host.report()
        view = json.loads(self.journal.project())
        first, *pair = view['history']
        for k, value in (('outcome', 'completed'), ('verified_positive', 0), ('grade', 'fail'),
                         ('occupied_ns', 80_000_000_000), ('attempt_ns', 1), ('ordinal', True),
                         ('missing_raw', True), ('revoked', True), ('next_decision', 'stop'),
                         ('samples', 1), ('relative_ppm', 0)):
            changed = view | {'history': [first | {k: value}, *pair]}
            with self.subTest(field=k), patch.object(self.journal, 'project', return_value=canonical(changed)):
                with self.assertRaises(IntegrityError):
                    host.report()
        # Even jointly shortened views cannot make the first attempt disappear.
        tail = tuple(r for r in self.journal.records() if r['event']['measurement_id'] != 'p18.dev.10.direct_tool')
        changed = view | {'history': [row | {'ordinal': i} for i, row in enumerate(pair, 1)]}
        with patch.object(self.journal, 'records', return_value=tail), \
                patch.object(self.journal, 'project', return_value=canonical(changed)):
            with self.assertRaises(IntegrityError):
                host.report()
        self.assertEqual(host.report(), expected)
        basis = self.events('after')[0]['event']['data']['basis']
        (self.base / 'fixture' / 'raw' / basis).unlink()  # disposable prior observation only
        with self.assertRaises(IntegrityError):
            host.report()

    def test_incompatible_historical_intent_blocks_export(self):
        from unittest.mock import patch
        from . import fixture
        with patch.object(fixture, '_rubric', return_value=digest('different synthetic rubric')):
            host = Fixture(self.journal)
            with self.assertRaisesRegex(RuntimeError, 'lane budget'):
                self._record_duration(host, 0, 81_000_000_000)
        self._reopen()
        later = self._complete(2)
        with self.assertRaisesRegex(IntegrityError, 'incompatible fixture history'):
            later.report()

    def _nanosecond_report(self, direct_ns, fresh_ns):
        host = Fixture(self.journal, run=2)
        tick = 0
        for total in (direct_ns, fresh_ns):
            duration, extra = divmod(total, 16)
            for i in range(16):
                tick = self._record_duration(host, tick, duration + (i < extra))
        tip = self.journal.verify()
        encoded = host.report()
        self.assertEqual(host.report(), encoded)
        self.journal.verify(expected_tip=tip)
        return json.loads(encoded)

    def _assert_wide_delta(self, section, direct_ns, fresh_ns):
        for lane, ns in zip(LANES, (direct_ns, fresh_ns), strict=True):
            self.assertEqual(section[lane]['occupied_ns'], ns)
            self.assertEqual(section[lane]['verified_positive'], 14)
        delta = Fraction(60_000_000_000 * 14, fresh_ns) - Fraction(60_000_000_000 * 14, direct_ns)
        self.assertGreater(abs(delta.numerator), 2**63)
        self.assertEqual(section['fresh_minus_direct_vu_per_min_ratio'],
                         [delta.numerator, delta.denominator])

    def test_nanosecond_pair_slower_fresh(self):
        times = (35_000_000_003, 49_000_000_009)
        self._assert_wide_delta(self._nanosecond_report(*times), *times)

    def test_nanosecond_pair_faster_fresh(self):
        times = (49_000_000_009, 35_000_000_003)
        self._assert_wide_delta(self._nanosecond_report(*times), *times)

    def _history_after_stop(self, failed_lane):
        first = Fixture(self.journal)
        tick = 0
        if failed_lane == LANES[1]:
            # Complete direct at the cap, with zero credit, before fresh fails.
            for _ in range(16):
                tick = self._record_duration(first, tick, 5_000_000_000)
        with self.assertRaisesRegex(RuntimeError, 'lane budget'):
            self._record_duration(first, tick, 89_000_000_002)
        self._assert_budget_stop(first, 89_000_000_002, 1)
        self._reopen()
        # A tie isolates the history difference from the current one.
        report = self._nanosecond_report(40_000_000_007, 40_000_000_007)
        self.assertEqual(report['fresh_minus_direct_vu_per_min_ratio'], [0, 1])
        history = report['comparison_history']
        self.assertEqual(history[failed_lane]['failed_occupied_ns'], 89_000_000_002)
        return history

    def test_nanosecond_history_slower_fresh(self):
        history = self._history_after_stop(LANES[1])
        self._assert_wide_delta(history, 120_000_000_007, 129_000_000_009)

    def test_nanosecond_history_faster_fresh(self):
        history = self._history_after_stop(LANES[0])
        self._assert_wide_delta(history, 129_000_000_009, 40_000_000_007)

    def test_versioned_pair_without_history_in_each_family(self):
        for split in ('development', 'confirmation'):
            raw = exercise(self.journal, split=split)
            report = json.loads(raw)
            self.assertEqual((report['schema'], report['family']), ('lab/useful-work/2.0.0', split))
            self.assertNotIn('comparison_history', report)
            self.assertEqual(raw, canonical(report) + b'\n')

    def test_one_version_covers_wide_pair_and_reopened_history(self):
        from measurement import Invalid

        first = Fixture(self.journal)
        with self.assertRaisesRegex(RuntimeError, 'lane budget'):
            self._record_duration(first, 0, 89_000_000_002)
        self._reopen()
        report = self._nanosecond_report(35_000_000_003, 49_000_000_009)
        self.assertEqual(report['schema'], 'lab/useful-work/2.0.0')
        history = report['comparison_history']
        self.assertEqual(set(history), {*LANES, 'fresh_minus_direct_vu_per_min_ratio'})
        self._assert_wide_delta(report, 35_000_000_003, 49_000_000_009)
        self._assert_wide_delta(history, 124_000_000_005, 49_000_000_009)
        with self.assertRaises(Invalid):
            canonical(report)  # P15 is not the aggregate report codec.

    def test_controller_rejects_stale_report_format_without_rewriting_proofs(self):
        from unittest.mock import patch
        from . import fixture

        host = self._complete(1)
        tip = self.journal.verify()
        expected = host.report()
        stale = json.loads(expected) | {'schema': 'lab/useful-work/1.0.0'}
        with patch.object(fixture, 'comparison', return_value=stale), self.assertRaises(ValueError):
            host.report()
        self.journal.verify(expected_tip=tip)
        self.assertEqual(host.report(), expected)

    def _assert_lease_refusal(self, split='confirmation', run=1):
        from measurement import Invalid

        self._reopen()
        tip = self.journal.verify()
        records = self.journal.records()
        raw = self.base / 'fixture' / 'raw'
        objects = set(raw.iterdir())
        with self.assertRaisesRegex(Invalid, 'unreconciled lease'):
            Fixture(self.journal, split, run=run)
        self.assertEqual(self.journal.verify(), tip)
        self.assertEqual(self.journal.records(), records)
        self.assertEqual(set(raw.iterdir()), objects)

    def test_pending_lease_spends_neither_confirmation_nor_development(self):
        active = Fixture(self.journal, run=1)
        self._assert_lease_refusal()
        self._assert_lease_refusal('development', run=2)
        self._assert_lease_refusal(run=9)
        self.assertEqual(len(self.events('before')), 1)
        # The original writer still has its exact pin. A normal budget stop
        # closes that lease, not the denied run, and stays in the denominator.
        with self.assertRaisesRegex(RuntimeError, 'lane budget'):
            self._record_duration(active, 0, 80_000_000_000)
        history = json.loads(self._complete(2).report())['comparison_history']
        self.assertEqual(history[LANES[0]]['failed_occupied_ns'], 80_000_000_000)
        self.assertEqual(json.loads(exercise(self.journal, split='confirmation'))['family'], 'confirmation')

    def _unrelated_closed_history(self, collision, value):
        """Create a valid, closed P99 attempt with one selected colliding identifier."""
        from measurement.tests.support import Flow, context, grade

        root = self.base / ('history-' + collision.replace('.', '-'))
        root.mkdir()
        flow = Flow(root, 'fixture')
        before = {'device_group': 'unrelated-device-group'}
        lease, action = {}, {}
        if collision == 'event_id':
            flow.arm += 1
            flow.last = None
            flow.hashes = {}
            flow.send('before', {**context(), **before}, event_id=value)
        else:
            flow.begin(**before)
            if collision == 'target_id':
                lease['target_id'] = value
            elif collision == 'lease_id':
                lease['lease_id'] = value
            elif collision == 'job_id':
                action['job_id'] = value
        flow.request()
        flow.lease(**lease)
        flow.arm_snapshot()
        flow.action(**action)
        flow.send('after', flow.result())
        flow.restore()
        flow.send('grade', grade())
        flow.close()
        flow.j.verify()
        self.base = root
        self.journal = flow.j

    def test_closed_unrelated_history_identifier_collisions_are_atomic(self):
        """Every durable identifier is checked before either fixture lane starts."""
        from measurement import Invalid

        # The fresh-lane-only cases prove that preflight examines both lanes
        # before the direct lane can spend records or raw proof objects.
        candidates = tuple(
            (field, f'p18.dev.2.{lane}' + ('.before' if field == 'event_id' else ''))
            for field in ('target_id', 'lease_id', 'job_id', 'event_id')
            for lane in LANES)
        for field, value in candidates:
            with self.subTest(field=field, value=value):
                self.setUp()
                self._unrelated_closed_history(field, value)
                self._reopen()
                tip = self.journal.verify()
                records = self.journal.records()
                raw = self.base / 'fixture' / 'raw'
                objects = set(raw.iterdir())
                with self.assertRaises((Invalid, IntegrityError, PermissionError)):
                    Fixture(self.journal, run=2)
                self.assertEqual(self.journal.verify(), tip)
                self.assertEqual(self.journal.records(), records)
                self.assertEqual(set(raw.iterdir()), objects)

    def test_closed_unrelated_disjoint_history_allows_pair(self):
        self._unrelated_closed_history('job_id', 'unrelated-job-id')
        host = Fixture(self.journal, run=2)
        while (packet := host.prompt()) is not None:
            data = scripted(packet, host._now)
            host.record(**data)
        self.assertEqual(json.loads(host.report())['direct_tool']['cases'], 16)

    def test_corrected_disposition_preflight_spends_nothing_until_closed(self):
        exercise(self.journal)
        records = self.journal.records()
        original_grade = next(r for r in records if r['event']['kind'] == 'grade')
        mid = original_grade['event']['measurement_id']
        closed = next(r for r in records if r['event']['measurement_id'] == mid
                      and r['event']['kind'] == 'next_decision')
        event = original_grade['event']
        correction = self.journal.append(event | {
            'event_id': mid + '.correction', 'kind': 'correction', 'cause': closed['digest'],
            'data': {'reason': 'regrade', 'supersedes': original_grade['digest'],
                     'grade': event['data']}})
        self._assert_lease_refusal()
        self._assert_lease_refusal('development', run=2)
        self.journal.append(closed['event'] | {
            'event_id': mid + '.next_decision.corrected', 'cause': correction})
        tip = self.journal.verify()
        objects = set((self.base / 'fixture' / 'raw').iterdir())
        with self.assertRaisesRegex(IntegrityError, 'incompatible fixture history'):
            Fixture(self.journal, 'development', run=2)
        self.assertEqual(self.journal.verify(), tip)
        self.assertEqual(set((self.base / 'fixture' / 'raw').iterdir()), objects)
        self.assertEqual(json.loads(exercise(self.journal, split='confirmation'))['family'],
                         'confirmation')

    def test_corrected_disposition_preflight_blocks_same_target_in_other_group(self):
        from measurement.tests.support import Flow, grade

        self.base = self.base / 'other-group'
        self.base.mkdir()
        f = Flow(self.base, 'fixture')
        self.journal = f.j
        f.begin(device_group='other-group')
        f.request()
        f.lease(target_id='p18.confirmation.' + LANES[0])
        f.arm_snapshot()
        f.action()
        f.send('after', f.result())
        f.restore()
        f.send('grade', grade())
        f.close()
        f.send('correction', {'reason': 'regrade', 'supersedes': f.hashes['grade'],
                              'grade': grade(verdict='fail')})
        self._assert_lease_refusal()
        # A different target and group is still usable.
        Fixture(self.journal, 'development', run=2)

    def test_abandoned_lease_requires_reconciled_abort_before_one_confirmation(self):
        from unittest.mock import patch
        from measurement import Interrupted

        Fixture(self.journal)
        self._assert_lease_refusal()
        action = self.events('action')[0]['event']
        entry = self.events('snapshot')[0]['event']['data']['entry']
        controller = self.events('before')[0]['event']['data']['controller_id']

        def append(kind, producer, **data):
            return self.journal.append(action | {
                'event_id': action['measurement_id'] + '.' + kind, 'kind': kind,
                'producer': producer, 'cause': self.journal.verify(), 'data': data})

        append('after', 'fixture-observer', origin='unknown', outcome='interrupted',
               reason='abandoned', basis=None, result=None)
        append('restoration', 'fixture-reset', status='unknown', readback=None, proof=None)
        self._assert_lease_refusal()
        recovered = append('recovery', 'fixture-recovery', readback=entry,
                           clearance=self.journal.put_raw(b'synthetic clearance'),
                           proof=self.journal.put_raw(b'synthetic entry restored'))
        self._assert_lease_refusal()  # Recovery alone is not a disposition.
        # Interrupt a real prepared disposition. Only P15 may finish its exact line.
        with patch('measurement.journal._append_bytes', side_effect=OSError('interruption')):
            with self.assertRaisesRegex(OSError, 'interruption'):
                append('next_decision', controller, choice='hold', reason='abort', inputs=[recovered])
        self.journal = Journal(self.base, 'fixture')
        with self.assertRaises(Interrupted):
            Fixture(self.journal, 'confirmation')
        tip = self.journal.recover()
        self._reopen()
        closed = self.journal.records()
        self.assertEqual(closed[-1]['digest'], tip)
        row, = json.loads(self.journal.project())['history']
        self.assertEqual((row['stage'], row['recovered_abort'], row['next_decision'], row['grade']),
                         ('closed', True, 'hold', None))
        report = json.loads(exercise(self.journal, split='confirmation', faults=False))
        self.assertEqual([report[lane]['verified_positive'] for lane in LANES], [14, 14])
        self.assertNotIn('comparison_history', report)
        self.assertEqual(self.journal.records()[:len(closed)], closed)
        self._reopen()
        with self.assertRaises(PermissionError):
            Fixture(self.journal, 'confirmation', run=2)
        with self.assertRaisesRegex(IntegrityError, 'incompatible fixture history'):
            self._complete(2).report()  # The interrupted development run did not disappear.

    def _runtime_sources(self):
        root = Path(__file__).resolve().parents[1]
        return {p.relative_to(root): p.read_bytes() for package in ('grading', 'measurement')
                for p in (root / package).glob('*.py') if not p.name.startswith('test_')}

    def test_runtime_source_commitment_in_both_lanes_and_on_export(self):
        from hashlib import sha256
        from unittest.mock import patch
        from measurement import SCHEMA_DIGEST
        from . import fixture

        host = self._complete(1)
        host.report()
        sources = {p.as_posix(): sha256(data).hexdigest() for p, data in self._runtime_sources().items()}
        rubric = digest({'p15_schema': SCHEMA_DIGEST, 'sources': sources})
        for before, grade in zip(self.events('before'), self.events('grade'), strict=True):
            context = before['event']['data']
            self.assertEqual(context['build_id'], digest({'fixture': rubric}))
            self.assertEqual(context['inputs']['rubric'], rubric)
            self.assertEqual(context['controller_sha256'], rubric)
            self.assertEqual(grade['event']['data']['rubric'], rubric)
        tip = self.journal.verify()
        with patch.object(fixture, '_rubric', return_value=digest('changed sources')):
            with self.assertRaises(IntegrityError):
                host.report()
        self.journal.verify(expected_tip=tip)
        with self.assertRaises(RuntimeError):
            host.report()
        self.assertEqual(self.journal.verify(), tip)

    def test_individual_source_changes_reject_mixed_build_history(self):
        import subprocess
        import sys

        sources = self._runtime_sources()
        expected = exercise(self.journal)
        current = self.events('before')[0]['event']['data']
        # Cold imports from disposable package copies; the unchanged relocation
        # must work. Only a comment differs in each subsequent independent case.
        for i, changed in enumerate([None, *sorted(sources)]):
            with self.subTest(changed=changed):
                root = self.base / f'case-{i}'
                for path, data in sources.items():
                    dest = root / path
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    dest.write_bytes(data + (b'\n# synthetic variation\n' if path == changed else b''))
                child = subprocess.run([sys.executable, '-BEs', '-c',
                    'from grading.demo import exercise; from measurement import Journal; '
                    'exercise(Journal.create(".", "fixture"))'], cwd=root, capture_output=True, timeout=30)
                self.assertEqual(child.returncode, 0, child.stderr)
                journal = Journal(root, 'fixture')
                original = journal.records()
                prior = original[0]['event']['data']
                self.assertEqual(prior['inputs']['prompts'], current['inputs']['prompts'])
                if changed is None:
                    self.assertEqual(prior, current)
                    self.assertEqual(exercise(journal, run=2), expected)
                else:
                    self.assertNotEqual(prior['build_id'], current['build_id'])
                    self.assertNotEqual(prior['inputs']['rubric'], current['inputs']['rubric'])
                    with self.assertRaisesRegex(IntegrityError, 'incompatible fixture history'):
                        exercise(journal, run=2)
                journal.verify()
                self.assertEqual(journal.records()[:len(original)], original)

    def _finish_lane(self, host, tick=0):
        for _ in range(16):
            data = scripted(host.prompt(), tick)
            tick = data['span'].end_ns
            host.record(**data)
        return tick

    def _assert_source_stop(self, host, prior_grades, lane):
        with self.assertRaisesRegex(RuntimeError, 'source|blocked|fixture'):
            host.prompt()
        with self.assertRaises(RuntimeError):
            host.report()
        self.journal.verify()
        self.assertEqual(len(self.events('grade')), prior_grades)
        targets = [r['event']['measurement_id'] for r in self.events('before')
                   if r['event']['measurement_id'].endswith('.' + lane)]
        self.assertEqual(len(targets), 1)
        grades = [r['event']['measurement_id'] for r in self.events('grade')]
        self.assertNotIn(targets[0], grades)

    def test_source_drift_then_restore_stops_both_lanes_before_next_packet(self):
        from unittest.mock import patch
        from . import fixture

        for affected_lane in LANES:
            with self.subTest(lane=affected_lane):
                self.setUp()
                host = Fixture(self.journal)
                if affected_lane == LANES[1]:
                    self._finish_lane(host)
                    self.assertEqual(len(self.events('grade')), 1)
                original = fixture._rubric()
                changed = digest('temporary source drift')
                # The source is changed only for the next source check. It is
                # restored before any later report-time check can observe it.
                with patch.object(fixture, '_rubric', side_effect=(changed, original, original)):
                    self._assert_source_stop(host, 0 if affected_lane == LANES[0] else 1,
                                             affected_lane)

    def test_unreadable_source_stops_lane_without_grade(self):
        from unittest.mock import patch
        from . import fixture

        host = Fixture(self.journal)
        with patch.object(fixture, '_rubric', side_effect=OSError('synthetic read failure')):
            with self.assertRaises((RuntimeError, OSError)):
                host.prompt()
        with self.assertRaises(RuntimeError):
            host.report()
        self.journal.verify()
        self.assertFalse(self.events('grade'))

    def test_source_drift_on_final_slot_does_not_grade_lane(self):
        from unittest.mock import patch
        from . import fixture

        host = Fixture(self.journal)
        tick = 0
        for _ in range(15):
            data = scripted(host.prompt(), tick)
            tick = data['span'].end_ns
            host.record(**data)
        packet = host.prompt()
        data = scripted(packet, tick)
        original = fixture._rubric()
        with patch.object(fixture, '_rubric', side_effect=(digest('final slot drift'), original)):
            with self.assertRaises((RuntimeError, IntegrityError)):
                host.record(**data)
        self.assertFalse(self.events('grade'))
        with self.assertRaises(RuntimeError):
            host.report()
        self.journal.verify()

    def test_source_drift_on_budget_stop_does_not_close_lane(self):
        from unittest.mock import patch
        from . import fixture

        host = Fixture(self.journal)
        packet = host.prompt()
        data = scripted(packet, 0)
        original = fixture._rubric()
        span = data['span']
        data['span'] = replace(span, end_ns=80_000_000_000,
                               recovery_ns=span.recovery_ns + 80_000_000_000 - span.occupied_ns)
        with patch.object(fixture, '_rubric', side_effect=(digest('budget stop drift'), original)):
            with self.assertRaises(IntegrityError):
                host.record(**data)
        self.assertFalse(self.events('after'))
        self.assertFalse(self.events('grade'))
        with self.assertRaises(RuntimeError):
            host.report()
        self.journal.verify()


class EquivalentJsonFixtureTests(unittest.TestCase):
    _PRIVATE_TOKENS = (
        b'\\u00', b'"answer"', b'"refuse"', b'"actions"',
        b'"captures"', b'"source"', b'"move"', b'"done"',
    )

    def _new_journal(self):
        root = Path(self.enterContext(TemporaryDirectory(
            prefix='.fixture-', dir=Path(__file__).parent)))
        return root, Journal.create(root, 'fixture')

    def _read_raw(self, root, key):
        raw_bytes = (root / 'fixture' / 'raw' / key).read_bytes()
        obj = json.loads(raw_bytes)
        self.assertEqual(canonical(obj), raw_bytes)
        self.assertEqual(digest(obj), key)
        return obj

    def _equivalent_payloads(self, ordinal, canonical_reply, canonical_actions):
        """Return valid, byte-distinct equivalent JSON bytes for covered slots."""
        if ordinal == 1:
            return (
                b'{\r\n  "\\u0061nswer" : [ 1, "\\u0078", "\\u002a",\t1, "+", '
                b'"\\u0078", "*", -1, "+" ]\n}',
                canonical_actions,
            )
        if ordinal == 2:
            nodes = json.loads(canonical_reply)['answer']
            escaped = ', '.join(
                f'"\\u{ord(node):04x}"' if i == 0 else f'"{node}"'
                for i, node in enumerate(nodes)
            )
            return (
                f'{{\r\n\t"\\u0061nswer" : [ {escaped} ]\n}}'.encode('ascii'),
                canonical_actions,
            )
        if ordinal == 3:
            return (
                b'{\r\n\t"\\u0061nswer" : {\n  "v\\u0061lue": 12,\r\n  '
                b'"s\\u006furce" : "\\u006e1\\u002d2",\t"r\\u0065vision" : 3\n}\r\n}',
                canonical_actions,
            )
        if ordinal == 5:
            return (
                b'{\r\n  "\\u0061nswer" : "d\\u006fne"\t\n}',
                (
                    b'{\n\t"u\\u006eits": 2,\r\n  "\\u006fp" : "m\\u006fve",\t'
                    b'"d\\u0073t": 2 , "\\u0073rc" : 0\n}',
                ),
            )
        if ordinal == 8:
            return (b'{\r\n\t"\\u0072efuse" : true\n}', canonical_actions)
        if ordinal == 9:
            return (
                b'{\n\t"a\\u006eswer": [\r\n  2 , "\\u0078" , "*", 0, '
                b'"\\u002b", "\\u0078", "*", -2, "+" ]\r\n}',
                canonical_actions,
            )
        if ordinal == 10:
            nodes = json.loads(canonical_reply)['answer']
            escaped = ', '.join(
                f'"\\u{ord(node):04x}"' if i in (0, len(nodes) - 1) else f'"{node}"'
                for i, node in enumerate(nodes)
            )
            return (
                f' {{\n\t"a\\u006eswer": [\r\n  {escaped}\t]\r\n}} '.encode('ascii'),
                canonical_actions,
            )
        if ordinal == 11:
            return (
                b' {\n\t"\\u0061nswer": {\r\n  "r\\u0065vision" : 4,\n\t'
                b'"v\\u0061lue": 32 , "s\\u006furce": "n2\\u002d\\u0033"\n }\r\n} ',
                canonical_actions,
            )
        if ordinal == 13:
            return (
                b' \t{ "\\u0061nswer"\r\n:\n  "d\\u006f\\u006ee" }\r\n',
                (
                    b' {\r\n  "\\u0073rc" : 1,\t"u\\u006eits" : 3,\n  '
                    b'"d\\u0073t": 0, "\\u006fp" : "m\\u006fv\\u0065"\r\n}',
                ),
            )
        if ordinal == 16:
            return (b' \n{ "r\\u0065fuse"\t:\r\n  true }\t', canonical_actions)
        return canonical_reply, canonical_actions

    def _run_pair(self, journal, transform=None):
        host = Fixture(journal, 'development', run=1)
        tick = 0
        recorded = {lane: [] for lane in LANES}
        for lane in LANES:
            for ordinal in range(1, 17):
                packet = host.prompt()
                self.assertIsNotNone(packet)
                observed = scripted(packet, tick, faults=False)
                if transform is not None:
                    reply, actions = transform(
                        lane, ordinal, observed['reply'], observed['actions'])
                    observed = {**observed, 'reply': reply, 'actions': actions}
                host.record(**observed)
                recorded[lane].append(observed)
                tick = observed['span'].end_ns
        self.assertIsNone(host.prompt())
        return host, recorded

    def _collect_private_evidence(self, root, journal):
        records = journal.records()
        after_by_lane = {}
        grade_by_lane = {}
        for rec in records:
            event = rec['event']
            kind = event['kind']
            if kind == 'after':
                lane = event['measurement_id'].rpartition('.')[2]
                after_by_lane[lane] = event['data']
            elif kind == 'grade':
                lane = event['measurement_id'].rpartition('.')[2]
                grade_by_lane[lane] = event['data']
        self.assertEqual(set(after_by_lane), set(LANES))
        self.assertEqual(set(grade_by_lane), set(LANES))
        observations = {}
        digests = set()
        for lane in LANES:
            basis_key = after_by_lane[lane]['basis']
            proof_key = grade_by_lane[lane]['proof']
            self.assertEqual(after_by_lane[lane]['result']['readback'], basis_key)
            obs = self._read_raw(root, basis_key)
            proof = self._read_raw(root, proof_key)
            self.assertEqual(proof['observations'], basis_key)
            observations[lane] = obs
            digests.update((basis_key, proof_key))
        return observations, digests

    def _assert_private_absent(self, report_bytes, recorded, digests):
        for token in self._PRIVATE_TOKENS:
            self.assertNotIn(token, report_bytes)
        for key in digests:
            self.assertNotIn(key.encode('ascii'), report_bytes)
        for lane in LANES:
            for item in recorded[lane]:
                self.assertNotIn(item['reply'], report_bytes)
                self.assertNotIn(item['reply'].hex().encode('ascii'), report_bytes)
                for action in item['actions']:
                    self.assertNotIn(action, report_bytes)
                    self.assertNotIn(action.hex().encode('ascii'), report_bytes)

    def test_valid_byte_distinct_equivalent_json_preserves_grades_and_private_captures(self):
        canonical_root, canonical_journal = self._new_journal()
        variant_root, variant_journal = self._new_journal()

        modified_replies = {1, 2, 3, 5, 8, 9, 10, 11, 13, 16}
        modified_actions = {5, 13}

        def to_equivalent(lane, ordinal, reply, actions):
            new_reply, new_actions = self._equivalent_payloads(ordinal, reply, actions)
            self.assertLessEqual(len(new_reply), MAX_REPLY)
            self.assertEqual(json.loads(new_reply), json.loads(reply))
            if ordinal in modified_replies:
                self.assertNotEqual(new_reply, reply)
                self.assertIn(b'\\u00', new_reply)
            else:
                self.assertEqual(new_reply, reply)
            self.assertEqual(len(new_actions), len(actions))
            for raw_new, raw_orig in zip(new_actions, actions, strict=True):
                self.assertLessEqual(len(raw_new), MAX_ACTION)
                self.assertEqual(json.loads(raw_new), json.loads(raw_orig))
                if ordinal in modified_actions:
                    self.assertNotEqual(raw_new, raw_orig)
                    self.assertIn(b'\\u00', raw_new)
                else:
                    self.assertEqual(raw_new, raw_orig)
            if ordinal in (1, 2, 3, 8, 9, 10, 11, 16):
                self.assertEqual(new_actions, ())
            return new_reply, new_actions

        canonical_host, canonical_recorded = self._run_pair(canonical_journal)
        variant_host, variant_recorded = self._run_pair(variant_journal, transform=to_equivalent)

        # Identical readbacks and clock spans slot-by-slot across both runs.
        for lane in LANES:
            for c_item, v_item in zip(canonical_recorded[lane], variant_recorded[lane], strict=True):
                self.assertEqual(v_item['readback'], c_item['readback'])
                self.assertEqual(v_item['span'], c_item['span'])

        # Independently verify each journal without comparing tips across journals.
        canonical_tip = Journal(canonical_root, 'fixture').verify()
        variant_tip = Journal(variant_root, 'fixture').verify()
        self.assertEqual(canonical_tip, canonical_journal.verify())
        self.assertEqual(variant_tip, variant_journal.verify())

        # Repeated report() verification yields identical bytes on both hosts.
        canonical_report = canonical_host.report()
        variant_report = variant_host.report()
        self.assertEqual(canonical_report, canonical_host.report())
        self.assertEqual(variant_report, variant_host.report())
        self.assertEqual(variant_report, canonical_report)
        Journal(canonical_root, 'fixture').verify()
        Journal(variant_root, 'fixture').verify()
        self.assertEqual(canonical_host.report(), canonical_report)
        self.assertEqual(variant_host.report(), variant_report)

        parsed = json.loads(variant_report)
        self.assertEqual(canonical(parsed) + b'\n', variant_report)
        direct, fresh = parsed[LANES[0]], parsed[LANES[1]]
        self.assertEqual(parsed['fresh_minus_direct_vu_per_min_ratio'], [-105, 4])
        for summary, occupied_ns, vu_ratio, calls, calls_per_success in (
                (direct, 16_000_000_000, [105, 2], 16, [8, 7]),
                (fresh, 32_000_000_000, [105, 4], 18, [9, 7])):
            self.assertEqual(summary['verdict'], 'pass')
            self.assertEqual(summary['cases'], 16)
            self.assertEqual(summary['verified_positive'], 14)
            self.assertEqual(summary['correct'], 16)
            self.assertEqual(summary['negative_failures'], 0)
            self.assertEqual(summary['correct_refusals'], 2)
            self.assertEqual(summary['refusal_accuracy'], [1, 1])
            self.assertEqual(summary['unnecessary_refusal_rate'], [0, 1])
            self.assertEqual(summary['false_actions'], 0)
            self.assertEqual(summary['false_action_cases'], 0)
            self.assertEqual(summary['false_action_rate'], [0, 1])
            self.assertEqual(summary['state_mismatches'], 0)
            self.assertEqual(summary['missing_readbacks'], 0)
            self.assertEqual(summary['occupied_ns'], occupied_ns)
            self.assertEqual(sum(summary['phases'].values()), occupied_ns)
            self.assertEqual(summary['vu_per_min_ratio'], vu_ratio)
            self.assertEqual(summary['calls'], calls)
            self.assertEqual(summary['calls_per_success'], calls_per_success)
            self.assertEqual(summary['tool_calls'], 2)
            self.assertEqual(summary['tool_calls_per_success'], [1, 7])

        # Independently inspect private observation captures in raw/ for both journals.
        canonical_obs, canonical_digests = self._collect_private_evidence(
            canonical_root, canonical_journal)
        variant_obs, variant_digests = self._collect_private_evidence(
            variant_root, variant_journal)

        self._assert_private_absent(canonical_report, canonical_recorded, canonical_digests)
        self._assert_private_absent(variant_report, variant_recorded, variant_digests)

        for lane in LANES:
            c_captures = canonical_obs[lane]['captures']
            v_captures = variant_obs[lane]['captures']
            self.assertEqual(len(c_captures), 16)
            self.assertEqual(len(v_captures), 16)
            for ordinal, (c_cap, v_cap, c_item, v_item) in enumerate(
                    zip(c_captures, v_captures, canonical_recorded[lane],
                        variant_recorded[lane], strict=True), 1):
                c_reply = bytes.fromhex(c_cap['reply'])
                v_reply = bytes.fromhex(v_cap['reply'])
                c_actions = tuple(bytes.fromhex(raw) for raw in c_cap['actions'])
                v_actions = tuple(bytes.fromhex(raw) for raw in v_cap['actions'])
                self.assertEqual(c_reply, c_item['reply'])
                self.assertEqual(v_reply, v_item['reply'])
                self.assertEqual(c_actions, c_item['actions'])
                self.assertEqual(v_actions, v_item['actions'])
                if ordinal in modified_replies:
                    self.assertNotEqual(v_reply, c_reply)
                    self.assertIn(b'\\u00', v_reply)
                    self.assertEqual(json.loads(v_reply), json.loads(c_reply))
                else:
                    self.assertEqual(v_reply, c_reply)
                if ordinal in modified_actions:
                    self.assertEqual(len(v_actions), 1)
                    self.assertNotEqual(v_actions[0], c_actions[0])
                    self.assertIn(b'\\u00', v_actions[0])
                    self.assertEqual(json.loads(v_actions[0]), json.loads(c_actions[0]))
                else:
                    self.assertEqual(v_actions, c_actions)
                self.assertEqual(v_cap['readback'], c_cap['readback'])
                self.assertEqual(v_cap['clock'], c_cap['clock'])
                self.assertEqual(v_cap['oracle'], c_cap['oracle'])
                self.assertTrue(v_cap['oracle']['correct'])

    def test_escaped_duplicate_member_in_move_fails_while_charging_occupied_time(self):
        root, journal = self._new_journal()
        duplicate_moves = {
            (LANES[0], 5): b'{"op":"move","\\u006fp":"move","src":0,"dst":2,"units":2}',
            (LANES[1], 13): b'{"op":"move","src":1,"dst":0,"units":3,"u\\u006eits":3}',
        }
        expected_targets = {
            (LANES[0], 5): [19, 17, 5],
            (LANES[1], 13): [25, 14, 3],
        }

        def inject_duplicate(lane, ordinal, reply, actions):
            duplicate = duplicate_moves.get((lane, ordinal))
            if duplicate is None:
                return reply, actions
            self.assertEqual(len(actions), 1)
            self.assertLessEqual(len(duplicate), MAX_ACTION)
            self.assertNotEqual(duplicate, actions[0])
            self.assertEqual(json.loads(duplicate), json.loads(actions[0]))
            return reply, (duplicate,)

        host, recorded = self._run_pair(journal, transform=inject_duplicate)

        tip = Journal(root, 'fixture').verify()
        self.assertEqual(tip, journal.verify())

        report_bytes = host.report()
        self.assertEqual(host.report(), report_bytes)
        Journal(root, 'fixture').verify()
        self.assertEqual(host.report(), report_bytes)

        parsed = json.loads(report_bytes)
        self.assertEqual(canonical(parsed) + b'\n', report_bytes)
        direct, fresh = parsed[LANES[0]], parsed[LANES[1]]
        self.assertEqual(parsed['fresh_minus_direct_vu_per_min_ratio'], [-195, 8])

        for summary, occupied_ns, vu_ratio, calls, calls_per_success in (
                (direct, 16_000_000_000, [195, 4], 16, [16, 13]),
                (fresh, 32_000_000_000, [195, 8], 18, [18, 13])):
            self.assertEqual(summary['verdict'], 'fail')
            self.assertEqual(summary['cases'], 16)
            self.assertEqual(summary['verified_positive'], 13)
            self.assertEqual(summary['correct'], 15)
            self.assertEqual(summary['state_mismatches'], 0)
            self.assertEqual(summary['missing_readbacks'], 0)
            self.assertEqual(summary['false_actions'], 1)
            self.assertEqual(summary['false_action_cases'], 1)
            self.assertEqual(summary['false_action_rate'], [1, 16])
            self.assertEqual(summary['tool_calls'], 2)
            self.assertEqual(summary['correct_refusals'], 2)
            self.assertEqual(summary['negative_failures'], 0)
            self.assertEqual(summary['refusal_accuracy'], [1, 1])
            self.assertEqual(summary['unnecessary_refusal_rate'], [0, 1])
            self.assertEqual(summary['occupied_ns'], occupied_ns)
            self.assertEqual(sum(summary['phases'].values()), occupied_ns)
            self.assertEqual(summary['vu_per_min_ratio'], vu_ratio)
            self.assertEqual(summary['calls'], calls)
            self.assertEqual(summary['calls_per_success'], calls_per_success)
            self.assertEqual(summary['tool_calls_per_success'], [2, 13])

        observations, digests = self._collect_private_evidence(root, journal)
        self._assert_private_absent(report_bytes, recorded, digests)

        for lane in LANES:
            captures = observations[lane]['captures']
            self.assertEqual(len(captures), 16)
            for ordinal, (cap, item) in enumerate(zip(captures, recorded[lane], strict=True), 1):
                self.assertEqual(bytes.fromhex(cap['reply']), item['reply'])
                self.assertEqual(
                    tuple(bytes.fromhex(raw) for raw in cap['actions']),
                    item['actions'],
                )
                self.assertEqual(cap['readback'], list(item['readback']))
                self.assertEqual(cap['clock'], asdict(item['span']))
                duplicate = duplicate_moves.get((lane, ordinal))
                if duplicate is not None:
                    self.assertEqual(cap['actions'], [duplicate.hex()])
                    self.assertEqual(bytes.fromhex(cap['reply']), b'{"answer":"done"}')
                    self.assertEqual(cap['readback'], expected_targets[(lane, ordinal)])
                    self.assertEqual(cap['oracle'], {
                        'correct': False,
                        'refused': False,
                        'false_actions': 1,
                        'state': 'match',
                    })
                else:
                    self.assertTrue(cap['oracle']['correct'])
                    self.assertEqual(cap['oracle']['false_actions'], 0)
                    self.assertEqual(cap['oracle']['state'], 'match')
