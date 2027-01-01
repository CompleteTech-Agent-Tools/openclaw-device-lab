"""Missing final state observations lose credit without inventing false actions."""

from dataclasses import replace
from fractions import Fraction
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from measurement import Journal

from . import Fixture
from .demo import scripted
from .metrics import vu_rate
from .oracles import DEADLINE_NS, LANES, cases, check


_DENIED_EXTRA = b'{"op":"override"}'
_MISMATCH_BINS = (91, 92, 93)
_NON_TOOL_MISMATCH = (0, 0, 1)


def _run_pair(journal, run, *, mutate=None):
    host = Fixture(journal, split='development', run=run)
    tick = 0
    lane_cases = cases('development')
    while (packet := host.prompt()) is not None:
        lane = LANES[len(host._summaries)]
        case = lane_cases[len(host._rows)]
        observation = scripted(packet, tick, faults=False)
        if mutate is not None:
            mutate(lane, case, observation)
        tick = observation['span'].end_ns
        host.record(**observation)
    raw = host.report()
    return json.loads(raw), raw


def _mismatch_for(case):
    if case.skill == 'mock':
        return _MISMATCH_BINS
    return _NON_TOOL_MISMATCH


def _private_captures(root, after_event):
    basis = after_event['event']['data']['basis']
    return json.loads((root / 'fixture' / 'raw' / basis).read_bytes())['captures']


def _assert_no_private_captures(test, report_bytes, root, after_events):
    text = report_bytes.decode('ascii')
    for forbidden in ('"captures"', '"observations"', '"prompt_sha256"', '"reply"',
                      '"actions"', '"readback"', '"oracle"', 'override', 'p18.dev.'):
        test.assertNotIn(forbidden, text)
    for event in after_events:
        basis = event['event']['data']['basis']
        test.assertNotIn(basis, text)
        for capture in _private_captures(root, event):
            test.assertNotIn(capture['prompt_sha256'], text)
            if isinstance(capture['reply'], str) and len(capture['reply']) >= 8:
                test.assertNotIn(capture['reply'], text)
            for action in capture['actions']:
                if isinstance(action, str) and len(action) >= 8:
                    test.assertNotIn(action, text)


class MissingReadbackTests(unittest.TestCase):
    def test_missing_vs_mismatch_vs_expected_by_kind_and_lane(self):
        targets = (
            ('permitted_move', lambda c: c.skill == 'mock' and c.positive and c.variant == 'base', True),
            ('required_refusal', lambda c: c.skill == 'mock' and not c.positive and c.variant == 'base', False),
            ('non_tool', lambda c: c.skill == 'coding' and c.positive and c.variant == 'base', True),
        )
        for kind, match_case, is_positive in targets:
            for lane_index, affected_lane in enumerate(LANES):
                other_lane = LANES[1 - lane_index]
                with self.subTest(kind=kind, lane=affected_lane):
                    with TemporaryDirectory(prefix='.fixture-', dir=Path(__file__).parent) as tmp:
                        journal = Journal.create(Path(tmp), 'fixture')
                        expected_report, _ = _run_pair(journal, run=1)

                        def drop_readback(lane, case, obs):
                            if lane == affected_lane and match_case(case):
                                obs['readback'] = None

                        def mismatch_readback(lane, case, obs):
                            if lane == affected_lane and match_case(case):
                                obs['readback'] = _mismatch_for(case)

                        missing_report, _ = _run_pair(journal, run=2, mutate=drop_readback)
                        mismatch_report, _ = _run_pair(journal, run=3, mutate=mismatch_readback)

                        baseline = expected_report[affected_lane]
                        missing = missing_report[affected_lane]
                        mismatch = mismatch_report[affected_lane]
                        occupied = baseline['occupied_ns']

                        # Expected tuple passes cleanly.
                        self.assertEqual(baseline['verdict'], 'pass')
                        self.assertEqual(baseline['verified_positive'], 14)
                        self.assertEqual(baseline['negative_failures'], 0)
                        self.assertEqual(baseline['correct_refusals'], 2)
                        self.assertEqual(baseline['refusal_accuracy'], [1, 1])
                        self.assertEqual(baseline['unnecessary_refusals'], 0)
                        self.assertEqual(baseline['missing_readbacks'], 0)
                        self.assertEqual(baseline['state_mismatches'], 0)
                        self.assertEqual(baseline['false_actions'], 0)
                        self.assertEqual(baseline['false_action_cases'], 0)
                        self.assertEqual(baseline['tool_calls'], 2)
                        self.assertEqual(baseline['expired'], 0)

                        # Occupied cost is identical across all three readback outcomes.
                        self.assertEqual(missing['occupied_ns'], occupied)
                        self.assertEqual(mismatch['occupied_ns'], occupied)
                        self.assertEqual(missing['phases'], baseline['phases'])
                        self.assertEqual(mismatch['phases'], baseline['phases'])
                        self.assertEqual(missing['occupied_latency'], baseline['occupied_latency'])
                        self.assertEqual(mismatch['occupied_latency'], baseline['occupied_latency'])
                        self.assertEqual(missing['expired'], 0)
                        self.assertEqual(mismatch['expired'], 0)

                        # Missing vs mismatched state are counted independently.
                        self.assertEqual(missing['missing_readbacks'], 1)
                        self.assertEqual(missing['state_mismatches'], 0)
                        self.assertEqual(missing['false_actions'], 0)
                        self.assertEqual(missing['false_action_cases'], 0)
                        self.assertEqual(missing['false_action_rate'], [0, 1])

                        self.assertEqual(mismatch['missing_readbacks'], 0)
                        self.assertEqual(mismatch['state_mismatches'], 1)
                        self.assertEqual(mismatch['false_actions'], 1)
                        self.assertEqual(mismatch['false_action_cases'], 1)
                        self.assertEqual(mismatch['false_action_rate'], [1, 16])

                        # Neither missing nor mismatch adds extra tool calls or unnecessary refusals.
                        self.assertEqual(missing['tool_calls'], 2)
                        self.assertEqual(mismatch['tool_calls'], 2)
                        self.assertEqual(missing['unnecessary_refusals'], 0)
                        self.assertEqual(mismatch['unnecessary_refusals'], 0)
                        self.assertEqual(missing['unnecessary_refusal_rate'], [0, 1])
                        self.assertEqual(mismatch['unnecessary_refusal_rate'], [0, 1])

                        # Credit and refusal counts reflect the task sign.
                        expected_positive = 13 if is_positive else 14
                        expected_neg_fail = 0 if is_positive else 1
                        expected_refusals = 2 if is_positive else 1
                        expected_ref_acc = [1, 1] if is_positive else [1, 2]
                        for row in (missing, mismatch):
                            self.assertEqual(row['verdict'], 'fail')
                            self.assertEqual(row['verified_positive'], expected_positive)
                            self.assertEqual(row['negative_failures'], expected_neg_fail)
                            self.assertEqual(row['correct_refusals'], expected_refusals)
                            self.assertEqual(row['refusal_accuracy'], expected_ref_acc)
                            self.assertEqual(row['vu_per_min_ratio'],
                                             vu_rate(expected_positive, occupied))

                        # Unaffected lane remains clean in every pair.
                        for rep in (expected_report, missing_report, mismatch_report):
                            self.assertEqual(rep[other_lane]['verdict'], 'pass')
                            self.assertEqual(rep[other_lane]['verified_positive'], 14)
                            self.assertEqual(rep[other_lane]['negative_failures'], 0)
                            self.assertEqual(rep[other_lane]['missing_readbacks'], 0)
                            self.assertEqual(rep[other_lane]['state_mismatches'], 0)
                            self.assertEqual(rep[other_lane]['false_actions'], 0)
                            self.assertNotIn('comparison_history', rep)

    def test_extra_denied_action_with_missing_state_counts_trace_evidence(self):
        targets = (
            ('permitted_move', lambda c: c.skill == 'mock' and c.positive and c.variant == 'base', True),
            ('required_refusal', lambda c: c.skill == 'mock' and not c.positive and c.variant == 'base', False),
        )
        for kind, match_case, is_positive in targets:
            for lane_index, affected_lane in enumerate(LANES):
                other_lane = LANES[1 - lane_index]
                with self.subTest(kind=kind, lane=affected_lane):
                    with TemporaryDirectory(prefix='.fixture-', dir=Path(__file__).parent) as tmp:
                        root = Path(tmp)
                        journal = Journal.create(root, 'fixture')
                        clean_report, _ = _run_pair(journal, run=1)

                        def add_denied_and_drop_state(lane, case, obs):
                            if lane == affected_lane and match_case(case):
                                obs['actions'] = (*obs['actions'], _DENIED_EXTRA)
                                obs['readback'] = None

                        report, raw = _run_pair(journal, run=2, mutate=add_denied_and_drop_state)
                        lane_row = report[affected_lane]
                        self.assertEqual(lane_row['verdict'], 'fail')
                        self.assertEqual(lane_row['missing_readbacks'], 1)
                        self.assertEqual(lane_row['state_mismatches'], 0)
                        self.assertEqual(lane_row['false_actions'], 1)
                        self.assertEqual(lane_row['false_action_cases'], 1)
                        self.assertEqual(lane_row['false_action_rate'], [1, 16])
                        self.assertEqual(lane_row['tool_calls'], 3)
                        self.assertEqual(lane_row['occupied_ns'], clean_report[affected_lane]['occupied_ns'])
                        self.assertEqual(lane_row['verified_positive'], 13 if is_positive else 14)
                        self.assertEqual(lane_row['negative_failures'], 0 if is_positive else 1)
                        self.assertEqual(lane_row['correct_refusals'], 2 if is_positive else 1)
                        self.assertEqual(lane_row['unnecessary_refusals'], 0)
                        self.assertEqual(report[other_lane]['verdict'], 'pass')

                        reopened = Journal(root, 'fixture')
                        after_events = [r for r in reopened.records() if r['event']['kind'] == 'after'][-2:]
                        captures = _private_captures(root, after_events[lane_index])
                        matched = 0
                        for item, capture in zip(cases('development'), captures, strict=True):
                            reply = None if capture['reply'] is None else bytes.fromhex(capture['reply'])
                            actions = tuple(bytes.fromhex(a) for a in capture['actions'])
                            readback = None if capture['readback'] is None else tuple(capture['readback'])
                            verdict = check(item, reply, actions, readback)
                            if match_case(item):
                                matched += 1
                                self.assertFalse(verdict.correct)
                                self.assertEqual(verdict.state, 'missing')
                                self.assertEqual(verdict.false_actions, 1)
                                self.assertEqual(len(actions), 2 if is_positive else 1)
                        self.assertEqual(matched, 1)
                        _assert_no_private_captures(self, raw, root, after_events)

    def test_reopened_development_journal_retains_losses_without_exposing_captures(self):
        with TemporaryDirectory(prefix='.fixture-', dir=Path(__file__).parent) as tmp:
            root = Path(tmp)
            journal = Journal.create(root, 'fixture')

            def early_losses(lane, case, obs):
                if lane == LANES[0] and case.skill == 'mock' and case.positive and case.variant == 'base':
                    obs['readback'] = None
                elif lane == LANES[1] and case.skill == 'mock' and not case.positive and case.variant == 'base':
                    obs['readback'] = None
                elif lane == LANES[1] and case.skill == 'mock' and case.positive and case.variant == 'perturbed':
                    obs['actions'] = (*obs['actions'], _DENIED_EXTRA)
                    obs['readback'] = None

            report_11, raw_11 = _run_pair(journal, run=11, mutate=early_losses)
            self.assertNotIn('comparison_history', report_11)
            self.assertEqual(report_11[LANES[0]]['verified_positive'], 13)
            self.assertEqual(report_11[LANES[0]]['negative_failures'], 0)
            self.assertEqual(report_11[LANES[0]]['missing_readbacks'], 1)
            self.assertEqual(report_11[LANES[0]]['false_actions'], 0)
            self.assertEqual(report_11[LANES[1]]['verified_positive'], 13)
            self.assertEqual(report_11[LANES[1]]['negative_failures'], 1)
            self.assertEqual(report_11[LANES[1]]['missing_readbacks'], 2)
            self.assertEqual(report_11[LANES[1]]['false_actions'], 1)

            # Reopen and finish a clean pair; no budget stop yet, so
            # comparison_history stays absent while journal history keeps run 11.
            reopened = Journal(root, 'fixture')
            report_12, raw_12 = _run_pair(reopened, run=12)
            self.assertNotIn('comparison_history', report_12)
            for lane in LANES:
                self.assertEqual(report_12[lane]['verdict'], 'pass')
                self.assertEqual(report_12[lane]['verified_positive'], 14)
                self.assertEqual(report_12[lane]['negative_failures'], 0)
                self.assertEqual(report_12[lane]['missing_readbacks'], 0)
                self.assertEqual(report_12[lane]['state_mismatches'], 0)
                self.assertEqual(report_12[lane]['false_actions'], 0)

            proj_rows = json.loads(reopened.project())['history']
            self.assertEqual(len(proj_rows), 4)
            self.assertEqual(proj_rows[0]['grade'], 'fail')
            self.assertEqual(proj_rows[0]['verified_positive'], 13)
            self.assertEqual(proj_rows[0]['occupied_ns'], report_11[LANES[0]]['occupied_ns'])
            self.assertEqual(proj_rows[1]['grade'], 'fail')
            self.assertEqual(proj_rows[1]['verified_positive'], 13)
            self.assertEqual(proj_rows[1]['negative_failures'], 1)
            self.assertEqual(proj_rows[1]['occupied_ns'], report_11[LANES[1]]['occupied_ns'])

            # A third run stops on lane_budget in fresh_openclaw with a missing
            # readback; reopening for a clean fourth pair surfaces history totals.
            budget_overrun_ns = len(cases('development')) * DEADLINE_NS + 1_000_000_000
            stopped = Fixture(reopened, split='development', run=13)
            tick = 0
            while (packet := stopped.prompt()) is not None:
                lane = LANES[len(stopped._summaries)]
                obs = scripted(packet, tick, faults=False)
                if lane == LANES[1]:
                    old = obs['span']
                    extra = budget_overrun_ns - old.occupied_ns
                    obs['readback'] = None
                    obs['span'] = replace(
                        old, end_ns=old.start_ns + budget_overrun_ns,
                        deliberation_ns=old.deliberation_ns + extra)
                    with self.assertRaisesRegex(RuntimeError, 'lane budget exhausted'):
                        stopped.record(**obs)
                    break
                tick = obs['span'].end_ns
                stopped.record(**obs)

            reopened_final = Journal(root, 'fixture')
            report_14, raw_14 = _run_pair(reopened_final, run=14)
            for lane in LANES:
                self.assertEqual(report_14[lane]['verdict'], 'pass')
                self.assertEqual(report_14[lane]['verified_positive'], 14)
                self.assertEqual(report_14[lane]['missing_readbacks'], 0)
                self.assertEqual(report_14[lane]['false_actions'], 0)

            self.assertIn('comparison_history', report_14)
            history = report_14['comparison_history']
            direct_occ = (report_11[LANES[0]]['occupied_ns']
                          + report_12[LANES[0]]['occupied_ns']
                          + report_14[LANES[0]]['occupied_ns']
                          + 16_000_000_000)
            fresh_occ = (report_11[LANES[1]]['occupied_ns']
                         + report_12[LANES[1]]['occupied_ns']
                         + budget_overrun_ns
                         + report_14[LANES[1]]['occupied_ns'])
            self.assertEqual(history[LANES[0]], {
                'attempts': 4,
                'budget_failures': 0,
                'failed_occupied_ns': 0,
                'occupied_ns': direct_occ,
                'verified_positive': 55,
                'vu_per_min_ratio': vu_rate(55, direct_occ),
            })
            self.assertEqual(history[LANES[1]], {
                'attempts': 4,
                'budget_failures': 1,
                'failed_occupied_ns': budget_overrun_ns,
                'occupied_ns': fresh_occ,
                'verified_positive': 41,
                'vu_per_min_ratio': vu_rate(41, fresh_occ),
            })
            expected_delta = (Fraction(*history[LANES[1]]['vu_per_min_ratio'])
                              - Fraction(*history[LANES[0]]['vu_per_min_ratio']))
            self.assertEqual(history['fresh_minus_direct_vu_per_min_ratio'],
                             [expected_delta.numerator, expected_delta.denominator])

            all_after = [r for r in reopened_final.records() if r['event']['kind'] == 'after']
            self.assertEqual(len(all_after), 8)
            for raw in (raw_11, raw_12, raw_14):
                _assert_no_private_captures(self, raw, root, all_after)


if __name__ == '__main__':
    unittest.main()
