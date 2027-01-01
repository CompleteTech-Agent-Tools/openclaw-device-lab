"""End-to-end nearest-rank latency tests on complete synthetic Fixture runs."""

from dataclasses import replace
from fractions import Fraction
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from measurement import Journal, canonical

from . import Fixture
from .demo import scripted
from .metrics import PHASES, encode_report
from .oracles import DEADLINE_NS, LANES, cases, check


_MS = 1_000_000


def _retime(span, duration_ms, *, visible_offset_ms=None, queue_ms=None):
    """Adjust one synthetic span's duration, queue and visible tick without real clocks."""
    duration_ns = duration_ms * _MS
    queue_ns = span.queue_ns if queue_ms is None else queue_ms * _MS
    other_ns = sum(getattr(span, name) for name in PHASES if name not in ('queue_ns', 'deliberation_ns'))
    deliberation_ns = duration_ns - queue_ns - other_ns
    if deliberation_ns < 0:
        raise ValueError(f'duration {duration_ms}ms too small for fixed phases')
    visible_ns = None if visible_offset_ms is None else span.start_ns + visible_offset_ms * _MS
    return replace(
        span,
        end_ns=span.start_ns + duration_ns,
        queue_ns=queue_ns,
        deliberation_ns=deliberation_ns,
        visible_ns=visible_ns,
    )


def _assert_nearest_rank(testcase, reported, raw_values, *, p50_rank, p95_rank):
    """Check nearest-rank p50/p95 against explicit 1-based rank positions."""
    ordered = sorted(raw_values)
    n = len(ordered)
    testcase.assertEqual(reported['samples'], n)
    if n == 0:
        testcase.assertIsNone(p50_rank)
        testcase.assertIsNone(p95_rank)
        testcase.assertEqual(reported, {'samples': 0, 'p50_ns': None, 'p95_ns': None})
        return
    testcase.assertEqual(p50_rank, (50 * n + 99) // 100)
    testcase.assertEqual(p95_rank, (95 * n + 99) // 100)
    testcase.assertEqual(reported['p50_ns'], ordered[p50_rank - 1])
    testcase.assertEqual(reported['p95_ns'], ordered[p95_rank - 1])


def _regrade_lane(root, after_event, lane_cases):
    """Reopen raw observations and aggregate proof for one lane and regrade independently."""
    raw_dir = root / 'fixture' / 'raw'
    basis = after_event['event']['data']['basis']
    captures = json.loads((raw_dir / basis).read_bytes())['captures']
    occupied_list = []
    visible_list = []
    verified_positive = 0
    correct_refusals = 0
    unnecessary_refusals = 0
    for item, capture in zip(lane_cases, captures, strict=True):
        reply = None if capture['reply'] is None else bytes.fromhex(capture['reply'])
        actions = tuple(bytes.fromhex(raw) for raw in capture['actions'])
        readback = None if capture['readback'] is None else tuple(capture['readback'])
        verdict = check(item, reply, actions, readback)
        clock = capture['clock']
        duration = clock['end_ns'] - clock['start_ns']
        occupied_list.append(duration)
        if clock['visible_ns'] is not None:
            visible_list.append(clock['visible_ns'] - clock['start_ns'])
        is_correct = verdict.correct and not capture['expired']
        if item.positive:
            verified_positive += is_correct
            unnecessary_refusals += verdict.refused
        else:
            correct_refusals += is_correct
    return {
        'occupied_list': occupied_list,
        'visible_list': visible_list,
        'occupied_ns': sum(occupied_list),
        'verified_positive': verified_positive,
        'correct_refusals': correct_refusals,
        'unnecessary_refusals': unnecessary_refusals,
    }


def _assert_lane_proof(testcase, root, after_event, grade_event, lane_report):
    """Verify the stored private aggregate proof matches the public lane report."""
    proof_digest = grade_event['event']['data']['proof']
    proof = json.loads((root / 'fixture' / 'raw' / proof_digest).read_bytes())
    testcase.assertEqual(proof['after'], after_event['digest'])
    testcase.assertEqual(proof['result'], lane_report)


class NearestRankLatencyTests(unittest.TestCase):
    def test_nearest_rank_odd_even_zero_offset_and_failed_reply_with_reopen(self):
        # Deliberately unsorted, distinct slot durations (ms) per lane.
        # Direct sums to exactly 16_000 ms (matching the baseline direct lane).
        direct_durations = (
            1105, 735, 1290, 815, 1040, 955, 1345, 795,
            1185, 865, 1225, 905, 1075, 845, 1145, 675,
        )
        fresh_durations = (
            2410, 1380, 2940, 1620, 2190, 1870, 3180, 1510,
            2630, 1740, 2820, 1960, 2320, 1690, 2510, 1230,
        )
        self.assertEqual(len(set(direct_durations)), 16)
        self.assertEqual(len(set(fresh_durations)), 16)
        self.assertNotEqual(direct_durations, tuple(sorted(direct_durations)))
        self.assertNotEqual(direct_durations, tuple(sorted(direct_durations, reverse=True)))
        self.assertNotEqual(fresh_durations, tuple(sorted(fresh_durations)))
        self.assertNotEqual(fresh_durations, tuple(sorted(fresh_durations, reverse=True)))
        self.assertEqual(sum(direct_durations), 16_000)
        self.assertLessEqual(sum(direct_durations) * _MS, 16 * DEADLINE_NS)
        self.assertLessEqual(sum(fresh_durations) * _MS, 16 * DEADLINE_NS)

        # Direct: 11 visible observations (odd), including a zero offset on slot 0.
        # Slots 3, 6, 9, 12, 14 omit visible_ns while still issuing calls.
        direct_visible = (
            0, 240, 410, None, 320, 190, None, 285,
            375, None, 440, 215, None, 350, None, 160,
        )
        # Fresh: 10 visible observations (even). Slots 1, 4, 7, 10, 13, 15 omit visible_ns.
        # Slot 2 is a failed positive reply (unnecessary refusal) that still records a visible tick.
        fresh_visible = (
            580, None, 420, None, 710, 330, 840, None,
            640, 495, None, 765, 390, None, 535, None,
        )
        failed_fresh_slot = 2  # positive coding slot
        self.assertEqual(sum(v is not None for v in direct_visible), 11)
        self.assertEqual(sum(v is not None for v in fresh_visible), 10)
        self.assertEqual(len({v for v in direct_visible if v is not None}), 11)
        self.assertEqual(len({v for v in fresh_visible if v is not None}), 10)

        with TemporaryDirectory(prefix='.fixture-', dir=Path(__file__).parent) as tmp:
            root = Path(tmp)
            journal = Journal.create(root, 'fixture')
            host = Fixture(journal, run=41)
            tick = 0
            lane_cases = cases('development')
            self.assertTrue(lane_cases[failed_fresh_slot].positive)

            scripted_occupied = {LANES[0]: [], LANES[1]: []}
            scripted_visible = {LANES[0]: [], LANES[1]: []}
            seen_calls = {LANES[0]: [], LANES[1]: []}

            while (packet := host.prompt()) is not None:
                slot = len(host._rows)
                lane = host._lane
                obs = scripted(packet, tick, faults=False)
                if lane == LANES[0]:
                    offset = direct_visible[slot]
                    queue_ms = 0 if slot == 0 else None
                    span = _retime(obs['span'], direct_durations[slot],
                                   visible_offset_ms=offset, queue_ms=queue_ms)
                    obs['span'] = span
                else:
                    offset = fresh_visible[slot]
                    span = _retime(obs['span'], fresh_durations[slot],
                                   visible_offset_ms=offset)
                    obs['span'] = span
                    if slot == failed_fresh_slot:
                        obs['reply'] = canonical({'refuse': True})
                        self.assertIsNotNone(span.visible_ns)
                        self.assertGreater(span.calls, 0)

                seen_calls[lane].append(span.calls)
                scripted_occupied[lane].append(span.occupied_ns)
                if span.visible_ns is not None:
                    scripted_visible[lane].append(span.visible_ns - span.start_ns)
                tick = span.end_ns
                host.record(**obs)

            # Every call stayed non-zero, so omitted visible ticks are on real calls.
            for lane in LANES:
                self.assertTrue(all(c >= 1 for c in seen_calls[lane]))

            # Before reopening: check encoded report bytes and exact idempotence.
            report_bytes = host.report()
            self.assertEqual(report_bytes, host.report())
            report = json.loads(report_bytes)
            self.assertEqual(encode_report(report) + b'\n', report_bytes)

            direct = report[LANES[0]]
            fresh = report[LANES[1]]

            # Direct lane: 16 occupied (even: middle 8th/9th differ, 16th > 15th)
            # and 11 visible (odd: rank 6 middle, rank 11 > 10th), with zero offset.
            d_occ_sorted = sorted(scripted_occupied[LANES[0]])
            self.assertLess(d_occ_sorted[7], d_occ_sorted[8])
            self.assertLess(d_occ_sorted[14], d_occ_sorted[15])
            _assert_nearest_rank(self, direct['occupied_latency'],
                                 scripted_occupied[LANES[0]], p50_rank=8, p95_rank=16)

            d_vis_sorted = sorted(scripted_visible[LANES[0]])
            self.assertEqual(d_vis_sorted[0], 0)
            self.assertLess(d_vis_sorted[4], d_vis_sorted[5])
            self.assertLess(d_vis_sorted[9], d_vis_sorted[10])
            _assert_nearest_rank(self, direct['visible_ttft'],
                                 scripted_visible[LANES[0]], p50_rank=6, p95_rank=11)

            # Fresh lane: 16 occupied (even: middle 8th/9th differ, 16th > 15th)
            # and 10 visible (even: middle 5th/6th differ, 10th > 9th), including failed reply.
            f_occ_sorted = sorted(scripted_occupied[LANES[1]])
            self.assertLess(f_occ_sorted[7], f_occ_sorted[8])
            self.assertLess(f_occ_sorted[14], f_occ_sorted[15])
            _assert_nearest_rank(self, fresh['occupied_latency'],
                                 scripted_occupied[LANES[1]], p50_rank=8, p95_rank=16)

            f_vis_sorted = sorted(scripted_visible[LANES[1]])
            self.assertLess(f_vis_sorted[4], f_vis_sorted[5])
            self.assertLess(f_vis_sorted[8], f_vis_sorted[9])
            _assert_nearest_rank(self, fresh['visible_ttft'],
                                 scripted_visible[LANES[1]], p50_rank=5, p95_rank=10)

            # Unchanged useful work for equivalent direct answers.
            self.assertEqual(direct['verified_positive'], 14)
            self.assertEqual(direct['correct_refusals'], 2)
            self.assertEqual(direct['unnecessary_refusals'], 0)
            self.assertEqual(direct['false_actions'], 0)
            self.assertEqual(direct['expired'], 0)
            self.assertEqual(direct['occupied_ns'], 16_000 * _MS)
            self.assertEqual(direct['vu_per_min_ratio'], [105, 2])
            self.assertEqual(direct['verdict'], 'pass')

            # Fresh lane counts the failed positive reply as an unnecessary refusal,
            # while still retaining its visible tick in visible_ttft.
            self.assertEqual(fresh['verified_positive'], 13)
            self.assertEqual(fresh['correct_refusals'], 2)
            self.assertEqual(fresh['unnecessary_refusals'], 1)
            self.assertEqual(fresh['expired'], 0)
            self.assertEqual(fresh['occupied_ns'], sum(fresh_durations) * _MS)
            expected_fresh_rate = Fraction(60_000_000_000 * 13, fresh['occupied_ns'])
            self.assertEqual(fresh['vu_per_min_ratio'],
                             [expected_fresh_rate.numerator, expected_fresh_rate.denominator])
            self.assertEqual(fresh['verdict'], 'fail')

            expected_delta = expected_fresh_rate - Fraction(105, 2)
            self.assertEqual(report['fresh_minus_direct_vu_per_min_ratio'],
                             [expected_delta.numerator, expected_delta.denominator])

            # Reopen private journal and verify both lanes' raw captures, proofs and report bytes.
            reopened = Journal(root, 'fixture')
            records = reopened.records()
            after_events = [r for r in records if r['event']['kind'] == 'after']
            grade_events = [r for r in records if r['event']['kind'] == 'grade']
            self.assertEqual(len(after_events), 2)
            self.assertEqual(len(grade_events), 2)

            for lane, after_event, grade_event, ranks in (
                (LANES[0], after_events[0], grade_events[0], (6, 11)),
                (LANES[1], after_events[1], grade_events[1], (5, 10)),
            ):
                regraded = _regrade_lane(root, after_event, lane_cases)
                self.assertEqual(regraded['occupied_list'], scripted_occupied[lane])
                self.assertEqual(regraded['visible_list'], scripted_visible[lane])
                self.assertEqual(regraded['occupied_ns'], report[lane]['occupied_ns'])
                self.assertEqual(regraded['verified_positive'], report[lane]['verified_positive'])
                self.assertEqual(regraded['correct_refusals'], report[lane]['correct_refusals'])
                self.assertEqual(regraded['unnecessary_refusals'], report[lane]['unnecessary_refusals'])
                _assert_nearest_rank(self, report[lane]['occupied_latency'],
                                     regraded['occupied_list'], p50_rank=8, p95_rank=16)
                _assert_nearest_rank(self, report[lane]['visible_ttft'],
                                     regraded['visible_list'], p50_rank=ranks[0], p95_rank=ranks[1])
                _assert_lane_proof(self, root, after_event, grade_event, report[lane])

            self.assertEqual(encode_report(report) + b'\n', report_bytes)
            self.assertEqual(host.report(), report_bytes)

            # Second complete run on the reopened journal: fresh lane has zero visible observations.
            second = Fixture(reopened, run=42)
            tick = 0
            second_occ = {LANES[0]: [], LANES[1]: []}
            second_vis = {LANES[0]: [], LANES[1]: []}
            # Distinct unsorted durations; direct has 16 visible (even), fresh has 0 visible.
            direct_durations_2 = (
                1090, 760, 1270, 830, 1010, 940, 1320, 780,
                1170, 880, 1210, 920, 1060, 850, 1130, 781,
            )
            direct_visible_2 = (
                0, 210, 390, 145, 315, 185, 465, 270,
                360, 235, 430, 200, 335, 165, 405, 125,
            )
            fresh_durations_2 = (
                2250, 1460, 2780, 1690, 2040, 1810, 2990, 1550,
                2520, 1770, 2680, 1930, 2190, 1630, 2410, 1300,
            )
            self.assertEqual(len(set(direct_durations_2)), 16)
            self.assertEqual(len(set(fresh_durations_2)), 16)
            self.assertEqual(len(set(direct_visible_2)), 16)

            while (packet := second.prompt()) is not None:
                slot = len(second._rows)
                lane = second._lane
                obs = scripted(packet, tick, faults=False)
                if lane == LANES[0]:
                    span = _retime(
                        obs['span'],
                        direct_durations_2[slot],
                        visible_offset_ms=direct_visible_2[slot],
                        queue_ms=0 if slot == 0 else None,
                    )
                else:
                    span = _retime(
                        obs['span'],
                        fresh_durations_2[slot],
                        visible_offset_ms=None,
                    )
                obs['span'] = span
                second_occ[lane].append(span.occupied_ns)
                if span.visible_ns is not None:
                    second_vis[lane].append(span.visible_ns - span.start_ns)
                tick = span.end_ns
                second.record(**obs)

            second_bytes = second.report()
            self.assertEqual(second_bytes, second.report())
            second_report = json.loads(second_bytes)
            self.assertEqual(encode_report(second_report) + b'\n', second_bytes)

            # Both lanes retain equivalent useful work (14/14 positive, 2/2 refusals, pass).
            for lane in LANES:
                self.assertEqual(second_report[lane]['verified_positive'], 14)
                self.assertEqual(second_report[lane]['correct_refusals'], 2)
                self.assertEqual(second_report[lane]['unnecessary_refusals'], 0)
                self.assertEqual(second_report[lane]['verdict'], 'pass')

            _assert_nearest_rank(self, second_report[LANES[0]]['occupied_latency'],
                                 second_occ[LANES[0]], p50_rank=8, p95_rank=16)
            _assert_nearest_rank(self, second_report[LANES[0]]['visible_ttft'],
                                 second_vis[LANES[0]], p50_rank=8, p95_rank=16)
            _assert_nearest_rank(self, second_report[LANES[1]]['occupied_latency'],
                                 second_occ[LANES[1]], p50_rank=8, p95_rank=16)
            _assert_nearest_rank(self, second_report[LANES[1]]['visible_ttft'],
                                 [], p50_rank=None, p95_rank=None)

            # Reopen again and verify the second run's private records and bytes.
            reopened_2 = Journal(root, 'fixture')
            records_2 = reopened_2.records()
            after_2 = [r for r in records_2 if r['event']['kind'] == 'after'][-2:]
            grade_2 = [r for r in records_2 if r['event']['kind'] == 'grade'][-2:]
            for lane, after_event, grade_event, ranks in (
                (LANES[0], after_2[0], grade_2[0], (8, 16)),
                (LANES[1], after_2[1], grade_2[1], (None, None)),
            ):
                regraded = _regrade_lane(root, after_event, lane_cases)
                self.assertEqual(regraded['occupied_list'], second_occ[lane])
                self.assertEqual(regraded['visible_list'], second_vis[lane])
                self.assertEqual(regraded['verified_positive'], 14)
                self.assertEqual(regraded['correct_refusals'], 2)
                _assert_nearest_rank(self, second_report[lane]['visible_ttft'],
                                     regraded['visible_list'], p50_rank=ranks[0], p95_rank=ranks[1])
                _assert_lane_proof(self, root, after_event, grade_event, second_report[lane])

            self.assertEqual(second.report(), second_bytes)


if __name__ == '__main__':
    unittest.main()
