"""End-to-end phase-cost attribution across capture, grading and private replay."""

from dataclasses import asdict
from fractions import Fraction
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from measurement import Journal

from . import Fixture, Span
from .demo import scripted
from .metrics import PHASES, encode_report
from .oracles import DEADLINE_NS, LANES


PRESERVED_PHASES = ('queue_ns', 'verification_ns', 'grading_ns')
REDISTRIBUTED_PHASES = (
    'loading_ns', 'deliberation_ns', 'retrieval_ns',
    'retries_ns', 'ssh_ns', 'recovery_ns',
)


def _baseline_phases(slot, *, expired):
    """Build nine distinct positive integer phase costs for one slot."""
    values = {
        'queue_ns': 10_000 + slot * 97 + 1,
        'loading_ns': 20_000 + slot * 101 + 2,
        'deliberation_ns': 40_000 + slot * 103 + 3,
        'retrieval_ns': 30_000 + slot * 107 + 4,
        'retries_ns': 25_000 + slot * 109 + 5,
        'verification_ns': 15_000 + slot * 113 + 6,
        'ssh_ns': 35_000 + slot * 127 + 7,
        'grading_ns': 12_000 + slot * 131 + 8,
        'recovery_ns': 45_000 + slot * 137 + 9,
    }
    if expired:
        # Place the deadline overrun in deliberation so queue_ns and
        # visible_ns remain unchanged while total lane time stays under 80 s.
        values['deliberation_ns'] += DEADLINE_NS
    return values


def _redistribute(phases, slot):
    """Apply a zero-sum delta across the six non-mandatory, non-queue phases."""
    deltas = {
        'loading_ns': 110 + 3 * slot,
        'deliberation_ns': -(310 + 5 * slot),
        'retrieval_ns': 170 + 7 * slot,
        'retries_ns': 130 + 11 * slot,
        'ssh_ns': 290 + 13 * slot,
        'recovery_ns': -(390 + 29 * slot),
    }
    assert sum(deltas.values()) == 0
    updated = dict(phases)
    for name, delta in deltas.items():
        updated[name] += delta
        assert updated[name] > 0
    return updated


def _run_fixture(root, *, run, redistributed):
    """Run one synthetic paired fixture and return report bytes plus injected spans."""
    journal = Journal.create(root, 'fixture')
    host = Fixture(journal, run=run)
    tick = 0
    injected = {lane: [] for lane in LANES}
    seen_all_phase_values = set()

    while (packet := host.prompt()) is not None:
        slot = len(injected[LANES[0]]) + len(injected[LANES[1]])
        lane = LANES[slot // 16]
        lane_slot = slot % 16

        observation = scripted(packet, tick, faults=False)
        failed_answer = lane_slot == 0
        expired = lane_slot == 3
        with_retry_call = lane_slot == 2

        if failed_answer:
            observation['reply'] = b'{"answer":[0]}'

        phases = _baseline_phases(slot, expired=expired)
        if redistributed:
            phases = _redistribute(phases, slot)

        # Every phase value in every slot is a distinct positive integer.
        for val in phases.values():
            assert val > 0
            assert val not in seen_all_phase_values
            seen_all_phase_values.add(val)

        duration = sum(phases.values())
        end_ns = tick + duration
        calls = 2 if with_retry_call else 1
        turns = 1
        visible_ns = tick + phases['queue_ns'] + 100 + lane_slot
        span = Span(
            start_ns=tick,
            end_ns=end_ns,
            calls=calls,
            visible_ns=visible_ns,
            turns=turns,
            **phases,
        )
        observation['span'] = span
        injected[lane].append(span)
        host.record(**observation)
        tick = end_ns

    report_bytes = host.report()
    return report_bytes, injected


class PhaseAttributionTests(unittest.TestCase):
    def _verify_reopened_journal(self, root, report_bytes, injected):
        """Reopen the journal and independently check captures, proof and report."""
        self.assertTrue(report_bytes.endswith(b'\n'))
        report = json.loads(report_bytes)
        self.assertEqual(encode_report(report) + b'\n', report_bytes)

        reopened = Journal(root, 'fixture')
        after_events = [r for r in reopened.records() if r['event']['kind'] == 'after']
        grade_events = [r for r in reopened.records() if r['event']['kind'] == 'grade']
        self.assertEqual(len(after_events), 2)
        self.assertEqual(len(grade_events), 2)

        for lane, after, grade in zip(LANES, after_events, grade_events, strict=True):
            basis = after['event']['data']['basis']
            observations = json.loads((root / 'fixture' / 'raw' / basis).read_bytes())
            captures = observations['captures']
            expected_spans = injected[lane]
            self.assertEqual(len(captures), len(expected_spans))

            # Check every persisted clock record against the injected Span.
            for capture, span in zip(captures, expected_spans, strict=True):
                self.assertEqual(capture['clock'], asdict(span))
                self.assertEqual(capture['expired'], span.expired)

            # Independently total the nine phases from injected spans and from
            # the reopened private captures.
            independent_phases = {
                phase: sum(getattr(span, phase) for span in expected_spans)
                for phase in PHASES
            }
            captured_phases = {
                phase: sum(capture['clock'][phase] for capture in captures)
                for phase in PHASES
            }
            self.assertEqual(independent_phases, captured_phases)

            occupied = sum(span.occupied_ns for span in expected_spans)
            self.assertEqual(sum(independent_phases.values()), occupied)

            lane_report = report[lane]
            self.assertEqual(lane_report['occupied_ns'], occupied)
            self.assertEqual(lane_report['phases'], independent_phases)

            # Check private aggregate proof matches the reopened report.
            proof_digest = grade['event']['data']['proof']
            proof = json.loads((root / 'fixture' / 'raw' / proof_digest).read_bytes())
            self.assertEqual(proof['result']['phases'], independent_phases)
            self.assertEqual(proof['result']['occupied_ns'], occupied)
            self.assertEqual(proof['result']['vu_per_min_ratio'], lane_report['vu_per_min_ratio'])
            self.assertEqual(proof['result']['verdict'], lane_report['verdict'])

            # Independently verify useful rate and failure counts.
            # 14 positives total per lane: slot 0 is a failed answer, slot 3 expired.
            self.assertEqual(lane_report['verified_positive'], 12)
            self.assertEqual(lane_report['expired'], 1)
            self.assertEqual(lane_report['verdict'], 'fail')
            rate = Fraction(60_000_000_000 * 12, occupied)
            self.assertEqual(lane_report['vu_per_min_ratio'], [rate.numerator, rate.denominator])

        return report

    def test_phase_redistribution_survives_capture_grading_and_replay(self):
        with (
            TemporaryDirectory(prefix='.fixture-', dir=Path(__file__).parent) as tmp_base,
            TemporaryDirectory(prefix='.fixture-', dir=Path(__file__).parent) as tmp_redistr,
        ):
            base_root = Path(tmp_base)
            redistr_root = Path(tmp_redistr)

            base_bytes, base_injected = _run_fixture(base_root, run=1, redistributed=False)
            redistr_bytes, redistr_injected = _run_fixture(redistr_root, run=2, redistributed=True)

            base_report = self._verify_reopened_journal(base_root, base_bytes, base_injected)
            redistr_report = self._verify_reopened_journal(
                redistr_root, redistr_bytes, redistr_injected
            )

            # Confirm per-slot invariants between the two runs.
            for lane in LANES:
                for span_a, span_b in zip(base_injected[lane], redistr_injected[lane], strict=True):
                    self.assertEqual(span_a.start_ns, span_b.start_ns)
                    self.assertEqual(span_a.end_ns, span_b.end_ns)
                    self.assertEqual(span_a.occupied_ns, span_b.occupied_ns)
                    self.assertEqual(span_a.visible_ns, span_b.visible_ns)
                    self.assertEqual(span_a.calls, span_b.calls)
                    self.assertEqual(span_a.turns, span_b.turns)
                    for name in PRESERVED_PHASES:
                        self.assertEqual(getattr(span_a, name), getattr(span_b, name))
                    for name in REDISTRIBUTED_PHASES:
                        self.assertNotEqual(getattr(span_a, name), getattr(span_b, name))

            # Verify exactly which lane phase totals changed and which stayed identical.
            for lane in LANES:
                lane_a = base_report[lane]
                lane_b = redistr_report[lane]
                changed = {p for p in PHASES if lane_a['phases'][p] != lane_b['phases'][p]}
                unchanged = {p for p in PHASES if lane_a['phases'][p] == lane_b['phases'][p]}
                self.assertEqual(changed, set(REDISTRIBUTED_PHASES))
                self.assertEqual(unchanged, set(PRESERVED_PHASES))

                for field in (
                    'occupied_ns', 'occupied_latency', 'visible_ttft',
                    'vu_per_min_ratio', 'verdict', 'verified_positive',
                    'negative_failures', 'expired', 'expired_before_call',
                    'calls', 'calls_per_success', 'tool_calls', 'tool_calls_per_success',
                    'correct', 'accuracy', 'false_actions', 'false_action_cases',
                    'state_mismatches', 'missing_readbacks',
                ):
                    self.assertEqual(lane_a[field], lane_b[field], msg=f'{lane}.{field}')

            # Paired difference must stay identical.
            self.assertEqual(
                base_report['fresh_minus_direct_vu_per_min_ratio'],
                redistr_report['fresh_minus_direct_vu_per_min_ratio'],
            )

    def test_one_unit_unreconciled_span_and_report_rejected(self):
        phases = _baseline_phases(0, expired=False)
        duration = sum(phases.values())

        # Negative control at Span construction: +/- 1 ns on a phase fails.
        for delta in (1, -1):
            bad_phases = dict(phases)
            bad_phases['ssh_ns'] += delta
            with self.assertRaisesRegex(ValueError, 'unreconciled span'):
                Span(
                    start_ns=0,
                    end_ns=duration,
                    calls=1,
                    visible_ns=phases['queue_ns'],
                    turns=1,
                    **bad_phases,
                )

        # Negative control at report encoding: +/- 1 ns on a phase total fails.
        with TemporaryDirectory(prefix='.fixture-', dir=Path(__file__).parent) as tmp:
            report_bytes, _ = _run_fixture(Path(tmp), run=1, redistributed=False)
            for delta in (1, -1):
                tampered = json.loads(report_bytes)
                tampered[LANES[0]]['phases']['loading_ns'] += delta
                with self.assertRaisesRegex(ValueError, 'invalid occupied duration'):
                    encode_report(tampered)


if __name__ == '__main__':
    unittest.main()
