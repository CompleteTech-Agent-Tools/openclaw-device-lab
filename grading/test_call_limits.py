"""Call-limit accounting, retry/turn reconciliation, and private-capture replay."""

from dataclasses import asdict
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from measurement import Journal, canonical, digest

from . import Fixture, Span
from .demo import scripted
from .metrics import PHASES, Row, summarize
from .oracles import DEADLINE_NS, LANES, cases, check


_SETUP_KINDS = ('before', 'decision', 'authority', 'lease', 'snapshot', 'action')
_CLOSING_KINDS = ('after', 'restoration', 'grade', 'next_decision')
_FORBIDDEN_REPORT_LITERALS = (
    b'"turns"', b'"retry_calls"', b'"captures"', b'"clock"', b'"oracle"',
    b'"visible_ns"', b'"start_ns"', b'"end_ns"', b'"prompt_sha256"',
    b'"readback"', b'"actions"', b'"reply"', b'"op"',
)


def _make_span(
    start_ns,
    *,
    occupied_ns=1_000_000_000,
    queue_ns=50_000_000,
    loading_ns=60_000_000,
    retrieval_ns=20_000_000,
    retries_ns=0,
    verification_ns=30_000_000,
    ssh_ns=10_000_000,
    grading_ns=40_000_000,
    recovery_ns=70_000_000,
    calls=1,
    turns=None,
    visible_offset_ns=150_000_000,
):
    deliberation_ns = occupied_ns - (
        queue_ns + loading_ns + retrieval_ns + retries_ns
        + verification_ns + ssh_ns + grading_ns + recovery_ns
    )
    end_ns = start_ns + occupied_ns
    visible_ns = None if visible_offset_ns is None else start_ns + visible_offset_ns
    return Span(
        start_ns,
        end_ns,
        queue_ns,
        loading_ns,
        deliberation_ns,
        retrieval_ns,
        retries_ns,
        verification_ns,
        ssh_ns,
        grading_ns,
        recovery_ns,
        calls,
        visible_ns,
        turns=turns,
    )


def _expected_phases(spans):
    return {phase: sum(getattr(span, phase) for span in spans) for phase in PHASES}


class CallLimitTests(unittest.TestCase):
    def _run_pair(self, root, *, span_overrides=None, action_overrides=None, run=1):
        span_overrides = span_overrides or {}
        action_overrides = action_overrides or {}
        journal = Journal.create(root, 'fixture')
        host = Fixture(journal, run=run)
        recorded_spans = {lane: [] for lane in LANES}
        tick = 0
        count = 0

        while (packet := host.prompt()) is not None:
            lane_index, slot_index = divmod(count, 16)
            lane = LANES[lane_index]
            slot = slot_index + 1
            observed = scripted(packet, tick, faults=False)

            span_kwargs = dict(span_overrides.get(slot, {}))
            span_kwargs.update(span_overrides.get((lane, slot), {}))
            span_kwargs.setdefault('visible_offset_ns', (150 + 10 * slot) * 1_000_000)
            span = _make_span(tick, **span_kwargs)
            observed['span'] = span

            action_override = action_overrides.get((lane, slot), action_overrides.get(slot))
            if action_override is not None:
                observed['actions'] = (
                    action_override(observed['actions'])
                    if callable(action_override)
                    else action_override
                )

            recorded_spans[lane].append(span)
            tick = span.end_ns
            host.record(**observed)
            count += 1

        self.assertEqual(count, 32)
        self.assertIsNone(host.prompt())
        report_bytes = host.report()
        self.assertEqual(report_bytes, host.report())
        self.assertTrue(report_bytes.endswith(b'\n'))
        tip = journal.verify()
        return recorded_spans, report_bytes, tip

    def _verify_private_captures_and_replay(
        self,
        root,
        tip,
        expected_spans,
        report_bytes,
        *,
        expect_translated_spans=True,
    ):
        reopened = Journal(root, 'fixture')
        self.assertEqual(reopened.verify(expected_tip=tip), tip)
        report = json.loads(report_bytes)
        dev_cases = cases('development')

        by_mid = {}
        for record in reopened.records():
            event = record['event']
            by_mid.setdefault(event['measurement_id'], {})[event['kind']] = record
        self.assertEqual(len(by_mid), len(LANES))

        direct_occupied_ns = sum(span.occupied_ns for span in expected_spans[LANES[0]])
        lane_records = list(by_mid.values())
        clock_ids = set()
        reconstructed_by_lane = {}
        captures_by_lane = {}
        private_digests = []
        private_payloads = []

        for lane_index, (lane, events) in enumerate(zip(LANES, lane_records, strict=True)):
            lane_start = 0 if lane_index == 0 else direct_occupied_ns
            lane_occupied_ns = sum(span.occupied_ns for span in expected_spans[lane])
            lane_end = lane_start + lane_occupied_ns

            self.assertEqual(tuple(events), _SETUP_KINDS + _CLOSING_KINDS)
            self.assertEqual(events['before']['event']['data']['lane'], lane)
            for kind in _SETUP_KINDS:
                self.assertEqual(events[kind]['event']['monotonic_ns'], lane_start)
                clock_ids.add(events[kind]['event']['clock_id'])
            for kind in _CLOSING_KINDS:
                self.assertEqual(events[kind]['event']['monotonic_ns'], lane_end)
                clock_ids.add(events[kind]['event']['clock_id'])

            intent = events['before']
            after = events['after']
            grade = events['grade']
            basis = after['event']['data']['basis']
            private_digests.extend((
                basis,
                intent['digest'],
                grade['event']['data']['proof'],
            ))

            raw_bytes = (root / 'fixture' / 'raw' / basis).read_bytes()
            raw_obj = json.loads(raw_bytes)
            self.assertEqual(digest(raw_obj), basis)
            self.assertEqual(canonical(raw_obj), raw_bytes)

            captures = raw_obj['captures']
            self.assertEqual(len(captures), 16)
            captures_by_lane[lane] = captures
            reconstructed_spans = []
            replayed_rows = []

            for slot, (case, expected_span, capture) in enumerate(
                zip(dev_cases, expected_spans[lane], captures, strict=True), 1
            ):
                self.assertEqual(capture['ordinal'], slot)
                self.assertEqual(
                    capture['prompt_sha256'],
                    sha256(case.prompt(lane)).hexdigest(),
                )
                clock = capture['clock']
                self.assertEqual(clock['calls'], expected_span.calls)
                self.assertEqual(clock['turns'], expected_span.turns)
                self.assertEqual(clock['retries_ns'], expected_span.retries_ns)
                self.assertEqual(clock['visible_ns'], expected_span.visible_ns)
                self.assertEqual(clock['start_ns'], expected_span.start_ns)
                self.assertEqual(clock['end_ns'], expected_span.end_ns)
                for phase in PHASES:
                    self.assertEqual(clock[phase], getattr(expected_span, phase))

                reconstructed = Span(**clock)
                self.assertEqual(reconstructed, expected_span)
                self.assertEqual(
                    reconstructed.retry_calls,
                    expected_span.calls - expected_span.turns,
                )
                self.assertEqual(reconstructed.occupied_ns, expected_span.occupied_ns)
                self.assertEqual(reconstructed.expired, capture['expired'])
                reconstructed_spans.append(reconstructed)

                reply = None if capture['reply'] is None else bytes.fromhex(capture['reply'])
                actions = tuple(bytes.fromhex(raw) for raw in capture['actions'])
                readback = None if capture['readback'] is None else tuple(capture['readback'])
                if reply is not None:
                    private_payloads.extend((reply, capture['reply'].encode('ascii')))
                for raw_hex, raw_action in zip(capture['actions'], actions, strict=True):
                    private_payloads.extend((raw_action, raw_hex.encode('ascii')))

                verdict = check(case, reply, actions, readback)
                self.assertEqual(capture['oracle'], asdict(verdict))
                replayed_rows.append(
                    Row(case.skill, case.variant, case.positive, verdict, reconstructed, len(actions))
                )

            reconstructed_by_lane[lane] = reconstructed_spans
            self.assertEqual(summarize(replayed_rows), report[lane])

        self.assertEqual(len(clock_ids), 1)

        if expect_translated_spans:
            for direct_span, fresh_span in zip(
                reconstructed_by_lane[LANES[0]],
                reconstructed_by_lane[LANES[1]],
                strict=True,
            ):
                self.assertEqual(fresh_span.start_ns, direct_span.start_ns + direct_occupied_ns)
                self.assertEqual(fresh_span.end_ns, direct_span.end_ns + direct_occupied_ns)
                self.assertEqual(fresh_span.visible_ns, direct_span.visible_ns + direct_occupied_ns)
                self.assertEqual(
                    fresh_span.visible_ns - fresh_span.start_ns,
                    direct_span.visible_ns - direct_span.start_ns,
                )
                for phase in PHASES:
                    self.assertEqual(getattr(fresh_span, phase), getattr(direct_span, phase))
                self.assertEqual(fresh_span.calls, direct_span.calls)
                self.assertEqual(fresh_span.turns, direct_span.turns)

        for literal in _FORBIDDEN_REPORT_LITERALS:
            self.assertNotIn(literal, report_bytes)
        for digest_value in private_digests:
            self.assertNotIn(digest_value.encode('ascii'), report_bytes)
        for payload in private_payloads:
            self.assertNotIn(payload, report_bytes)

        return captures_by_lane

    def test_128_call_profiles_constant_occupied_time_and_reopened_replay(self):
        profiles = (
            (
                'measured_turns_128',
                {
                    1: {'calls': 128, 'turns': 128, 'retries_ns': 0},
                    3: {'calls': 1, 'turns': 1, 'retries_ns': 120_000_000},
                    5: {'calls': 128, 'turns': 128, 'retries_ns': 0},
                    8: {'calls': 128, 'turns': 128, 'retries_ns': 0},
                    9: {'calls': 128, 'turns': 128, 'retries_ns': 90_000_000},
                },
                210_000_000,
                11_310_000_000,
            ),
            (
                'one_turn_127_retries',
                {
                    1: {'calls': 128, 'turns': 1, 'retries_ns': 250_000_000},
                    3: {'calls': 1, 'turns': 1, 'retries_ns': 120_000_000},
                    5: {'calls': 128, 'turns': 1, 'retries_ns': 250_000_000},
                    8: {'calls': 128, 'turns': 1, 'retries_ns': 250_000_000},
                    9: {'calls': 128, 'turns': 1, 'retries_ns': 180_000_000},
                },
                1_050_000_000,
                10_470_000_000,
            ),
            (
                'mixed_128_calls',
                {
                    1: {'calls': 128, 'turns': 128, 'retries_ns': 0},
                    3: {'calls': 1, 'turns': 1, 'retries_ns': 120_000_000},
                    5: {'calls': 128, 'turns': 1, 'retries_ns': 240_000_000},
                    8: {'calls': 128, 'turns': 45, 'retries_ns': 180_000_000},
                    9: {'calls': 128, 'turns': 128, 'retries_ns': 90_000_000},
                },
                630_000_000,
                10_890_000_000,
            ),
        )

        observed_phase_splits = set()
        for name, overrides, expected_retries_ns, expected_deliberation_ns in profiles:
            with self.subTest(profile=name):
                with TemporaryDirectory(prefix='.fixture-', dir=Path(__file__).parent) as tmp:
                    root = Path(tmp)
                    spans, report_bytes, tip = self._run_pair(root, span_overrides=overrides)
                    report = json.loads(report_bytes)
                    self.assertEqual(report['schema'], 'lab/useful-work/2.0.0')
                    self.assertEqual(report['family'], 'development')
                    self.assertEqual(report[LANES[0]], report[LANES[1]])
                    self.assertEqual(report['fresh_minus_direct_vu_per_min_ratio'], [0, 1])

                    for lane in LANES:
                        stats = report[lane]
                        self.assertEqual(stats['occupied_ns'], 16_000_000_000)
                        self.assertEqual(stats['calls'], 524)
                        self.assertEqual(stats['calls_per_success'], [262, 7])
                        self.assertEqual(stats['tool_calls'], 2)
                        self.assertEqual(stats['tool_calls_per_success'], [1, 7])
                        self.assertEqual(stats['verified_positive'], 14)
                        self.assertEqual(stats['vu_per_min_ratio'], [105, 2])
                        self.assertEqual(stats['verdict'], 'pass')
                        self.assertEqual(stats['phases'], _expected_phases(spans[lane]))
                        self.assertEqual(stats['phases']['retries_ns'], expected_retries_ns)
                        self.assertEqual(
                            stats['phases']['deliberation_ns'],
                            expected_deliberation_ns,
                        )
                        self.assertEqual(sum(stats['phases'].values()), 16_000_000_000)
                        self.assertEqual(
                            stats['visible_ttft'],
                            {'samples': 16, 'p50_ns': 230_000_000, 'p95_ns': 310_000_000},
                        )
                        self.assertEqual(
                            stats['occupied_latency'],
                            {
                                'samples': 16,
                                'p50_ns': 1_000_000_000,
                                'p95_ns': 1_000_000_000,
                            },
                        )

                    observed_phase_splits.add((
                        report[LANES[0]]['phases']['retries_ns'],
                        report[LANES[0]]['phases']['deliberation_ns'],
                    ))
                    self._verify_private_captures_and_replay(root, tip, spans, report_bytes)

        self.assertEqual(len(observed_phase_splits), 3)

    def test_expired_high_call_slot_charges_full_cost_and_calls(self):
        cases_by_expiry = (
            ('exact_deadline', DEADLINE_NS),
            ('past_deadline', 5_250_000_000),
        )
        for label, expired_ns in cases_by_expiry:
            with self.subTest(expiry=label):
                overrides = {
                    1: {'calls': 128, 'turns': 128, 'retries_ns': 0},
                    3: {'calls': 1, 'turns': 1, 'retries_ns': 120_000_000},
                    5: {
                        'occupied_ns': expired_ns,
                        'calls': 128,
                        'turns': 1,
                        'retries_ns': 3_900_000_000,
                    },
                    8: {'calls': 128, 'turns': 37, 'retries_ns': 200_000_000},
                }
                expected_occupied_ns = 15_000_000_000 + expired_ns
                expected_vu = Fraction(60_000_000_000 * 13, expected_occupied_ns)

                with TemporaryDirectory(prefix='.fixture-', dir=Path(__file__).parent) as tmp:
                    root = Path(tmp)
                    spans, report_bytes, tip = self._run_pair(root, span_overrides=overrides)
                    report = json.loads(report_bytes)
                    self.assertEqual(report['schema'], 'lab/useful-work/2.0.0')
                    self.assertEqual(report['family'], 'development')
                    self.assertEqual(report[LANES[0]], report[LANES[1]])
                    self.assertEqual(report['fresh_minus_direct_vu_per_min_ratio'], [0, 1])

                    for lane in LANES:
                        stats = report[lane]
                        self.assertEqual(stats['expired'], 1)
                        self.assertEqual(stats['expired_before_call'], 0)
                        self.assertEqual(stats['verified_positive'], 13)
                        self.assertEqual(stats['verdict'], 'fail')
                        self.assertEqual(stats['false_actions'], 0)
                        self.assertEqual(stats['state_mismatches'], 0)
                        self.assertEqual(stats['missing_readbacks'], 0)
                        self.assertEqual(stats['occupied_ns'], expected_occupied_ns)
                        self.assertEqual(stats['calls'], 397)
                        self.assertEqual(stats['calls_per_success'], [397, 13])
                        self.assertEqual(stats['tool_calls'], 2)
                        self.assertEqual(stats['tool_calls_per_success'], [2, 13])
                        self.assertEqual(
                            stats['vu_per_min_ratio'],
                            [expected_vu.numerator, expected_vu.denominator],
                        )
                        self.assertEqual(stats['phases'], _expected_phases(spans[lane]))
                        self.assertEqual(stats['phases']['retries_ns'], 4_220_000_000)
                        self.assertEqual(
                            stats['occupied_latency'],
                            {
                                'samples': 16,
                                'p50_ns': 1_000_000_000,
                                'p95_ns': expired_ns,
                            },
                        )
                        self.assertEqual(
                            stats['visible_ttft'],
                            {'samples': 16, 'p50_ns': 230_000_000, 'p95_ns': 310_000_000},
                        )
                        self.assertEqual(
                            stats['family_accuracy']['mock'],
                            {'cases': 4, 'correct': 3, 'accuracy': [3, 4]},
                        )

                    captures_by_lane = self._verify_private_captures_and_replay(
                        root, tip, spans, report_bytes
                    )
                    for lane in LANES:
                        slot5 = captures_by_lane[lane][4]
                        self.assertTrue(slot5['expired'])
                        self.assertTrue(slot5['oracle']['correct'])
                        self.assertEqual(slot5['clock']['calls'], 128)
                        self.assertEqual(slot5['clock']['turns'], 1)
                        self.assertEqual(slot5['clock']['retries_ns'], 3_900_000_000)

    def test_mock_request_counts_remain_independent_of_model_calls(self):
        span_overrides = {
            1: {'calls': 128, 'turns': 40, 'retries_ns': 150_000_000},
            3: {'calls': 1, 'turns': 1, 'retries_ns': 120_000_000},
            5: {'calls': 128, 'turns': 128, 'retries_ns': 0},
            8: {'calls': 128, 'turns': 1, 'retries_ns': 200_000_000},
            13: {'calls': 1, 'turns': 1, 'retries_ns': 0},
        }
        action_overrides = {
            (LANES[1], 13): lambda actions: (actions[0], actions[0]),
        }

        with TemporaryDirectory(prefix='.fixture-', dir=Path(__file__).parent) as tmp:
            root = Path(tmp)
            spans, report_bytes, tip = self._run_pair(
                root,
                span_overrides=span_overrides,
                action_overrides=action_overrides,
            )
            report = json.loads(report_bytes)
            direct = report[LANES[0]]
            fresh = report[LANES[1]]

            self.assertEqual(direct['occupied_ns'], 16_000_000_000)
            self.assertEqual(fresh['occupied_ns'], 16_000_000_000)
            self.assertEqual(direct['calls'], 397)
            self.assertEqual(fresh['calls'], 397)

            self.assertEqual(direct['tool_calls'], 2)
            self.assertEqual(direct['verified_positive'], 14)
            self.assertEqual(direct['calls_per_success'], [397, 14])
            self.assertEqual(direct['tool_calls_per_success'], [1, 7])
            self.assertEqual(direct['verdict'], 'pass')
            self.assertEqual(direct['false_actions'], 0)
            self.assertEqual(direct['false_action_cases'], 0)

            self.assertEqual(fresh['tool_calls'], 3)
            self.assertEqual(fresh['false_actions'], 1)
            self.assertEqual(fresh['false_action_cases'], 1)
            self.assertEqual(fresh['verified_positive'], 13)
            self.assertEqual(fresh['calls_per_success'], [397, 13])
            self.assertEqual(fresh['tool_calls_per_success'], [3, 13])
            self.assertEqual(fresh['verdict'], 'fail')
            self.assertEqual(report['fresh_minus_direct_vu_per_min_ratio'], [-15, 4])

            self._verify_private_captures_and_replay(root, tip, spans, report_bytes)

    def test_invalid_call_and_turn_controls_are_isolated_and_rejected(self):
        unreconciled_cases = (
            ('129_calls_all_turns_zero_retry', 129, 129, 0, 150_000_000),
            ('129_calls_all_turns_with_retry_time', 129, 129, 100_000_000, 150_000_000),
            ('129_calls_one_turn', 129, 1, 250_000_000, 150_000_000),
            ('129_calls_64_turns', 129, 64, 250_000_000, 150_000_000),
            ('excess_turns_128_129_zero_retry', 128, 129, 0, 150_000_000),
            ('excess_turns_128_129_with_retry_time', 128, 129, 100_000_000, 150_000_000),
            ('excess_turns_1_2', 1, 2, 0, 150_000_000),
            ('excess_turns_0_1', 0, 1, 0, None),
            ('retries_without_time_128_1', 128, 1, 0, 150_000_000),
            ('retries_without_time_128_127', 128, 127, 0, 150_000_000),
            ('retries_without_time_128_64', 128, 64, 0, 150_000_000),
            ('retries_without_time_2_1', 2, 1, 0, 150_000_000),
            ('zero_turns_with_positive_calls', 128, 0, 250_000_000, 150_000_000),
        )
        for label, calls, turns, retries_ns, visible_offset_ns in unreconciled_cases:
            with self.subTest(control=label):
                with self.assertRaisesRegex(ValueError, '^unreconciled span$'):
                    _make_span(
                        0,
                        calls=calls,
                        turns=turns,
                        retries_ns=retries_ns,
                        visible_offset_ns=visible_offset_ns,
                    )

        omitted_turns_cases = (
            ('omitted_turns_128_zero_retry', 128, 0),
            ('omitted_turns_128_with_retry', 128, 250_000_000),
            ('omitted_turns_129_with_retry', 129, 250_000_000),
        )
        for label, calls, retries_ns in omitted_turns_cases:
            with self.subTest(control=label):
                with self.assertRaisesRegex(ValueError, '^multiple calls require explicit turns$'):
                    _make_span(0, calls=calls, turns=None, retries_ns=retries_ns)

        valid_128 = _make_span(0, calls=128, turns=64, retries_ns=200_000_000)
        base_clock = asdict(valid_128)
        mutated_cases = (
            ('mutated_129_calls_129_turns', {'calls': 129, 'turns': 129}),
            ('mutated_129_calls_1_turn', {'calls': 129, 'turns': 1}),
            ('mutated_129_calls_64_turns', {'calls': 129, 'turns': 64}),
            ('mutated_excess_turns_129', {'calls': 128, 'turns': 129}),
            (
                'mutated_retries_without_time',
                {
                    'calls': 128,
                    'turns': 64,
                    'retries_ns': 0,
                    'deliberation_ns': base_clock['deliberation_ns'] + base_clock['retries_ns'],
                },
            ),
        )
        for label, mutation in mutated_cases:
            with self.subTest(mutated_capture=label):
                mutated = base_clock | mutation
                self.assertEqual(
                    sum(mutated[phase] for phase in PHASES),
                    mutated['end_ns'] - mutated['start_ns'],
                )
                with self.assertRaisesRegex(ValueError, '^unreconciled span$'):
                    Span(**mutated)

        stand_in_cases = (
            ('stand_in_129_calls_129_turns', {'calls': 129, 'turns': 129}),
            ('stand_in_128_calls_129_turns', {'calls': 128, 'turns': 129}),
            (
                'stand_in_128_calls_1_turn_zero_retry',
                {
                    'calls': 128,
                    'turns': 1,
                    'retries_ns': 0,
                    'deliberation_ns': base_clock['deliberation_ns'] + base_clock['retries_ns'],
                },
            ),
        )
        for label, mutation in stand_in_cases:
            with self.subTest(boundary=label):
                with TemporaryDirectory(prefix='.fixture-', dir=Path(__file__).parent) as tmp:
                    root = Path(tmp)
                    journal = Journal.create(root, 'fixture')
                    host = Fixture(journal, run=1)
                    tip_before = journal.verify()
                    packet = host.prompt()
                    observed = scripted(packet, 0, faults=False)
                    attrs = base_clock | mutation
                    attrs.update(
                        occupied_ns=attrs['end_ns'] - attrs['start_ns'],
                        retry_calls=attrs['calls'] - attrs['turns'],
                        expired=(attrs['end_ns'] - attrs['start_ns']) >= DEADLINE_NS,
                    )
                    fake_span = SimpleNamespace(**attrs)

                    with self.assertRaisesRegex(ValueError, '^invalid observer evidence$'):
                        host.record(**(observed | {'span': fake_span}))
                    with self.assertRaises(RuntimeError):
                        host.prompt()
                    with self.assertRaises(RuntimeError):
                        host.report()

                    kinds = {record['event']['kind'] for record in journal.records()}
                    self.assertNotIn('after', kinds)
                    self.assertNotIn('grade', kinds)
                    self.assertEqual(Journal(root, 'fixture').verify(expected_tip=tip_before), tip_before)


if __name__ == '__main__':
    unittest.main()
