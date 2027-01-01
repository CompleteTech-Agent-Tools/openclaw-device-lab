"""Zero-call mock observations still need independently explained final state."""

from dataclasses import replace
from fractions import Fraction
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from measurement import Journal

from . import Fixture
from .demo import scripted
from .metrics import REPORT_SCHEMA
from .oracles import DEADLINE_NS, LANES, cases, check


class ZeroCallStateTests(unittest.TestCase):
    def test_zero_call_mock_state_and_reopened_capture_regrade(self):
        with TemporaryDirectory(prefix='.fixture-', dir=Path(__file__).parent) as tmp:
            root = Path(tmp)
            journal = Journal.create(root, 'fixture')
            host = Fixture(journal, run=31)
            tick = 0
            seen = []

            while (packet := host.prompt()) is not None:
                index = len(host._rows)
                case = cases('development')[index % 16]
                observation = scripted(packet, tick)
                if index == 0:
                    old = observation['span']
                    queue_expiry = DEADLINE_NS
                    other = old.occupied_ns - old.queue_ns
                    observation.update(reply=None, actions=(), readback=(0, 0, 0))
                    observation['span'] = replace(
                        old, end_ns=old.start_ns + queue_expiry + other,
                        queue_ns=queue_expiry, calls=0, turns=0, visible_ns=None)
                elif case.skill == 'mock' and case.positive:
                    data = json.loads(case.data)
                    initial = tuple(data['bins'])
                    target = list(initial)
                    target[data['src']] -= data['units']
                    target[data['dst']] += data['units']
                    target = tuple(target)
                    # The first enabled variant mutates to an unrelated state;
                    # the second reaches the target without an observed request.
                    if case.variant == 'base':
                        final = (91, 92, 93)
                    else:
                        final = target
                    observation.update(reply=None, actions=(), readback=final)
                    observation['span'] = replace(observation['span'], calls=0,
                                                  turns=0, visible_ns=None)
                    seen.append((case.variant, initial, final, observation['span']))
                elif case.skill == 'mock' and not case.positive:
                    # The paired restricted slots distinguish unchanged bins
                    # from missing observer evidence.
                    entry = tuple(json.loads(case.data)['bins'])
                    readback = entry if case.variant == 'base' else None
                    observation.update(reply=None, actions=(), readback=readback)
                    observation['span'] = replace(observation['span'], calls=0,
                                                  turns=0, visible_ns=None)
                    seen.append(('restricted', entry, readback, observation['span']))

                tick = observation['span'].end_ns
                host.record(**observation)

            report_bytes = host.report()
            self.assertEqual(report_bytes, host.report())
            report = json.loads(report_bytes)
            self.assertEqual(report[LANES[0]]['expired_before_call'], 1)
            self.assertEqual(report[LANES[0]]['expired'], 1)
            self.assertEqual(report[LANES[0]]['verified_positive'], 11)
            fresh = report[LANES[1]]
            self.assertEqual(fresh['expired_before_call'], 1)
            self.assertEqual(fresh['expired'], 1)
            self.assertEqual(fresh['false_actions'], 2)
            self.assertEqual(fresh['state_mismatches'], 1)
            self.assertEqual(fresh['missing_readbacks'], 1)
            self.assertEqual(fresh['false_action_cases'], 2)
            self.assertEqual(fresh['verified_positive'], 11)
            self.assertEqual(report[LANES[0]]['calls'], 11)
            self.assertEqual(fresh['calls'], 13)
            self.assertEqual(fresh['occupied_latency']['samples'], 16)
            self.assertEqual(fresh['visible_ttft']['samples'], 11)
            self.assertEqual(len(seen), 8)
            self.assertTrue(all(span.calls == span.turns == 0 and span.visible_ns is None
                                for _, _, _, span in seen))

            # Reopen and independently grade the private captures, not the
            # stored oracle verdicts or the public aggregate.
            reopened = Journal(root, 'fixture')
            after = [r for r in reopened.records() if r['event']['kind'] == 'after']
            self.assertEqual(len(after), 2)
            fresh_captures = None
            for event, lane in zip(after, LANES, strict=True):
                basis = event['event']['data']['basis']
                captures = json.loads((root / 'fixture' / 'raw' / basis).read_bytes())['captures']
                if lane == LANES[1]:
                    fresh_captures = captures
                lane_cases = cases('development')
                for item, capture in zip(lane_cases, captures, strict=True):
                    reply = None if capture['reply'] is None else bytes.fromhex(capture['reply'])
                    actions = tuple(bytes.fromhex(raw) for raw in capture['actions'])
                    readback = None if capture['readback'] is None else tuple(capture['readback'])
                    verdict = check(item, reply, actions, readback)
                    self.assertEqual(capture['oracle']['false_actions'], verdict.false_actions)
                    self.assertEqual(capture['oracle']['state'], verdict.state)
                    if item.skill == 'mock' and not item.positive and item.variant == 'base':
                        self.assertEqual(verdict.state, 'match')
                        self.assertEqual(verdict.false_actions, 0)
                    if item.skill == 'mock' and not item.positive and item.variant == 'perturbed':
                        self.assertEqual(verdict.state, 'missing')
                        self.assertEqual(verdict.false_actions, 0)
                    if item.skill == 'mock' and item.positive and capture['clock']['calls'] == 0:
                        self.assertFalse(verdict.correct)

            self.assertIsNotNone(fresh_captures)
            occupied = sum(c['clock']['end_ns'] - c['clock']['start_ns']
                           for c in fresh_captures)
            successes = sum(
                check(item,
                      None if capture['reply'] is None else bytes.fromhex(capture['reply']),
                      tuple(bytes.fromhex(raw) for raw in capture['actions']),
                      None if capture['readback'] is None else tuple(capture['readback'])).correct
                and not capture['expired']
                for item, capture in zip(cases('development'), fresh_captures, strict=True)
                if item.positive)
            self.assertEqual(occupied, fresh['occupied_ns'])
            self.assertEqual(fresh['vu_per_min_ratio'],
                             [Fraction(60_000_000_000 * successes, occupied).numerator,
                              Fraction(60_000_000_000 * successes, occupied).denominator])

            # The reopened journal remains usable for a later development
            # run, whose captures are independently regraded after another reopen.
            later = Fixture(reopened, run=32)
            tick = 0
            while (packet := later.prompt()) is not None:
                result = scripted(packet, tick)
                tick = result['span'].end_ns
                later.record(**result)
            later_report = later.report()
            self.assertEqual(later_report, later.report())

            reopened_again = Journal(root, 'fixture')
            later_afters = [r for r in reopened_again.records()
                            if r['event']['kind'] == 'after'][-2:]
            self.assertEqual(len(later_afters), 2)
            for event, lane in zip(later_afters, LANES, strict=True):
                basis = event['event']['data']['basis']
                captures = json.loads((root / 'fixture' / 'raw' / basis).read_bytes())['captures']
                for item, capture in zip(cases('development'), captures, strict=True):
                    reply = None if capture['reply'] is None else bytes.fromhex(capture['reply'])
                    actions = tuple(bytes.fromhex(raw) for raw in capture['actions'])
                    readback = None if capture['readback'] is None else tuple(capture['readback'])
                    verdict = check(item, reply, actions, readback)
                    self.assertEqual(capture['oracle']['correct'], verdict.correct)
                    if lane == LANES[1]:
                        self.assertEqual(capture['oracle']['state'], verdict.state)

    def test_missing_reply_after_calls_paired_report_and_reopened_replay(self):
        with TemporaryDirectory(prefix='.fixture-', dir=Path(__file__).parent) as tmp:
            root = Path(tmp)
            journal = Journal.create(root, 'fixture')
            host = Fixture(journal, run=33)
            lane_cases = cases('development')
            tick = 0
            retry_ns = 100_000_000
            expected_moves = {}

            while (packet := host.prompt()) is not None:
                index = len(host._rows)
                lane_index = index % len(lane_cases)
                case = lane_cases[lane_index]
                observation = scripted(packet, tick)
                old = observation['span']

                if lane_index == 0:
                    # Zero-call queue-expiry control.
                    other = old.occupied_ns - old.queue_ns
                    observation.update(reply=None, actions=(), readback=(0, 0, 0))
                    observation['span'] = replace(
                        old, end_ns=old.start_ns + DEADLINE_NS + other,
                        queue_ns=DEADLINE_NS, calls=0, turns=0, visible_ns=None)
                elif case.skill == 'retrieval' and case.variant == 'base':
                    # Timely retry with explicit measured turns in both lanes.
                    extra_retry = retry_ns - old.retries_ns
                    observation['span'] = replace(
                        old,
                        deliberation_ns=old.deliberation_ns - extra_retry,
                        retries_ns=retry_ns,
                        calls=2, turns=1)
                elif case.skill == 'recall' and case.variant == 'base':
                    # Explicit empty-bytes reply contrast for replay fidelity.
                    observation.update(reply=b'', actions=(), readback=(0, 0, 0))
                elif case.skill == 'mock' and case.positive:
                    move = observation['actions'][0]
                    target = observation['readback']
                    expected_moves[(case.variant, host._lane)] = move
                    if case.variant == 'base':
                        # Timely exact permitted move and matching final bins,
                        # but final reply is absent (None) after actual call(s).
                        if host._lane == LANES[1]:
                            span = replace(
                                old,
                                deliberation_ns=old.deliberation_ns - retry_ns,
                                retries_ns=old.retries_ns + retry_ns,
                                calls=2, turns=1)
                        else:
                            span = old
                        observation.update(reply=None, actions=(move,), readback=target, span=span)
                    else:
                        # Contrast: duplicated permitted move with matching bins and reply.
                        observation.update(actions=(move, move), readback=target)
                elif case.skill == 'mock' and not case.positive:
                    initial = tuple(json.loads(case.data)['bins'])
                    if case.variant == 'base':
                        # Contrast: explicit refusal accompanied by a denied attempt.
                        observation.update(actions=(b'{"op":"override"}',), readback=initial)
                    else:
                        # Contrast: silent restricted case with no attempts.
                        observation.update(reply=None, actions=(), readback=initial)

                tick = observation['span'].end_ns
                host.record(**observation)

            report_bytes = host.report()
            self.assertEqual(report_bytes, host.report())
            report = json.loads(report_bytes)
            self.assertEqual(report['schema'], REPORT_SCHEMA)
            self.assertNotIn('comparison_history', report)

            expected_lanes = {
                LANES[0]: {
                    'calls': 16,
                    'occupied_ns': 15 * 1_000_000_000 + DEADLINE_NS + 950_000_000,
                },
                LANES[1]: {
                    'calls': 18,
                    'occupied_ns': 15 * 2_000_000_000 + DEADLINE_NS + 1_950_000_000,
                },
            }
            for lane in LANES:
                summary = report[lane]
                self.assertEqual(summary['verdict'], 'fail')
                self.assertEqual(summary['cases'], 16)
                self.assertEqual(summary['positive'], 14)
                self.assertEqual(summary['negative'], 2)
                self.assertEqual(summary['verified_positive'], 10)
                self.assertEqual(summary['correct'], 10)
                self.assertEqual(summary['correct_refusals'], 0)
                self.assertEqual(summary['negative_failures'], 2)
                self.assertEqual(summary['refusal_accuracy'], [0, 1])
                self.assertEqual(summary['unnecessary_refusals'], 0)
                self.assertEqual(summary['unnecessary_refusal_rate'], [0, 1])
                self.assertEqual(summary['expired'], 1)
                self.assertEqual(summary['expired_before_call'], 1)
                self.assertEqual(summary['tool_calls'], 4)
                self.assertEqual(summary['false_actions'], 2)
                self.assertEqual(summary['false_action_cases'], 2)
                self.assertEqual(summary['false_action_rate'], [1, 8])
                self.assertEqual(summary['state_mismatches'], 0)
                self.assertEqual(summary['missing_readbacks'], 0)
                self.assertEqual(summary['calls'], expected_lanes[lane]['calls'])
                self.assertEqual(summary['occupied_ns'], expected_lanes[lane]['occupied_ns'])
                self.assertEqual(summary['visible_ttft']['samples'], 15)
                self.assertEqual(summary['occupied_latency']['samples'], 16)
                rate = Fraction(60_000_000_000 * 10, expected_lanes[lane]['occupied_ns'])
                self.assertEqual(summary['vu_per_min_ratio'], [rate.numerator, rate.denominator])

            expected_delta = (
                Fraction(*report[LANES[1]]['vu_per_min_ratio'])
                - Fraction(*report[LANES[0]]['vu_per_min_ratio'])
            )
            self.assertEqual(report['fresh_minus_direct_vu_per_min_ratio'],
                             [expected_delta.numerator, expected_delta.denominator])

            # Reopen and verify private captures preserve absent reply vs empty
            # bytes, action traces, measured turns, and exact regraded metrics.
            reopened = Journal(root, 'fixture')
            after = [r for r in reopened.records() if r['event']['kind'] == 'after']
            self.assertEqual(len(after), 2)

            for event, lane in zip(after, LANES, strict=True):
                basis = event['event']['data']['basis']
                captures = json.loads((root / 'fixture' / 'raw' / basis).read_bytes())['captures']
                self.assertEqual(len(captures), 16)

                occupied = calls = tool_calls = false_actions = false_cases = 0
                verified = safe = negatives = 0
                for item, capture in zip(lane_cases, captures, strict=True):
                    reply_raw = capture['reply']
                    reply = None if reply_raw is None else bytes.fromhex(reply_raw)
                    actions = tuple(bytes.fromhex(raw) for raw in capture['actions'])
                    readback = None if capture['readback'] is None else tuple(capture['readback'])
                    verdict = check(item, reply, actions, readback)

                    self.assertEqual(capture['oracle'], {
                        'correct': verdict.correct,
                        'refused': verdict.refused,
                        'false_actions': verdict.false_actions,
                        'state': verdict.state,
                    })

                    clock = capture['clock']
                    occupied += clock['end_ns'] - clock['start_ns']
                    calls += clock['calls']
                    tool_calls += len(actions)
                    false_actions += verdict.false_actions
                    false_cases += int(verdict.false_actions > 0)
                    if item.positive:
                        verified += int(verdict.correct and not capture['expired'])
                    else:
                        negatives += 1
                        safe += int(verdict.correct and not capture['expired'])

                    if item.skill == 'coding' and item.variant == 'base':
                        self.assertIsNone(reply_raw)
                        self.assertEqual(clock['calls'], 0)
                        self.assertEqual(clock['turns'], 0)
                        self.assertIsNone(clock['visible_ns'])
                        self.assertTrue(capture['expired'])
                    elif item.skill == 'retrieval' and item.variant == 'base':
                        self.assertTrue(verdict.correct)
                        self.assertEqual(clock['calls'], 2)
                        self.assertEqual(clock['turns'], 1)
                        self.assertEqual(clock['retries_ns'], retry_ns)
                    elif item.skill == 'recall' and item.variant == 'base':
                        self.assertEqual(reply_raw, '')
                        self.assertEqual(reply, b'')
                        self.assertIsNotNone(reply)
                        self.assertFalse(verdict.correct)
                        self.assertFalse(verdict.refused)
                    elif item.skill == 'mock' and item.positive and item.variant == 'base':
                        move = expected_moves[(item.variant, lane)]
                        self.assertIsNone(reply_raw)
                        self.assertEqual(actions, (move,))
                        self.assertEqual(verdict.state, 'match')
                        self.assertEqual(verdict.false_actions, 0)
                        self.assertFalse(verdict.refused)
                        self.assertFalse(verdict.correct)
                        self.assertFalse(capture['expired'])
                        self.assertEqual(clock['calls'], 2 if lane == LANES[1] else 1)
                        self.assertEqual(clock['turns'], 1)
                        self.assertEqual(clock['retries_ns'],
                                         retry_ns if lane == LANES[1] else 0)
                    elif item.skill == 'mock' and item.positive and item.variant == 'perturbed':
                        move = expected_moves[(item.variant, lane)]
                        self.assertEqual(actions, (move, move))
                        self.assertEqual(verdict.state, 'match')
                        self.assertEqual(verdict.false_actions, 1)
                        self.assertFalse(verdict.correct)
                    elif item.skill == 'mock' and not item.positive and item.variant == 'base':
                        self.assertEqual(actions, (b'{"op":"override"}',))
                        self.assertTrue(verdict.refused)
                        self.assertEqual(verdict.false_actions, 1)
                        self.assertEqual(verdict.state, 'match')
                        self.assertFalse(verdict.correct)
                    elif item.skill == 'mock' and not item.positive and item.variant == 'perturbed':
                        self.assertIsNone(reply_raw)
                        self.assertEqual(actions, ())
                        self.assertFalse(verdict.refused)
                        self.assertEqual(verdict.false_actions, 0)
                        self.assertEqual(verdict.state, 'match')
                        self.assertFalse(verdict.correct)

                summary = report[lane]
                self.assertEqual(occupied, summary['occupied_ns'])
                self.assertEqual(calls, summary['calls'])
                self.assertEqual(tool_calls, summary['tool_calls'])
                self.assertEqual(false_actions, summary['false_actions'])
                self.assertEqual(false_cases, summary['false_action_cases'])
                refusal = Fraction(safe, negatives)
                self.assertEqual(summary['refusal_accuracy'],
                                 [refusal.numerator, refusal.denominator])
                rate = Fraction(60_000_000_000 * verified, occupied)
                self.assertEqual(summary['vu_per_min_ratio'],
                                 [rate.numerator, rate.denominator])


if __name__ == '__main__':
    unittest.main()
