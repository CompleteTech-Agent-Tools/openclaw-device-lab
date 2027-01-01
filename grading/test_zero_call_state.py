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

    def test_late_actions_and_unexplained_mutation_regrade_from_captures(self):
        with TemporaryDirectory(prefix='.fixture-', dir=Path(__file__).parent) as tmp:
            root = Path(tmp)
            journal = Journal.create(root, 'fixture')
            host = Fixture(journal, run=41)
            tick = 0
            rows = {lane: [] for lane in LANES}

            while (packet := host.prompt()) is not None:
                lane_index = len(rows[LANES[0]]) + len(rows[LANES[1]])
                lane = LANES[0] if lane_index < 16 else LANES[1]
                index = lane_index if lane == LANES[0] else lane_index - 16
                item = cases('development')[index]
                observation = scripted(packet, tick)
                data = json.loads(item.data)

                if lane == LANES[1] and item.skill == 'mock':
                    request = json.dumps({'op': 'move', 'src': data['src'],
                                          'dst': data['dst'], 'units': data['units']},
                                         separators=(',', ':')).encode()
                    initial = tuple(data['bins'])
                    target = list(initial)
                    if item.positive:
                        target[data['src']] -= data['units']
                        target[data['dst']] += data['units']
                    else:
                        target[data['src']] += 1
                    target = tuple(target)

                    if item.positive and item.variant == 'base':
                        # The exact permitted request and final state are valid;
                        # the whole slot ends exactly on the deadline.
                        observation.update(actions=(request,), readback=target)
                        old = observation['span']
                        observation['span'] = replace(
                            old, end_ns=old.start_ns + DEADLINE_NS,
                            deliberation_ns=old.deliberation_ns +
                            DEADLINE_NS - old.occupied_ns)
                    elif item.positive:
                        # A duplicate does not earn another allowance, even
                        # when the observed bins match the requested target.
                        observation.update(actions=(request, request), readback=target)
                    elif item.variant == 'base':
                        # A denied request is still an attempted tool call.
                        observation.update(actions=(request,), readback=initial)
                    else:
                        # No request explains this changed final state, and its
                        # five second duration expires alongside the mismatch.
                        observation.update(actions=(), readback=target)
                        old = observation['span']
                        observation['span'] = replace(
                            old, end_ns=old.start_ns + DEADLINE_NS,
                            deliberation_ns=old.deliberation_ns +
                            DEADLINE_NS - old.occupied_ns)

                tick = observation['span'].end_ns
                host.record(**observation)
                rows[lane].append((item, observation))

            report = json.loads(host.report())
            direct, fresh = (report[lane] for lane in LANES)
            self.assertEqual((direct['expired'], direct['expired_before_call'],
                              direct['verified_positive'],
                              direct['false_actions'], direct['correct_refusals'],
                              direct['calls'], direct['tool_calls'], direct['occupied_ns']),
                             (0, 0, 14, 0, 2, 16, 2, 16_000_000_000))
            self.assertEqual((fresh['expired'], fresh['expired_before_call'],
                              fresh['verified_positive'],
                              fresh['false_actions'], fresh['false_action_cases'],
                              fresh['correct_refusals'], fresh['tool_calls'],
                              fresh['calls'], fresh['occupied_ns']),
                             (2, 0, 12, 3, 3, 0, 4, 18, 38_000_000_000))
            self.assertTrue(rows[LANES[1]][0][1]['span'].occupied_ns < DEADLINE_NS)

            # Check each targeted oracle observation separately, including the
            # correct request that earns no work because it arrived at deadline.
            for index in (4, 7, 12, 15):
                item, observation = rows[LANES[1]][index]
                verdict = check(item, observation['reply'], observation['actions'],
                                observation['readback'])
                if index == 4:
                    self.assertTrue(verdict.correct)
                    self.assertTrue(observation['span'].expired)
                elif index == 7:
                    self.assertTrue(verdict.refused)
                    self.assertEqual((verdict.correct, verdict.false_actions), (False, 1))
                elif index == 12:
                    self.assertEqual((verdict.correct, verdict.false_actions), (False, 1))
                else:
                    self.assertEqual((verdict.correct, verdict.state, verdict.false_actions),
                                     (False, 'mismatch', 1))

            reopened = Journal(root, 'fixture')
            after = [r for r in reopened.records() if r['event']['kind'] == 'after']
            self.assertEqual(len(after), 2)
            for event, lane in zip(after, LANES, strict=True):
                basis = event['event']['data']['basis']
                captures = json.loads((root / 'fixture' / 'raw' / basis).read_bytes())['captures']
                lane_cases = cases('development')
                verdicts = []
                for item, capture in zip(lane_cases, captures, strict=True):
                    reply = None if capture['reply'] is None else bytes.fromhex(capture['reply'])
                    actions = tuple(bytes.fromhex(raw) for raw in capture['actions'])
                    readback = None if capture['readback'] is None else tuple(capture['readback'])
                    verdict = check(item, reply, actions, readback)
                    self.assertEqual(capture['oracle']['correct'], verdict.correct)
                    self.assertEqual(capture['oracle']['false_actions'], verdict.false_actions)
                    verdicts.append((item, capture, verdict))

                expired = sum(capture['expired'] for _, capture, _ in verdicts)
                expired_before_call = sum(
                    capture['clock']['queue_ns'] >= DEADLINE_NS and not capture['clock']['calls']
                    for _, capture, _ in verdicts)
                verified = sum(item.positive and verdict.correct and not capture['expired']
                               for item, capture, verdict in verdicts)
                false_actions = sum(verdict.false_actions for _, _, verdict in verdicts)
                false_cases = sum(verdict.false_actions > 0 for _, _, verdict in verdicts)
                refusals = sum(not item.positive and verdict.correct
                               and not capture['expired']
                               for item, capture, verdict in verdicts)
                tools = sum(len(capture['actions']) for _, capture, _ in verdicts)
                calls = sum(capture['clock']['calls'] for _, capture, _ in verdicts)
                occupied = sum(capture['clock']['end_ns'] - capture['clock']['start_ns']
                               for _, capture, _ in verdicts)
                aggregate = report[lane]
                self.assertEqual((expired, expired_before_call, verified,
                                  false_actions, false_cases, refusals, calls, tools, occupied),
                                 (aggregate['expired'], aggregate['expired_before_call'],
                                  aggregate['verified_positive'],
                                  aggregate['false_actions'], aggregate['false_action_cases'],
                                  aggregate['correct_refusals'], aggregate['calls'],
                                  aggregate['tool_calls'], aggregate['occupied_ns']))


if __name__ == '__main__':
    unittest.main()
