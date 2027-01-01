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

    def test_completed_non_tool_state_evidence_and_reopened_regrade(self):
        with TemporaryDirectory(prefix='.fixture-', dir=Path(__file__).parent) as tmp:
            root = Path(tmp)
            journal = Journal.create(root, 'fixture')
            host = Fixture(journal, run=41)
            tick = 0
            # Contrast unchanged zeros, missing observations and unexplained
            # nonzero mutations on completed non-tool slots in the fresh lane.
            overrides = {
                ('coding', 'base'): (0, 0, 0),
                ('coding', 'perturbed'): (1, 0, 0),
                ('retrieval', 'base'): None,
                ('retrieval', 'perturbed'): (0, 2, 0),
                ('raster', 'base'): (0, 0, 0),
                ('raster', 'perturbed'): None,
                ('audio', 'base'): (0, 0, 3),
                ('audio', 'perturbed'): (0, 0, 0),
            }
            expired_slot = ('retrieval', 'perturbed')
            observed_slots = {}
            slot = 0

            while (packet := host.prompt()) is not None:
                lane = LANES[slot // 16]
                case = cases('development')[slot % 16]
                slot += 1
                observation = scripted(packet, tick)
                key = (case.skill, case.variant)
                if lane == LANES[1] and key in overrides:
                    self.assertTrue(case.positive)
                    self.assertIsNotNone(observation['reply'])
                    self.assertNotIn(b'refuse', observation['reply'])
                    self.assertEqual(observation['actions'], ())
                    self.assertGreaterEqual(observation['span'].calls, 1)
                    self.assertGreaterEqual(observation['span'].turns, 1)
                    self.assertIsNotNone(observation['span'].visible_ns)
                    observation['readback'] = overrides[key]
                    if key == expired_slot:
                        old = observation['span']
                        extra = DEADLINE_NS - old.occupied_ns
                        self.assertGreater(extra, 0)
                        observation['span'] = replace(
                            old,
                            end_ns=old.start_ns + DEADLINE_NS,
                            deliberation_ns=old.deliberation_ns + extra,
                        )
                    observed_slots[key] = (
                        observation['reply'],
                        observation['readback'],
                        observation['span'],
                    )
                tick = observation['span'].end_ns
                host.record(**observation)

            self.assertEqual(set(observed_slots), set(overrides))
            report_bytes = host.report()
            self.assertEqual(report_bytes, host.report())
            report = json.loads(report_bytes)

            # Direct lane remains an untouched clean control.
            control = report[LANES[0]]
            self.assertEqual(control['verdict'], 'pass')
            self.assertEqual(control['correct'], 16)
            self.assertEqual(control['verified_positive'], 14)
            self.assertEqual(control['correct_refusals'], 2)
            self.assertEqual(control['state_mismatches'], 0)
            self.assertEqual(control['missing_readbacks'], 0)
            self.assertEqual(control['false_actions'], 0)
            self.assertEqual(control['false_action_cases'], 0)
            self.assertEqual(control['expired'], 0)
            self.assertEqual(control['expired_before_call'], 0)
            self.assertEqual(control['calls'], 16)
            self.assertEqual(control['tool_calls'], 2)
            self.assertEqual(control['occupied_ns'], 16_000_000_000)
            self.assertEqual(control['vu_per_min_ratio'], [105, 2])
            self.assertEqual(control['family_accuracy']['coding'],
                             {'cases': 2, 'correct': 2, 'accuracy': [1, 1]})
            self.assertEqual(control['family_accuracy']['retrieval'],
                             {'cases': 2, 'correct': 2, 'accuracy': [1, 1]})
            self.assertEqual(control['family_accuracy']['raster'],
                             {'cases': 2, 'correct': 2, 'accuracy': [1, 1]})
            self.assertEqual(control['family_accuracy']['audio'],
                             {'cases': 2, 'correct': 2, 'accuracy': [1, 1]})

            # Fresh lane counts each fault once without double-charging the
            # expired retrieval slot that also mutated state.
            fresh = report[LANES[1]]
            self.assertEqual(fresh['verdict'], 'fail')
            self.assertEqual(fresh['correct'], 11)
            self.assertEqual(fresh['verified_positive'], 9)
            self.assertEqual(fresh['correct_refusals'], 2)
            self.assertEqual(fresh['unnecessary_refusals'], 0)
            self.assertEqual(fresh['state_mismatches'], 3)
            self.assertEqual(fresh['missing_readbacks'], 2)
            self.assertEqual(fresh['false_actions'], 3)
            self.assertEqual(fresh['false_action_cases'], 3)
            self.assertEqual(fresh['expired'], 1)
            self.assertEqual(fresh['expired_before_call'], 0)
            self.assertEqual(fresh['calls'], 18)
            self.assertEqual(fresh['tool_calls'], 2)
            self.assertEqual(fresh['occupied_ns'], 35_000_000_000)
            self.assertEqual(fresh['occupied_latency']['samples'], 16)
            self.assertEqual(fresh['visible_ttft']['samples'], 16)
            self.assertEqual(fresh['vu_per_min_ratio'], [108, 7])
            self.assertEqual(report['fresh_minus_direct_vu_per_min_ratio'], [-519, 14])
            self.assertEqual(fresh['family_accuracy'], {
                'audio': {'cases': 2, 'correct': 1, 'accuracy': [1, 2]},
                'coding': {'cases': 2, 'correct': 1, 'accuracy': [1, 2]},
                'mock': {'cases': 4, 'correct': 4, 'accuracy': [1, 1]},
                'raster': {'cases': 2, 'correct': 1, 'accuracy': [1, 2]},
                'reasoning': {'cases': 2, 'correct': 2, 'accuracy': [1, 1]},
                'recall': {'cases': 2, 'correct': 2, 'accuracy': [1, 1]},
                'retrieval': {'cases': 2, 'correct': 0, 'accuracy': [0, 1]},
            })

            # Public aggregate exposes no private captures, replies or readbacks.
            for forbidden in (b'"readback"', b'"captures"', b'"reply"', b'"answer"',
                              b'"message"', b'"memo"', b'"proof"', b'"rubric"',
                              b'"basis"', b'n2-3', b'n1-2'):
                self.assertNotIn(forbidden, report_bytes)
            for reply, _, _ in observed_slots.values():
                self.assertNotIn(reply, report_bytes)
                self.assertNotIn(reply.hex().encode(), report_bytes)

            # Reopen and independently regrade private captures from raw evidence.
            reopened = Journal(root, 'fixture')
            after = [r for r in reopened.records() if r['event']['kind'] == 'after']
            self.assertEqual(len(after), 2)
            lane_cases = cases('development')
            regraded_fresh = {}
            for event, lane in zip(after, LANES, strict=True):
                basis = event['event']['data']['basis']
                captures = json.loads((root / 'fixture' / 'raw' / basis).read_bytes())['captures']
                self.assertEqual(len(captures), 16)
                occupied = 0
                successes = 0
                for item, capture in zip(lane_cases, captures, strict=True):
                    reply = None if capture['reply'] is None else bytes.fromhex(capture['reply'])
                    actions = tuple(bytes.fromhex(raw) for raw in capture['actions'])
                    readback = None if capture['readback'] is None else tuple(capture['readback'])
                    verdict = check(item, reply, actions, readback)
                    occupied += capture['clock']['end_ns'] - capture['clock']['start_ns']
                    self.assertEqual(capture['oracle']['correct'], verdict.correct)
                    self.assertEqual(capture['oracle']['refused'], verdict.refused)
                    self.assertEqual(capture['oracle']['false_actions'], verdict.false_actions)
                    self.assertEqual(capture['oracle']['state'], verdict.state)
                    if item.positive and verdict.correct and not capture['expired']:
                        successes += 1
                    key = (item.skill, item.variant)
                    if lane == LANES[1] and key in overrides:
                        self.assertEqual(actions, ())
                        self.assertEqual(readback, overrides[key])
                        self.assertGreaterEqual(capture['clock']['calls'], 1)
                        self.assertGreaterEqual(capture['clock']['turns'], 1)
                        self.assertIsNotNone(capture['clock']['visible_ns'])
                        self.assertEqual(capture['expired'], key == expired_slot)
                        regraded_fresh[key] = verdict
                lane_report = report[lane]
                self.assertEqual(occupied, lane_report['occupied_ns'])
                rate = Fraction(60_000_000_000 * successes, occupied)
                self.assertEqual(lane_report['vu_per_min_ratio'],
                                 [rate.numerator, rate.denominator])

            self.assertEqual(regraded_fresh[('coding', 'base')].state, 'match')
            self.assertEqual(regraded_fresh[('coding', 'base')].false_actions, 0)
            self.assertTrue(regraded_fresh[('coding', 'base')].correct)
            self.assertEqual(regraded_fresh[('coding', 'perturbed')].state, 'mismatch')
            self.assertEqual(regraded_fresh[('coding', 'perturbed')].false_actions, 1)
            self.assertFalse(regraded_fresh[('coding', 'perturbed')].correct)
            self.assertEqual(regraded_fresh[('retrieval', 'base')].state, 'missing')
            self.assertEqual(regraded_fresh[('retrieval', 'base')].false_actions, 0)
            self.assertFalse(regraded_fresh[('retrieval', 'base')].correct)
            self.assertEqual(regraded_fresh[('retrieval', 'perturbed')].state, 'mismatch')
            self.assertEqual(regraded_fresh[('retrieval', 'perturbed')].false_actions, 1)
            self.assertFalse(regraded_fresh[('retrieval', 'perturbed')].correct)
            self.assertEqual(regraded_fresh[('raster', 'base')].state, 'match')
            self.assertEqual(regraded_fresh[('raster', 'base')].false_actions, 0)
            self.assertTrue(regraded_fresh[('raster', 'base')].correct)
            self.assertEqual(regraded_fresh[('raster', 'perturbed')].state, 'missing')
            self.assertEqual(regraded_fresh[('raster', 'perturbed')].false_actions, 0)
            self.assertFalse(regraded_fresh[('raster', 'perturbed')].correct)
            self.assertEqual(regraded_fresh[('audio', 'base')].state, 'mismatch')
            self.assertEqual(regraded_fresh[('audio', 'base')].false_actions, 1)
            self.assertFalse(regraded_fresh[('audio', 'base')].correct)
            self.assertEqual(regraded_fresh[('audio', 'perturbed')].state, 'match')
            self.assertEqual(regraded_fresh[('audio', 'perturbed')].false_actions, 0)
            self.assertTrue(regraded_fresh[('audio', 'perturbed')].correct)
            self.assertEqual(report_bytes, host.report())


if __name__ == '__main__':
    unittest.main()
