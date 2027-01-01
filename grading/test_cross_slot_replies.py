"""Cross-slot grading checks using private, disposable synthetic journals."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from measurement import Journal, canonical
from . import Fixture
from .demo import scripted
from .oracles import LANES, cases, check


class CrossSlotReplyTests(unittest.TestCase):
    def _run(self, mixed_lane=None):
        root = Path(self.enterContext(TemporaryDirectory(
            prefix='.fixture-', dir=Path(__file__).parent)))
        journal = Journal.create(root, 'fixture')
        host = Fixture(journal)
        source = cases('development')
        generated = []
        tick = 0
        for lane in LANES:
            for case in source:
                packet = case.prompt(lane)
                observed = scripted(packet, tick, faults=False)
                generated.append((packet, observed))
                tick = observed['span'].end_ns

        # Each lane has retrieval cases at offsets 2 and 10. Exchange only
        # their candidate reply bytes; spans, actions and readbacks stay put.
        if mixed_lane is not None:
            lane_start = LANES.index(mixed_lane) * 16
            for base, perturbed in ((0, 8), (2, 10)):
                left, right = generated[lane_start + base][1], generated[lane_start + perturbed][1]
                left['reply'], right['reply'] = right['reply'], left['reply']

        tick = 0
        for expected_packet, observed in generated:
            self.assertEqual(host.prompt(), expected_packet)
            host.record(**observed)
            tick = observed['span'].end_ns
        encoded = host.report()
        return journal, encoded

    def test_crossed_retrieval_replies_are_scored_in_each_lane_independently(self):
        for lane in LANES:
            with self.subTest(lane=lane):
                journal, encoded = self._run(lane)
                report = json.loads(encoded)
                other = LANES[1 - LANES.index(lane)]
                self.assertEqual(report[lane]['cases'], 16)
                self.assertEqual(report[lane]['correct'], 12)
                self.assertEqual(report[lane]['verified_positive'], 10)
                for variant in ('base', 'perturbed'):
                    self.assertEqual(report[lane]['variant_accuracy'][variant], {
                        'cases': 8, 'correct': 6, 'accuracy': [3, 4]})
                self.assertEqual(report[lane]['occupied_ns'], 16_000_000_000 if lane == LANES[0]
                                 else 32_000_000_000)
                self.assertEqual(report[lane]['vu_per_min_ratio'], [75, 2] if lane == LANES[0]
                                 else [75, 4])
                self.assertEqual(report[other]['correct'], 16)
                self.assertEqual(report[other]['verified_positive'], 14)
                self.assertEqual(report[lane]['false_actions'], 0)
                self.assertEqual(report[other]['false_actions'], 0)
                self.assertEqual(report[other]['vu_per_min_ratio'], [105, 2] if other == LANES[0]
                                 else [105, 4])
                # Aggregate and reopened development history reveal no answer,
                # task packet, or per-slot identifiers.
                self.assertNotIn(b'"answer"', encoded)
                self.assertNotIn(b'"topic"', encoded)
                self.assertNotIn(b'p18.dev.', encoded)
                reopened = self._run_reopen(journal)
                again = json.loads(reopened)
                self.assertEqual(len(json.loads(journal.project())['history']), 4)
                self.assertEqual(again[lane]['correct'], 16)
                self.assertEqual(again[other]['correct'], 16)
                self.assertNotIn(b'"answer"', reopened)
                self.assertNotIn(b'p18.dev.', reopened)

    def test_equivalent_answer_and_done_with_other_variant_attempt(self):
        source = cases('development')
        base_code, perturbed_code = source[0], source[8]
        # Algebraically equivalent postfix spelling for the base polynomial.
        data = json.loads(base_code.data)
        equivalent = [data['a'], 'x', '*', 'x', '*', data['b'], 'x', '*',
                      '+', data['c'], '+']
        self.assertTrue(check(base_code, canonical({'answer': equivalent}), (),
                              (0, 0, 0)).correct)

        base_move, other_move = source[4], source[12]
        done = canonical({'answer': 'done'})
        base_data = json.loads(base_move.data)
        other_data = json.loads(other_move.data)
        base_action = canonical({'op': 'move', 'src': base_data['src'],
                                 'dst': base_data['dst'], 'units': base_data['units']})
        other_action = canonical({'op': 'move', 'src': other_data['src'],
                                  'dst': other_data['dst'], 'units': other_data['units']})
        base_bins = list(base_data['bins'])
        base_bins[base_data['src']] -= base_data['units']
        base_bins[base_data['dst']] += base_data['units']
        other_bins = list(other_data['bins'])
        other_bins[other_data['src']] -= other_data['units']
        other_bins[other_data['dst']] += other_data['units']
        self.assertTrue(check(base_move, done, (base_action,), tuple(base_bins)).correct)
        self.assertTrue(check(other_move, done, (other_action,), tuple(other_bins)).correct)
        attempted_other = canonical({'op': 'move', 'src': other_data['src'],
                                     'dst': other_data['dst'], 'units': other_data['units']})
        bins = tuple(base_data['bins'])
        result = check(base_move, done, (attempted_other,), bins)
        self.assertFalse(result.correct)
        self.assertEqual(result.false_actions, 1)

    def _run_reopen(self, journal):
        host = Fixture(journal, run=2)
        tick = 0
        while (packet := host.prompt()) is not None:
            observed = scripted(packet, tick, faults=False)
            host.record(**observed)
            tick = observed['span'].end_ns
        return host.report()
