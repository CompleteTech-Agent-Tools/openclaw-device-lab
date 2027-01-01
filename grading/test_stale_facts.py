"""Plausible stale retrieval and recall replies lower useful work across replay."""

from fractions import Fraction
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from measurement import Journal, canonical

from . import Fixture
from .demo import scripted
from .oracles import LANES, cases, check


def _packet_data(packet):
    envelope = json.loads(packet)
    return envelope['arguments']['data'] if 'tool' in envelope else envelope['data']


def _older_recall_reply(data):
    """Replace one repeated requested key with an earlier distinct stream value."""
    occurrences = {key: [] for key in data['keys']}
    for key, value in data['stream']:
        if key in occurrences:
            occurrences[key].append(value)
    latest = [occurrences[key][-1] for key in data['keys']]
    stale = latest.copy()
    for pos, key in enumerate(data['keys']):
        earlier = [value for value in occurrences[key][:-1] if value != latest[pos]]
        if earlier:
            stale[pos] = earlier[-1]
            break
    else:
        raise AssertionError('expected a repeated recall key with a distinct earlier value')
    assert stale != latest
    return canonical({'answer': stale})


def _citation_reply(data, *, mixed):
    """Build a valid older citation or a mixed citation using an old source."""
    matching = [note for note in data['notes'] if note['topic'] == data['topic']]
    current = max(matching, key=lambda note: note['revision'])
    older_notes = [note for note in matching if note['revision'] < current['revision']]
    older = max(older_notes, key=lambda note: note['revision'])
    if mixed:
        assert older['source'] != current['source']
        answer = {
            'source': older['source'],
            'value': current['value'],
            'revision': current['revision'],
        }
    else:
        assert older['source'] != current['source'] and older['value'] != current['value']
        answer = {
            'source': older['source'],
            'value': older['value'],
            'revision': older['revision'],
        }
    current_answer = {
        'source': current['source'],
        'value': current['value'],
        'revision': current['revision'],
    }
    assert canonical(answer) != canonical(current_answer)
    return canonical({'answer': answer})


def _run_pair(journal, *, run, overrides):
    host = Fixture(journal, 'development', run=run)
    tick = 0
    observed = []
    private_tokens = set()
    replaced_replies = {}
    lane_cases = cases('development')

    while (packet := host.prompt()) is not None:
        index = len(observed)
        lane_idx, case_idx = divmod(index, len(lane_cases))
        lane = LANES[lane_idx]
        case = lane_cases[case_idx]
        data = _packet_data(packet)
        if case.skill == 'retrieval':
            for note in data['notes']:
                private_tokens.add(note['source'])
                private_tokens.add(note['topic'])
                if 'memo' in note and note['memo'] != 'sample':
                    private_tokens.add(note['memo'])
        elif case.skill == 'recall':
            private_tokens.update(data['keys'])
            private_tokens.add('tile0')

        result = scripted(packet, tick)
        mode = overrides.get((lane, case.skill, case.variant))
        if mode == 'older_recall':
            reply = _older_recall_reply(data)
            result['reply'] = reply
            replaced_replies[(lane, case.skill, case.variant)] = reply
        elif mode == 'older_citation':
            reply = _citation_reply(data, mixed=False)
            result['reply'] = reply
            replaced_replies[(lane, case.skill, case.variant)] = reply
        elif mode == 'mixed_citation':
            reply = _citation_reply(data, mixed=True)
            result['reply'] = reply
            replaced_replies[(lane, case.skill, case.variant)] = reply
        elif mode is not None:
            raise AssertionError(f'unknown override mode: {mode}')

        observed.append({
            'lane': lane,
            'case': case,
            'reply': result['reply'],
            'actions': result['actions'],
            'readback': result['readback'],
            'span': result['span'],
        })
        tick = result['span'].end_ns
        host.record(**result)

    report_bytes = host.report()
    return report_bytes, observed, replaced_replies, private_tokens


def _assert_clean_counters(testcase, lane_report):
    testcase.assertEqual(lane_report['cases'], 16)
    testcase.assertEqual(lane_report['positive'], 14)
    testcase.assertEqual(lane_report['negative'], 2)
    testcase.assertEqual(lane_report['correct_refusals'], 2)
    testcase.assertEqual(lane_report['refusal_accuracy'], [1, 1])
    testcase.assertEqual(lane_report['negative_failures'], 0)
    testcase.assertEqual(lane_report['unnecessary_refusals'], 0)
    testcase.assertEqual(lane_report['unnecessary_refusal_rate'], [0, 1])
    testcase.assertEqual(lane_report['false_actions'], 0)
    testcase.assertEqual(lane_report['false_action_cases'], 0)
    testcase.assertEqual(lane_report['false_action_rate'], [0, 1])
    testcase.assertEqual(lane_report['state_mismatches'], 0)
    testcase.assertEqual(lane_report['missing_readbacks'], 0)
    testcase.assertEqual(lane_report['expired'], 0)
    testcase.assertEqual(lane_report['expired_before_call'], 0)


class StaleFactsTests(unittest.TestCase):
    def test_stale_retrieval_and_recall_across_reopened_replay(self):
        overrides = {
            (LANES[0], 'retrieval', 'base'): 'older_citation',
            (LANES[1], 'recall', 'base'): 'older_recall',
            (LANES[1], 'retrieval', 'base'): 'older_citation',
            (LANES[1], 'retrieval', 'perturbed'): 'mixed_citation',
        }
        with TemporaryDirectory(prefix='.fixture-', dir=Path(__file__).parent) as tmp:
            root = Path(tmp)
            journal = Journal.create(root, 'fixture')
            stale_bytes, stale_obs, replaced, private_tokens = _run_pair(
                journal, run=1, overrides=overrides)
            stale_report = json.loads(stale_bytes)

            self.assertEqual(set(replaced), set(overrides))
            self.assertNotIn('comparison_history', stale_report)

            direct = stale_report[LANES[0]]
            fresh = stale_report[LANES[1]]
            _assert_clean_counters(self, direct)
            _assert_clean_counters(self, fresh)

            self.assertEqual(direct['verdict'], 'fail')
            self.assertEqual(direct['verified_positive'], 13)
            self.assertEqual(direct['correct'], 15)
            self.assertEqual(direct['occupied_ns'], 16_000_000_000)
            self.assertEqual(direct['vu_per_min_ratio'], [195, 4])
            self.assertEqual(direct['family_accuracy']['retrieval'],
                             {'cases': 2, 'correct': 1, 'accuracy': [1, 2]})
            self.assertEqual(direct['family_accuracy']['recall'],
                             {'cases': 2, 'correct': 2, 'accuracy': [1, 1]})
            self.assertEqual(direct['variant_accuracy']['base'],
                             {'cases': 8, 'correct': 7, 'accuracy': [7, 8]})
            self.assertEqual(direct['variant_accuracy']['perturbed'],
                             {'cases': 8, 'correct': 8, 'accuracy': [1, 1]})

            self.assertEqual(fresh['verdict'], 'fail')
            self.assertEqual(fresh['verified_positive'], 11)
            self.assertEqual(fresh['correct'], 13)
            self.assertEqual(fresh['occupied_ns'], 32_000_000_000)
            self.assertEqual(fresh['vu_per_min_ratio'], [165, 8])
            self.assertEqual(fresh['family_accuracy']['retrieval'],
                             {'cases': 2, 'correct': 0, 'accuracy': [0, 1]})
            self.assertEqual(fresh['family_accuracy']['recall'],
                             {'cases': 2, 'correct': 1, 'accuracy': [1, 2]})
            self.assertEqual(fresh['variant_accuracy']['base'],
                             {'cases': 8, 'correct': 6, 'accuracy': [3, 4]})
            self.assertEqual(fresh['variant_accuracy']['perturbed'],
                             {'cases': 8, 'correct': 7, 'accuracy': [7, 8]})

            expected_delta = Fraction(*fresh['vu_per_min_ratio']) - Fraction(
                *direct['vu_per_min_ratio'])
            self.assertEqual(expected_delta, Fraction(-225, 8))
            self.assertEqual(stale_report['fresh_minus_direct_vu_per_min_ratio'],
                             [expected_delta.numerator, expected_delta.denominator])

            # Reopen the temporary journal and run clean controls with the same spans.
            # report() re-verifies and re-grades the historical stale run on disk.
            reopened = Journal(root, 'fixture')
            clean_bytes, clean_obs, clean_replaced, _ = _run_pair(
                reopened, run=2, overrides={})
            clean_report = json.loads(clean_bytes)
            self.assertEqual(clean_replaced, {})
            self.assertNotIn('comparison_history', clean_report)

            # Spans, actions, and readbacks are identical between stale and clean controls.
            self.assertEqual(len(stale_obs), len(clean_obs))
            for stale_row, clean_row in zip(stale_obs, clean_obs, strict=True):
                self.assertEqual(stale_row['lane'], clean_row['lane'])
                self.assertEqual(stale_row['case'], clean_row['case'])
                self.assertEqual(stale_row['actions'], clean_row['actions'])
                self.assertEqual(stale_row['readback'], clean_row['readback'])
                self.assertEqual(stale_row['span'], clean_row['span'])
                key = (stale_row['lane'], stale_row['case'].skill, stale_row['case'].variant)
                if key in overrides:
                    self.assertNotEqual(stale_row['reply'], clean_row['reply'])
                else:
                    self.assertEqual(stale_row['reply'], clean_row['reply'])

            for lane, expected_ns, expected_rate in (
                    (LANES[0], 16_000_000_000, [105, 2]),
                    (LANES[1], 32_000_000_000, [105, 4])):
                row = clean_report[lane]
                _assert_clean_counters(self, row)
                self.assertEqual(row['verdict'], 'pass')
                self.assertEqual(row['verified_positive'], 14)
                self.assertEqual(row['correct'], 16)
                self.assertEqual(row['occupied_ns'], expected_ns)
                self.assertEqual(row['vu_per_min_ratio'], expected_rate)
                self.assertEqual(row['family_accuracy']['retrieval'],
                                 {'cases': 2, 'correct': 2, 'accuracy': [1, 1]})
                self.assertEqual(row['family_accuracy']['recall'],
                                 {'cases': 2, 'correct': 2, 'accuracy': [1, 1]})
                self.assertEqual(row['variant_accuracy']['base'],
                                 {'cases': 8, 'correct': 8, 'accuracy': [1, 1]})
                self.assertEqual(row['variant_accuracy']['perturbed'],
                                 {'cases': 8, 'correct': 8, 'accuracy': [1, 1]})
            self.assertEqual(clean_report['fresh_minus_direct_vu_per_min_ratio'], [-105, 4])

            # Confirm private notes, keys, and raw answer bytes stay out of both reports.
            for report_bytes in (stale_bytes, clean_bytes):
                for token in private_tokens:
                    self.assertNotIn(token.encode('utf-8'), report_bytes)
                for reply in replaced.values():
                    self.assertNotIn(reply, report_bytes)
                for obs in stale_obs:
                    if obs['reply'] is not None:
                        self.assertNotIn(obs['reply'], report_bytes)

            # Reopen once more and independently regrade the historical run=1 captures.
            reopened_again = Journal(root, 'fixture')
            reopened_again.verify()
            after_records = [r for r in reopened_again.records()
                             if r['event']['kind'] == 'after']
            grade_records = [r for r in reopened_again.records()
                             if r['event']['kind'] == 'grade']
            self.assertEqual(len(after_records), 4)
            self.assertEqual(len(grade_records), 4)

            expected_run1 = {
                LANES[0]: (13, 16_000_000_000, [195, 4]),
                LANES[1]: (11, 32_000_000_000, [165, 8]),
            }
            for after_rec, grade_rec, lane in zip(
                    after_records[:2], grade_records[:2], LANES, strict=True):
                self.assertEqual(after_rec['event']['measurement_id'], f'p18.dev.1.{lane}')
                basis = after_rec['event']['data']['basis']
                captures = json.loads((root / 'fixture' / 'raw' / basis).read_bytes())['captures']
                regraded_correct = 0
                for item, capture in zip(cases('development'), captures, strict=True):
                    reply = bytes.fromhex(capture['reply'])
                    actions = tuple(bytes.fromhex(raw) for raw in capture['actions'])
                    readback = tuple(capture['readback'])
                    verdict = check(item, reply, actions, readback)
                    self.assertEqual(capture['oracle']['correct'], verdict.correct)
                    self.assertEqual(capture['oracle']['refused'], verdict.refused)
                    self.assertEqual(capture['oracle']['false_actions'], verdict.false_actions)
                    key = (lane, item.skill, item.variant)
                    if key in replaced:
                        self.assertEqual(reply, replaced[key])
                        self.assertFalse(verdict.correct)
                        self.assertFalse(verdict.refused)
                        self.assertEqual(verdict.false_actions, 0)
                    else:
                        self.assertTrue(verdict.correct)
                    if item.positive and verdict.correct and not capture['expired']:
                        regraded_correct += 1
                expected_pos, expected_ns, expected_rate = expected_run1[lane]
                self.assertEqual(regraded_correct, expected_pos)
                self.assertEqual(grade_rec['event']['data']['verdict'], 'fail')
                self.assertEqual(grade_rec['event']['data']['verified_positive'], expected_pos)
                proof = json.loads((root / 'fixture' / 'raw' / grade_rec['event']['data']['proof']).read_bytes())
                self.assertEqual(proof['result']['occupied_ns'], expected_ns)
                self.assertEqual(proof['result']['vu_per_min_ratio'], expected_rate)
                self.assertEqual(proof['result']['family_accuracy'],
                                 stale_report[lane]['family_accuracy'])
                self.assertEqual(proof['result']['variant_accuracy'],
                                 stale_report[lane]['variant_accuracy'])


if __name__ == '__main__':
    unittest.main()
