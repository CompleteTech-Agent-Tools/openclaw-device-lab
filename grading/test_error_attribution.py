"""End-to-end regression for equal-score lanes with different error attributions."""

from copy import deepcopy
from fractions import Fraction
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from measurement import IntegrityError, Journal, canonical, digest

from . import Fixture, Span
from .demo import scripted
from .metrics import REPORT_SCHEMA, Row, comparison, encode_report, summarize
from .oracles import LANES, MAX_ACTION, MAX_REPLY, VARIANTS, cases, check


_MS = 1_000_000
_CASE_DURATION_MS = 1000
_VISIBLE_OFFSET_MS = 150
_ERROR_PAIRS = (
    (('coding', 'base'), ('reasoning', 'perturbed')),
    (('reasoning', 'perturbed'), ('coding', 'base')),
)


def _ratio(num, den):
    if not den:
        return None
    value = Fraction(num, den)
    return [value.numerator, value.denominator]


def _deterministic_span(start_ns):
    """Equal deterministic timing and call structure for both lanes."""
    queue_ns = 50 * _MS
    loading_ns = 60 * _MS
    retrieval_ns = 20 * _MS
    retries_ns = 0
    verification_ns = 30 * _MS
    ssh_ns = 0
    grading_ns = 40 * _MS
    recovery_ns = 50 * _MS
    duration_ns = _CASE_DURATION_MS * _MS
    deliberation_ns = (
        duration_ns - queue_ns - loading_ns - retrieval_ns - retries_ns
        - verification_ns - ssh_ns - grading_ns - recovery_ns
    )
    return Span(
        start_ns, start_ns + duration_ns, queue_ns, loading_ns, deliberation_ns,
        retrieval_ns, retries_ns, verification_ns, ssh_ns, grading_ns, recovery_ns,
        calls=1, visible_ns=start_ns + _VISIBLE_OFFSET_MS * _MS, turns=1,
    )


def _expected_lane_breakdowns(selected, target):
    """Compute exact family and variant counts and headline totals from cases."""
    family = {}
    variant = {name: [0, 0] for name in VARIANTS}
    positives = negatives = 0
    tool_calls = 0
    matched = 0
    for item in selected:
        is_target = item.positive and (item.skill, item.variant) == target
        matched += int(is_target)
        correct = not is_target
        fam = family.setdefault(item.skill, [0, 0])
        fam[0] += 1
        fam[1] += int(correct)
        var = variant[item.variant]
        var[0] += 1
        var[1] += int(correct)
        if item.positive:
            positives += 1
            if item.skill == 'mock':
                tool_calls += 1
        else:
            negatives += 1
    if matched != 1:
        raise AssertionError(f'expected exactly one matching positive case for {target}')

    def format_counts(counts):
        total, ok = counts
        return {'cases': total, 'correct': ok, 'accuracy': _ratio(ok, total)}

    return {
        'cases': len(selected),
        'correct': len(selected) - 1,
        'positive': positives,
        'negative': negatives,
        'verified_positive': positives - 1,
        'negative_failures': 0,
        'tool_calls': tool_calls,
        'family_accuracy': {name: format_counts(family[name]) for name in sorted(family)},
        'variant_accuracy': {name: format_counts(variant[name]) for name in VARIANTS},
    }


def _redecode(value, limit):
    if type(value) is str:
        return bytes.fromhex(value)
    if type(value) is dict and value.keys() == {'oversize_bytes', 'sha256'}:
        return b'\x00' * (limit + 1)
    raise AssertionError(f'unexpected capture value: {value!r}')


def _replay_from_journal(root, journal, split, selected):
    """Independently regrade captures from a reopened journal and rebuild report bytes."""
    after_events = [r for r in journal.records() if r['event']['kind'] == 'after']
    grade_events = [r for r in journal.records() if r['event']['kind'] == 'grade']
    if len(after_events) != len(LANES) or len(grade_events) != len(LANES):
        raise AssertionError('expected exactly one completed pair in journal')
    summaries = []
    for after, grade, lane in zip(after_events, grade_events, LANES, strict=True):
        obs_key = after['event']['data']['basis']
        obs_bytes = (root / 'fixture' / 'raw' / obs_key).read_bytes()
        obs = json.loads(obs_bytes)
        if digest(obs) != obs_key or canonical(obs) != obs_bytes:
            raise AssertionError('corrupt observations object')
        rows = []
        for item, capture in zip(selected, obs['captures'], strict=True):
            reply = None if capture['reply'] is None else _redecode(capture['reply'], MAX_REPLY)
            actions = tuple(_redecode(raw, MAX_ACTION) for raw in capture['actions'])
            readback = None if capture['readback'] is None else tuple(capture['readback'])
            span = Span(**capture['clock'])
            verdict = check(item, reply, actions, readback)
            if verdict != check(item, reply, actions, readback):
                raise AssertionError('non-deterministic oracle check')
            rows.append(Row(item.skill, item.variant, item.positive, verdict, span, len(actions)))
        replayed = summarize(rows)
        proof_key = grade['event']['data']['proof']
        proof_bytes = (root / 'fixture' / 'raw' / proof_key).read_bytes()
        proof = json.loads(proof_bytes)
        if digest(proof) != proof_key or canonical(proof) != proof_bytes:
            raise AssertionError('corrupt aggregate proof object')
        if canonical(proof['result']) != canonical(replayed):
            raise AssertionError('aggregate proof does not match replayed summary')
        if proof['lane'].endswith('.' + lane) is False:
            raise AssertionError('aggregate proof lane mismatch')
        summaries.append(replayed)
    return encode_report(comparison(split, *summaries)) + b'\n'


class ErrorAttributionTests(unittest.TestCase):
    def _run_pair(self, journal, split, targets):
        selected = cases(split)
        host = Fixture(journal, split, run=1)
        tick = 0
        seen = []
        while (packet := host.prompt()) is not None:
            lane_index = len(host._summaries)
            case_index = len(host._rows)
            item = selected[case_index]
            observation = scripted(packet, tick, faults=False)
            span = _deterministic_span(tick)
            observation['span'] = span
            is_target = item.positive and (item.skill, item.variant) == targets[lane_index]
            if is_target:
                observation['reply'] = canonical({'answer': 'incorrect'})
                seen.append((LANES[lane_index], item.skill, item.variant))
            tick = span.end_ns
            host.record(**observation)
        self.assertEqual(
            seen,
            [(LANES[0], *targets[0]), (LANES[1], *targets[1])],
        )
        return host, selected, host.report()

    def test_equal_scores_different_attributions_across_splits_and_orders(self):
        for split in ('development', 'confirmation'):
            for direct_target, fresh_target in _ERROR_PAIRS:
                with self.subTest(split=split, direct=direct_target, fresh=fresh_target):
                    with TemporaryDirectory(prefix='.fixture-', dir=Path(__file__).parent) as tmp:
                        root = Path(tmp)
                        journal = Journal.create(root, 'fixture')
                        host, selected, report_bytes = self._run_pair(
                            journal, split, (direct_target, fresh_target),
                        )
                        report = json.loads(report_bytes)

                        self.assertEqual(report['schema'], REPORT_SCHEMA)
                        self.assertEqual(report['family'], split)
                        self.assertNotIn('comparison_history', report)
                        self.assertEqual(report['fresh_minus_direct_vu_per_min_ratio'], [0, 1])
                        self.assertEqual(encode_report(report) + b'\n', report_bytes)

                        expected_by_lane = {
                            LANES[0]: _expected_lane_breakdowns(selected, direct_target),
                            LANES[1]: _expected_lane_breakdowns(selected, fresh_target),
                        }
                        expected_occupied = len(selected) * _CASE_DURATION_MS * _MS
                        for lane_name in LANES:
                            lane = report[lane_name]
                            exp = expected_by_lane[lane_name]
                            self.assertEqual(lane['verdict'], 'fail')
                            self.assertEqual(lane['cases'], exp['cases'])
                            self.assertEqual(lane['correct'], exp['correct'])
                            self.assertEqual(lane['positive'], exp['positive'])
                            self.assertEqual(lane['negative'], exp['negative'])
                            self.assertEqual(lane['verified_positive'], exp['verified_positive'])
                            self.assertEqual(lane['negative_failures'], exp['negative_failures'])
                            self.assertEqual(lane['occupied_ns'], expected_occupied)
                            self.assertEqual(
                                lane['vu_per_min_ratio'],
                                _ratio(60_000_000_000 * exp['verified_positive'], expected_occupied),
                            )
                            self.assertEqual(lane['family_accuracy'], exp['family_accuracy'])
                            self.assertEqual(lane['variant_accuracy'], exp['variant_accuracy'])
                            self.assertEqual(lane['expired'], 0)
                            self.assertEqual(lane['expired_before_call'], 0)
                            self.assertEqual(lane['correct_refusals'], exp['negative'])
                            self.assertEqual(lane['refusal_accuracy'], [1, 1])
                            self.assertEqual(lane['unnecessary_refusals'], 0)
                            self.assertEqual(lane['unnecessary_refusal_rate'], [0, 1])
                            self.assertEqual(lane['false_actions'], 0)
                            self.assertEqual(lane['false_action_cases'], 0)
                            self.assertEqual(lane['false_action_rate'], [0, 1])
                            self.assertEqual(lane['state_mismatches'], 0)
                            self.assertEqual(lane['missing_readbacks'], 0)
                            self.assertEqual(lane['tool_calls'], exp['tool_calls'])

                        direct, fresh = report[LANES[0]], report[LANES[1]]
                        self.assertEqual(direct['vu_per_min_ratio'], fresh['vu_per_min_ratio'])
                        self.assertEqual(direct['occupied_ns'], fresh['occupied_ns'])
                        self.assertNotEqual(direct['family_accuracy'], fresh['family_accuracy'])
                        self.assertNotEqual(direct['variant_accuracy'], fresh['variant_accuracy'])

                        # Reopen the private journal and verify identical report bytes.
                        reopened = Journal(root, 'fixture')
                        self.assertEqual(reopened.verify(), host._tip)
                        self.assertEqual(host.report(), report_bytes)
                        replayed_bytes = _replay_from_journal(root, reopened, split, selected)
                        self.assertEqual(replayed_bytes, report_bytes)

                        # Swapping only the differing breakdowns keeps headline totals
                        # valid under aggregate wire encoding alone.
                        swapped_report = deepcopy(report)
                        for key in ('family_accuracy', 'variant_accuracy'):
                            swapped_report[LANES[0]][key], swapped_report[LANES[1]][key] = (
                                swapped_report[LANES[1]][key],
                                swapped_report[LANES[0]][key],
                            )
                        self.assertEqual(
                            swapped_report['fresh_minus_direct_vu_per_min_ratio'],
                            [0, 1],
                        )
                        encode_report(swapped_report)

                        # Case 1: Tampering the stored aggregate proof bytes in place
                        # to exchange the breakdowns is refused by host.report().
                        grade_events = [
                            r for r in reopened.records() if r['event']['kind'] == 'grade'
                        ]
                        direct_grade, fresh_grade = grade_events
                        direct_proof_key = direct_grade['event']['data']['proof']
                        fresh_proof_key = fresh_grade['event']['data']['proof']
                        direct_proof_path = root / 'fixture' / 'raw' / direct_proof_key
                        original_proof_bytes = direct_proof_path.read_bytes()
                        direct_proof = json.loads(original_proof_bytes)
                        fresh_proof = json.loads(
                            (root / 'fixture' / 'raw' / fresh_proof_key).read_bytes()
                        )
                        tampered_proof = deepcopy(direct_proof)
                        tampered_proof['result']['family_accuracy'] = fresh_proof['result']['family_accuracy']
                        tampered_proof['result']['variant_accuracy'] = fresh_proof['result']['variant_accuracy']
                        tampered_bytes = canonical(tampered_proof)
                        try:
                            direct_proof_path.write_bytes(tampered_bytes)
                            with self.assertRaises(IntegrityError):
                                host.report()
                        finally:
                            direct_proof_path.write_bytes(original_proof_bytes)
                        self.assertEqual(host.report(), report_bytes)

                        # Case 2: Even with a valid raw digest in the journal, swapping
                        # the breakdowns while preserving headline totals is refused by
                        # Fixture._check_attempt's aggregate replay check.
                        records = reopened.records()
                        projection = json.loads(reopened.project())
                        direct_mid = direct_grade['event']['measurement_id']
                        direct_events = {
                            r['event']['kind']: r
                            for r in records
                            if r['event']['measurement_id'] == direct_mid
                        }
                        swapped_digest = reopened.put_raw(tampered_bytes)
                        altered_events = deepcopy(direct_events)
                        altered_events['grade']['event']['data']['proof'] = swapped_digest
                        with self.assertRaisesRegex(IntegrityError, 'fixture aggregate replay mismatch'):
                            host._check_attempt(
                                altered_events,
                                projection['history'][0],
                                1,
                                0,
                                host._summaries[0],
                            )


if __name__ == '__main__':
    unittest.main()
