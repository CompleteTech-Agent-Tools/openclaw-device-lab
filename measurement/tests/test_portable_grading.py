"""The repository grader and installable skill grader stay behaviorally aligned."""
from copy import deepcopy
from fractions import Fraction
from hashlib import sha256
import importlib.util
from pathlib import Path
import unittest

from measurement import digest, schema
from measurement.inference import _grade as repository_grade, verify
from measurement.tests.support import h
from measurement.tests.test_inference import fixture as inference_fixture


def portable_core():
    path = (Path(__file__).resolve().parents[2] / 'openclaw' / 'skills' / 'device-lab'
            / 'scripts' / 'core.py')
    spec = importlib.util.spec_from_file_location('device_lab_portable_core_for_test', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


portable_core_impl = portable_core()
portable_grade_impl = portable_core_impl._grade


def grading_input(*, max_latency=100, max_occupied=1_000, max_peak=1_000,
                  answers=None, latencies=None, occupied=150, error=5, peak=100):
    labels = ('positive one', 'negative one', 'positive two', 'negative two')
    cases = [{'input_sha256': h(label + ' input'), 'expected_sha256': h(label + ' answer'),
              'positive': label.startswith('positive')} for label in labels]
    if answers is None:
        answers = [cases[0]['expected_sha256'], h('wrong negative answer'),
                   h('wrong positive answer'), cases[3]['expected_sha256']]
    if latencies is None:
        latencies = [10, 20, 30, 40]
    result = {'samples': [dict(input_sha256=case['input_sha256'], answer_sha256=answer,
                               latency_ns=latency)
                          for case, answer, latency in zip(cases, answers, latencies)],
              'occupied_ns': occupied, 'time_error_ns': error, 'peak_bytes': peak}
    contract = {'cases': cases, 'max_latency_ns': max_latency,
                'max_occupied_ns': max_occupied, 'max_peak_bytes': max_peak}
    return contract, result


def qualified_pair(*, baseline_occupied=2_000_000_000, candidate_occupied=1_000_000_000,
                   baseline_error=0, candidate_error=0, baseline_latency=500_000_000,
                   candidate_latency=250_000_000, baseline_answers=None, candidate_answers=None,
                   max_latency=1_000_000_000, max_occupied=4_000_000_000):
    """A fully rebound dry-run inference packet with independently editable arms."""
    packet = inference_fixture(occupied_limit=max_occupied)
    contract = packet['contract']
    contract['max_latency_ns'] = max_latency
    contract['max_occupied_ns'] = max_occupied
    expected = [case['expected_sha256'] for case in contract['cases']]

    def update(run, answers, occupied, error, latency):
        answers = expected if answers is None else answers
        run['result'].update(occupied_ns=occupied, time_error_ns=error)
        run['result']['samples'] = [
            dict(input_sha256=case['input_sha256'], answer_sha256=answer,
                 latency_ns=latency)
            for case, answer in zip(contract['cases'], answers)]

    update(packet['baseline'], baseline_answers, baseline_occupied, baseline_error, baseline_latency)
    update(packet['candidate']['run'], candidate_answers, candidate_occupied,
           candidate_error, candidate_latency)
    capability = packet['capability']
    capability['contract_sha256'] = digest(contract)
    capability_sha = digest(capability)
    for run in (packet['baseline'], packet['candidate']['run']):
        run['contract_sha256'] = digest(contract)
        run['capability_sha256'] = capability_sha
    packet['candidate']['baseline_sha256'] = digest(packet['baseline'])
    return packet


def shared_answer_cases():
    """Distinct positive and negative inputs deliberately sharing expected answers.

    Group order places a positive case at index 0 so it can serve as the probe.
    Each group pairs at least one positive and one negative input with identical
    expected_sha256 bytes so credit can only be determined by input position.
    """
    groups = (
        ('alpha', h('shared group alpha answer'), (True, False)),
        ('beta', h('shared group beta answer'), (False, True)),
        ('gamma', h('shared group gamma answer'), (True, False)),
    )
    cases = []
    for name, expected, kinds in groups:
        for index, positive in enumerate(kinds):
            kind = 'positive' if positive else 'negative'
            cases.append({
                'input_sha256': h(f'shared {name} {kind} {index} input'),
                'expected_sha256': expected,
                'positive': positive,
            })
    return cases


def shared_answer_grading_input(*, max_latency=1_000, max_occupied=10_000, max_peak=10_000,
                                answers=None, latencies=None, occupied=600, error=10, peak=500):
    cases = shared_answer_cases()
    if answers is None:
        answers = [case['expected_sha256'] for case in cases]
    if latencies is None:
        latencies = [50, 60, 70, 80, 90, 100]
    result = {
        'samples': [
            dict(input_sha256=case['input_sha256'], answer_sha256=answer, latency_ns=latency)
            for case, answer, latency in zip(cases, answers, latencies)
        ],
        'occupied_ns': occupied,
        'time_error_ns': error,
        'peak_bytes': peak,
    }
    contract = {
        'cases': cases,
        'max_latency_ns': max_latency,
        'max_occupied_ns': max_occupied,
        'max_peak_bytes': max_peak,
    }
    return contract, result


def rebind_fixture_commitments(packet, *, update_probes=False):
    """Rebuild contract, probe, capability, profile and baseline seal digests."""
    contract = packet['contract']
    capability = packet['capability']
    if update_probes:
        probe_answer = contract['cases'][0]['expected_sha256']
        for profile in capability['profiles']:
            profile['probe_answer_sha256'] = probe_answer
    contract_sha = digest(contract)
    capability['contract_sha256'] = contract_sha
    capability_sha = digest(capability)
    profile_digests = {(p['backend'], p['batch']): digest(p) for p in capability['profiles']}
    for run, setting in ((packet['baseline'], ('cpu', 1)),
                         (packet['candidate']['run'], (packet['candidate']['backend'], packet['candidate']['batch']))):
        run['contract_sha256'] = contract_sha
        run['capability_sha256'] = capability_sha
        if setting in profile_digests:
            run['result']['profile_sha256'] = profile_digests[setting]
    packet['candidate']['baseline_sha256'] = digest(packet['baseline'])
    return packet


def shared_answer_pair(*, cases=None, baseline_occupied=2_000_000_000, candidate_occupied=1_000_000_000,
                       baseline_error=0, candidate_error=0, baseline_latencies=None,
                       candidate_latencies=None, baseline_answers=None, candidate_answers=None,
                       max_latency=1_000_000_000, max_occupied=4_000_000_000):
    """A rebound dry-run packet with multi-group shared expected answers."""
    packet = inference_fixture(occupied_limit=max_occupied)
    cases = shared_answer_cases() if cases is None else deepcopy(cases)
    contract = packet['contract']
    contract['cases'] = cases
    contract['max_latency_ns'] = max_latency
    contract['max_occupied_ns'] = max_occupied
    expected = [case['expected_sha256'] for case in cases]
    default_base_lat = [100_000_000] * len(cases)
    default_cand_lat = [50_000_000] * len(cases)

    def update(run, answers, occupied, error, latencies):
        answers = expected if answers is None else answers
        latencies = default_base_lat if latencies is None else latencies
        run['result'].update(occupied_ns=occupied, time_error_ns=error)
        run['result']['samples'] = [
            dict(input_sha256=case['input_sha256'], answer_sha256=answer, latency_ns=latency)
            for case, answer, latency in zip(cases, answers, latencies)
        ]

    update(packet['baseline'], baseline_answers, baseline_occupied, baseline_error,
           default_base_lat if baseline_latencies is None else baseline_latencies)
    update(packet['candidate']['run'], candidate_answers, candidate_occupied, candidate_error,
           default_cand_lat if candidate_latencies is None else candidate_latencies)
    return rebind_fixture_commitments(packet, update_probes=True)


def independent_grade(contract, result):
    """Independently compute credit and exact rates by input position."""
    cases = contract['cases']
    samples = result['samples']
    if [s['input_sha256'] for s in samples] != [c['input_sha256'] for c in cases]:
        return None, ['input_manifest_mismatch']
    occupied = result['occupied_ns']
    error = result['time_error_ns']
    latencies = [s['latency_ns'] for s in samples]
    if sum(latencies) > occupied or error >= occupied:
        return None, ['unreconciled_time']
    verified_positive = 0
    negative_failures = 0
    all_passed = True
    for index in range(len(cases)):
        case = cases[index]
        sample = samples[index]
        ok = sample['answer_sha256'] == case['expected_sha256']
        if not ok:
            all_passed = False
        if case['positive'] and ok:
            verified_positive += 1
        elif (not case['positive']) and (not ok):
            negative_failures += 1
    issues = []
    if not all_passed:
        issues.append('quality_failed')
    if max(latencies) + error > contract['max_latency_ns']:
        issues.append('latency_limit')
    if occupied + error > contract['max_occupied_ns'] or result['peak_bytes'] > contract['max_peak_bytes']:
        issues.append('resource_limit')

    def exact_ratio(verified, span_ns):
        value = Fraction(60_000_000_000 * verified, span_ns)
        return [value.numerator, value.denominator]

    metrics = {
        'samples': len(cases),
        'verified_positive': verified_positive,
        'negative_failures': negative_failures,
        'max_latency_ns': max(latencies),
        'peak_bytes': result['peak_bytes'],
        'occupied_ns': occupied,
        'time_error_ns': error,
        'vu_per_min_ratio': exact_ratio(verified_positive, occupied),
        'rate_lower': exact_ratio(verified_positive, occupied + error),
        'rate_upper': exact_ratio(verified_positive, occupied - error),
    }
    return metrics, issues


def independent_pair_choice(packet):
    """Calculate a pair choice from synthetic fields using integer cross-products."""
    contract = packet['contract']
    graded = []
    for run in (packet['baseline'], packet['candidate']['run']):
        result = run['result']
        cases, samples = contract['cases'], result['samples']
        issues = []
        if any(sample['answer_sha256'] != case['expected_sha256']
               for case, sample in zip(cases, samples)):
            issues.append('quality_failed')
        if max(sample['latency_ns'] for sample in samples) + result['time_error_ns'] > contract['max_latency_ns']:
            issues.append('latency_limit')
        if result['occupied_ns'] + result['time_error_ns'] > contract['max_occupied_ns']:
            issues.append('resource_limit')
        positive = sum(case['positive'] and sample['answer_sha256'] == case['expected_sha256']
                       for case, sample in zip(cases, samples))
        graded.append((issues, positive, result['occupied_ns'], result['time_error_ns']))
    old, new = graded
    if old[0]:
        return 'hold', old[0][0]
    if new[0]:
        return 'reject_candidate', new[0][0]
    if new[1] * old[2] <= old[1] * new[2]:
        return 'keep_incumbent', 'no_useful_rate_gain'
    # Compare candidate's lower and incumbent's upper rates without floats.
    if new[1] * (old[2] - old[3]) <= old[1] * (new[2] + new[3]):
        return 'keep_incumbent', 'gain_within_uncertainty'
    return 'prefer_candidate', 'bounded_correct_work_gain'


class PortableGradingTests(unittest.TestCase):
    def compare(self, contract, result, expected):
        before = deepcopy((contract, result))
        repository = repository_grade(contract, result)
        portable = portable_grade_impl(contract, result)
        self.assertEqual(repository, portable)
        self.assertEqual(repository, expected)
        self.assertEqual((contract, result), before)

    def compare_pair(self, packet, expected_choice):
        before = deepcopy(packet)
        contract = packet['contract']
        grades = []
        for run in (packet['baseline'], packet['candidate']['run']):
            metrics, issues = portable_grade_impl(contract, run['result'])
            self.assertIsNotNone(metrics)
            grades.append({**metrics, 'issues': issues})
        portable = portable_core_impl.decision(*grades)
        verdict = verify(packet)
        choice_map = {'keep_scan': 'keep_incumbent', 'exploratory_keep': 'prefer_candidate'}
        portable_choice = choice_map.get(portable['choice'], portable['choice'])
        self.assertEqual(portable_choice, verdict['decision'])
        self.assertEqual((portable_choice, portable['reason']), expected_choice)
        self.assertEqual(independent_pair_choice(packet), expected_choice)
        self.assertEqual(packet, before)
        self.assertEqual(verdict['device_authority'], 'none')
        self.assertEqual(verdict['action'], 'none')
        self.assertEqual(verdict['restoration'], 'not_verified')
        self.assertEqual(verdict['confirmation'], 'not_verified')
        if verdict['metrics'] is not None:
            self.assertEqual(verdict['benchmark_admissibility'], 'fixture_only')
        return verdict

    def test_canonical_wire_bytes_and_digest_are_shared(self):
        value = {
            'result': {'wide': 2**128 - 1,
                       'samples': [{'latency_ns': -(2**63), 'answer_sha256': '雪'}]},
            'cases': [{'positive': False, 'meta': {'n': None, 'enabled': True},
                       'input_sha256': 'café\n"'}],
        }
        expected = (b'{"cases":[{"input_sha256":"caf\\u00e9\\n\\\"",'
                    b'"meta":{"enabled":true,"n":null},"positive":false}],'
                    b'"result":{"samples":[{"answer_sha256":"\\u96ea",'
                    b'"latency_ns":-9223372036854775808}],'
                    b'"wide":340282366920938463463374607431768211455}}')
        expected_digest = '5e04cf7f87a25c413c67a5ab6972462880a626343cbb231248026d74995e3705'
        for implementation in (schema, portable_core_impl):
            with self.subTest(implementation=implementation.__name__):
                self.assertEqual(implementation.canonical(value), expected)
                self.assertEqual(implementation.digest(value), expected_digest)
                self.assertEqual(implementation.digest(value), sha256(expected).hexdigest())
                self.assertNotEqual(implementation.digest(value), sha256(expected + b'\n').hexdigest())

    def test_canonical_ordering_and_wire_types(self):
        left = {'z': [None, True, 1], 'a': {'é': '雪'}}
        right = {'a': {'é': '雪'}, 'z': [None, True, 1]}
        for implementation in (schema, portable_core_impl):
            with self.subTest(implementation=implementation.__name__):
                self.assertEqual(implementation.canonical(left), implementation.canonical(right))
                self.assertNotEqual(implementation.canonical([True]), implementation.canonical([1]))

    def test_canonical_depth_limit_is_inclusive(self):
        accepted = 0
        rejected = 0
        for _ in range(24):
            accepted = [accepted]
            rejected = [rejected]
        rejected = [rejected]
        for implementation in (schema, portable_core_impl):
            with self.subTest(implementation=implementation.__name__):
                self.assertIsInstance(implementation.canonical(accepted), bytes)
                with self.assertRaises(ValueError):
                    implementation.canonical(rejected)

    def test_canonical_refuses_invalid_values_without_mutating_inputs(self):
        invalid_values = (
            [1.25], [float('nan')], [2**128], [-(2**63) - 1], [(1, 2)],
            {1: 'non-string key'}, {'nested': {False: 1}},
        )
        for value in invalid_values:
            before = deepcopy(value)
            for implementation in (schema, portable_core_impl):
                with self.subTest(implementation=implementation.__name__, value=value):
                    with self.assertRaises(ValueError):
                        implementation.canonical(value)
                    self.assertEqual(value, before)

    def test_mixed_cases_and_all_simultaneous_limits(self):
        contract, result = grading_input(max_latency=44, max_occupied=154, max_peak=99)
        metrics = {'samples': 4, 'verified_positive': 1, 'negative_failures': 1,
                   'max_latency_ns': 40, 'peak_bytes': 100, 'occupied_ns': 150,
                   'time_error_ns': 5, 'vu_per_min_ratio': [400_000_000, 1],
                   'rate_lower': [12_000_000_000, 31], 'rate_upper': [12_000_000_000, 29]}
        self.compare(contract, result, (metrics, ['quality_failed', 'latency_limit', 'resource_limit']))

    def test_null_answer_is_a_quality_failure(self):
        contract, result = grading_input(answers=[None, None, None, None])
        metrics = {'samples': 4, 'verified_positive': 0, 'negative_failures': 2,
                   'max_latency_ns': 40, 'peak_bytes': 100, 'occupied_ns': 150,
                   'time_error_ns': 5, 'vu_per_min_ratio': [0, 1],
                   'rate_lower': [0, 1], 'rate_upper': [0, 1]}
        self.compare(contract, result, (metrics, ['quality_failed']))

    def test_reordered_samples_are_rejected_before_metrics(self):
        contract, result = grading_input()
        result['samples'][1], result['samples'][2] = result['samples'][2], result['samples'][1]
        self.compare(contract, result, (None, ['input_manifest_mismatch']))

    def test_impossible_time_accounting_is_rejected(self):
        for occupied, error, latencies in ((99, 5, [10, 20, 30, 40]),
                                           (150, 150, [10, 20, 30, 40])):
            with self.subTest(occupied=occupied, error=error):
                contract, result = grading_input(occupied=occupied, error=error, latencies=latencies)
                self.compare(contract, result, (None, ['unreconciled_time']))

    def test_large_occupied_span_keeps_exact_rate_bounds(self):
        occupied = 2**53 + 123
        error = 17
        contract, result = grading_input(max_latency=100, max_occupied=occupied + 17,
                                         occupied=occupied, error=error, peak=100,
                                         answers=[h('positive one answer'), h('negative one answer'),
                                                  h('positive two answer'), h('negative two answer')])
        metrics = {'samples': 4, 'verified_positive': 2, 'negative_failures': 0,
                   'max_latency_ns': 40, 'peak_bytes': 100, 'occupied_ns': occupied,
                   'time_error_ns': error,
                   'vu_per_min_ratio': [24_000_000_000, 1_801_439_850_948_223],
                   'rate_lower': [30_000_000_000, 2_251_799_813_685_283],
                   'rate_upper': [20_000_000_000, 1_501_199_875_790_183]}
        self.compare(contract, result, (metrics, []))

    def test_pair_both_arms_failing_holds_on_incumbent_issue(self):
        bad = [h('bad positive'), h('negative one answer')]
        packet = qualified_pair(baseline_answers=bad, candidate_answers=bad)
        verdict = self.compare_pair(packet, ('hold', 'quality_failed'))
        self.assertEqual(verdict['reasons'], ['baseline_quality_failed'])

    def test_pair_fast_incorrect_negative_control_rejects_candidate(self):
        bad_negative = [h('positive answer'), h('wrong negative answer')]
        packet = qualified_pair(candidate_answers=bad_negative, candidate_occupied=500_000_000)
        verdict = self.compare_pair(packet, ('reject_candidate', 'quality_failed'))
        self.assertEqual(verdict['reasons'], ['candidate_quality_failed'])

    def test_pair_nominal_tie_keeps_incumbent(self):
        packet = qualified_pair(candidate_occupied=2_000_000_000,
                                candidate_latency=500_000_000)
        verdict = self.compare_pair(packet, ('keep_incumbent', 'no_useful_rate_gain'))
        self.assertEqual(verdict['benchmark_admissibility'], 'fixture_only')

    def test_pair_gain_erased_by_uncertainty_keeps_incumbent(self):
        packet = qualified_pair(baseline_error=100_000_000,
                                candidate_occupied=1_500_000_000,
                                candidate_error=400_000_000)
        verdict = self.compare_pair(packet, ('keep_incumbent', 'gain_within_uncertainty'))
        self.assertEqual(verdict['metrics']['candidate']['rate_lower'],
                         verdict['metrics']['baseline']['rate_upper'])

    def test_pair_touching_latency_and_resource_bounds_is_eligible(self):
        packet = qualified_pair(baseline_occupied=2_000_000_000,
                                candidate_occupied=1_000_000_000,
                                baseline_latency=500_000_000,
                                candidate_latency=500_000_000,
                                max_latency=500_000_000, max_occupied=2_000_000_000)
        verdict = self.compare_pair(packet, ('prefer_candidate', 'bounded_correct_work_gain'))
        self.assertEqual(verdict['metrics']['baseline']['max_latency_ns'],
                         packet['contract']['max_latency_ns'])
        self.assertEqual(verdict['metrics']['baseline']['occupied_ns'],
                         packet['contract']['max_occupied_ns'])

    def test_pair_one_tick_win_at_large_durations_is_preserved(self):
        baseline = 2**53 + 123
        packet = qualified_pair(baseline_occupied=baseline, candidate_occupied=baseline - 1,
                                baseline_latency=1, candidate_latency=1,
                                max_latency=1, max_occupied=baseline)
        verdict = self.compare_pair(packet, ('prefer_candidate', 'bounded_correct_work_gain'))
        self.assertEqual(verdict['metrics']['baseline']['occupied_ns'] -
                         verdict['metrics']['candidate']['occupied_ns'], 1)

    def test_shared_answer_groups_move_single_fault_between_positive_and_negative(self):
        # Groups: alpha=(0:+, 1:-), beta=(2:-, 3:+), gamma=(4:+, 5:-).
        group_pairs = (('alpha', 0, 1), ('beta', 3, 2), ('gamma', 4, 5))
        for fault_name, fault_value in (('wrong', h('wrong shared group answer')), ('missing', None)):
            for group_name, pos_idx, neg_idx in group_pairs:
                base_contract, base_result = shared_answer_grading_input()
                self.assertEqual(
                    base_contract['cases'][pos_idx]['expected_sha256'],
                    base_contract['cases'][neg_idx]['expected_sha256'],
                )
                self.assertTrue(base_contract['cases'][pos_idx]['positive'])
                self.assertFalse(base_contract['cases'][neg_idx]['positive'])
                self.assertNotEqual(
                    base_contract['cases'][pos_idx]['input_sha256'],
                    base_contract['cases'][neg_idx]['input_sha256'],
                )

                # All correct baseline for this group contract.
                all_ok = independent_grade(base_contract, base_result)
                self.compare(base_contract, base_result, all_ok)
                self.assertEqual(all_ok[0]['verified_positive'], 3)
                self.assertEqual(all_ok[0]['negative_failures'], 0)
                self.assertEqual(all_ok[1], [])

                with self.subTest(group=group_name, fault=fault_name, target='positive'):
                    contract, result = shared_answer_grading_input()
                    result['samples'][pos_idx]['answer_sha256'] = fault_value
                    expected = independent_grade(contract, result)
                    self.compare(contract, result, expected)
                    self.assertEqual(expected[0]['verified_positive'], 2)
                    self.assertEqual(expected[0]['negative_failures'], 0)
                    self.assertEqual(expected[1], ['quality_failed'])
                    self.assertEqual(expected[0]['vu_per_min_ratio'], [200_000_000, 1])

                with self.subTest(group=group_name, fault=fault_name, target='negative'):
                    contract, result = shared_answer_grading_input()
                    result['samples'][neg_idx]['answer_sha256'] = fault_value
                    expected = independent_grade(contract, result)
                    self.compare(contract, result, expected)
                    self.assertEqual(expected[0]['verified_positive'], 3)
                    self.assertEqual(expected[0]['negative_failures'], 1)
                    self.assertEqual(expected[1], ['quality_failed'])
                    self.assertEqual(expected[0]['vu_per_min_ratio'], [300_000_000, 1])

    def test_shared_answer_issue_precedence_matches_across_graders(self):
        # Move a wrong answer between positive and negative while triggering latency and resource limits.
        cases_to_check = (
            ('none', None, 109, 609, 500, ['latency_limit', 'resource_limit']),
            ('positive', 0, 109, 609, 500, ['quality_failed', 'latency_limit', 'resource_limit']),
            ('negative', 1, 109, 609, 500, ['quality_failed', 'latency_limit', 'resource_limit']),
            ('negative_missing_peak', 5, 1000, 1000, 499, ['quality_failed', 'resource_limit']),
            ('positive_latency_only', 4, 109, 1000, 500, ['quality_failed', 'latency_limit']),
        )
        for label, bad_idx, max_lat, max_occ, max_peak, expected_issues in cases_to_check:
            with self.subTest(case=label):
                contract, result = shared_answer_grading_input(
                    max_latency=max_lat, max_occupied=max_occ, max_peak=max_peak
                )
                if bad_idx is not None:
                    result['samples'][bad_idx]['answer_sha256'] = (
                        None if 'missing' in label else h('bad answer')
                    )
                expected = independent_grade(contract, result)
                self.assertEqual(expected[1], expected_issues)
                self.compare(contract, result, expected)

    def test_shared_answer_reordered_cases_and_samples_vs_indistinguishable_sample_swap(self):
        packet = shared_answer_pair(
            baseline_occupied=2_000_000_000,
            candidate_occupied=1_000_000_000,
        )
        original_verdict = self.compare_pair(packet, ('prefer_candidate', 'bounded_correct_work_gain'))

        # Reorder cases and both sample lists together while retaining a qualified positive probe at index 0.
        # Original order: 0(alpha+), 1(alpha-), 2(beta-), 3(beta+), 4(gamma+), 5(gamma-)
        # New order puts gamma+ (index 4) first, keeping a positive probe with a different expected answer.
        order = (4, 5, 2, 3, 1, 0)
        reordered = deepcopy(packet)
        reordered['contract']['cases'] = [packet['contract']['cases'][i] for i in order]
        reordered['baseline']['result']['samples'] = [
            packet['baseline']['result']['samples'][i] for i in order
        ]
        reordered['candidate']['run']['result']['samples'] = [
            packet['candidate']['run']['result']['samples'][i] for i in order
        ]
        self.assertTrue(reordered['contract']['cases'][0]['positive'])
        self.assertNotEqual(
            reordered['contract']['cases'][0]['expected_sha256'],
            packet['contract']['cases'][0]['expected_sha256'],
        )
        rebind_fixture_commitments(reordered, update_probes=True)

        reordered_verdict = self.compare_pair(reordered, ('prefer_candidate', 'bounded_correct_work_gain'))
        self.assertEqual(reordered_verdict['metrics'], original_verdict['metrics'])

        # Contrast: sample-only swap between positive and negative members of the same group
        # whose answer_sha256 bytes (and latencies) are indistinguishable.
        for lane_name, run_getter, expected_reason in (
            ('baseline', lambda p: p['baseline'], 'baseline_input_manifest_mismatch'),
            ('candidate', lambda p: p['candidate']['run'], 'candidate_input_manifest_mismatch'),
        ):
            with self.subTest(swapped_lane=lane_name):
                swapped = deepcopy(reordered)
                run = run_getter(swapped)
                samples = run['result']['samples']
                # Indices 0 and 1 are gamma+ and gamma- after reordering; identical expected answer bytes.
                self.assertEqual(samples[0]['answer_sha256'], samples[1]['answer_sha256'])
                self.assertEqual(samples[0]['latency_ns'], samples[1]['latency_ns'])
                self.assertNotEqual(samples[0]['input_sha256'], samples[1]['input_sha256'])
                samples[0], samples[1] = samples[1], samples[0]
                rebind_fixture_commitments(swapped, update_probes=False)

                expected = independent_grade(swapped['contract'], run['result'])
                self.assertEqual(expected, (None, ['input_manifest_mismatch']))
                self.compare(swapped['contract'], run['result'], expected)

                verdict = verify(swapped)
                self.assertEqual((verdict['decision'], verdict['reasons']), ('hold', [expected_reason]))
                self.assertIsNone(verdict['metrics'])
                self.assertEqual(verdict['benchmark_admissibility'], 'inadmissible')

    def test_shared_answer_faster_arm_with_bad_negative_cannot_win(self):
        cases = shared_answer_cases()
        expected_answers = [case['expected_sha256'] for case in cases]
        for fault_name, fault_value in (('wrong', h('wrong negative control')), ('missing', None)):
            with self.subTest(fault=fault_name):
                bad_negative_answers = list(expected_answers)
                # Corrupt beta negative (index 2) which shares expected answer with beta positive (index 3).
                bad_negative_answers[2] = fault_value
                packet = shared_answer_pair(
                    baseline_occupied=2_000_000_000,
                    candidate_occupied=500_000_000,
                    candidate_answers=bad_negative_answers,
                )
                verdict = self.compare_pair(packet, ('reject_candidate', 'quality_failed'))
                self.assertEqual(verdict['reasons'], ['candidate_quality_failed'])
                cand = verdict['metrics']['candidate']
                base = verdict['metrics']['baseline']
                self.assertEqual(cand['verified_positive'], 3)
                self.assertEqual(cand['negative_failures'], 1)
                self.assertGreater(
                    Fraction(*cand['vu_per_min_ratio']),
                    Fraction(*base['vu_per_min_ratio']),
                )

    def test_shared_answer_negative_latency_counts_for_limits_and_accounting(self):
        # Fast positives, slow negative member of shared-answer group beta (index 2).
        with self.subTest(check='latency_limit'):
            cand_latencies = [50_000_000, 50_000_000, 600_000_000, 50_000_000, 50_000_000, 50_000_000]
            packet = shared_answer_pair(
                baseline_occupied=2_000_000_000,
                candidate_occupied=1_000_000_000,
                candidate_latencies=cand_latencies,
                max_latency=500_000_000,
            )
            verdict = self.compare_pair(packet, ('reject_candidate', 'latency_limit'))
            self.assertEqual(verdict['reasons'], ['candidate_latency_limit'])
            self.assertEqual(verdict['metrics']['candidate']['max_latency_ns'], 600_000_000)

        # Positive latencies alone fit inside occupied_ns, but adding the negative latency exceeds it.
        with self.subTest(check='unreconciled_time'):
            cand_latencies = [50_000_000, 50_000_000, 800_000_000, 50_000_000, 50_000_000, 50_000_000]
            positive_sum = sum(
                lat for case, lat in zip(shared_answer_cases(), cand_latencies) if case['positive']
            )
            self.assertLess(positive_sum, 1_000_000_000)
            self.assertGreater(sum(cand_latencies), 1_000_000_000)
            packet = shared_answer_pair(
                baseline_occupied=2_000_000_000,
                candidate_occupied=1_000_000_000,
                candidate_latencies=cand_latencies,
            )
            self.compare(packet['contract'], packet['candidate']['run']['result'],
                         (None, ['unreconciled_time']))
            verdict = verify(packet)
            self.assertEqual((verdict['decision'], verdict['reasons']),
                             ('hold', ['candidate_unreconciled_time']))
            self.assertIsNone(verdict['metrics'])


if __name__ == '__main__':
    unittest.main()
