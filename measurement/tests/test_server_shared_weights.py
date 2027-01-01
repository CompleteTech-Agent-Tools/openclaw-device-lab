"""Synthetic paired server RAM accounting tests for shared weight pages.

Uses standalone in-memory fixtures built on ``measurement.tests.server_record.compare``.
Creates no mappings, processes, live counters, or journal/wire schema changes.
"""

from copy import deepcopy
import json
import unittest

from measurement.tests.server_record import compare


PHASES = ('cold_start', 'steady_state')
LIMIT_KEY = {
    'cold_start': 'max_cold_physical_ram_bytes',
    'steady_state': 'max_steady_physical_ram_bytes',
}


def server_record(fixture_id, cold_ram, steady_ram):
    return {
        'schema': 'lab/server-record/1.0.0',
        'fixture_id': fixture_id,
        'placement': {'configured': 'full', 'observed': 'accelerator'},
        'cold_start': {
            'duration_ms': 1000,
            'server_ram_bytes': cold_ram,
            'accelerator_memory_bytes': 1_000,
            'available_headroom_bytes': 5_000,
            'storage_read_bytes': 0,
            'storage_write_bytes': 0,
            'throttling': False,
        },
        'steady_state': {
            'server_ram_bytes': steady_ram,
            'accelerator_memory_bytes': 900,
            'available_headroom_bytes': 6_000,
            'storage_read_bytes': 0,
            'storage_write_bytes': 0,
            'throttling': False,
        },
    }


def service_limits(cold_ram, steady_ram):
    return {
        'max_cold_start_ms': 2000,
        'max_cold_server_ram_bytes': cold_ram,
        'max_cold_accelerator_memory_bytes': 2_000,
        'min_cold_headroom_bytes': 1_000,
        'max_cold_storage_read_bytes': 100,
        'max_cold_storage_write_bytes': 100,
        'max_steady_server_ram_bytes': steady_ram,
        'max_steady_accelerator_memory_bytes': 2_000,
        'min_steady_headroom_bytes': 1_000,
        'max_steady_storage_read_bytes': 100,
        'max_steady_storage_write_bytes': 100,
        'allow_throttling': False,
        'required_placement': 'accelerator',
    }


def shared_page(page_id, backing_id, offset_bytes, size_bytes,
                *, file_name='sentinel-weights.gguf',
                model_label='sentinel-model-label'):
    return {
        'page_id': page_id,
        'backing_id': backing_id,
        'offset_bytes': offset_bytes,
        'size_bytes': size_bytes,
        'proven_shared': True,
        'file_name': file_name,
        'model_label': model_label,
    }


def private_page(page_id, size_bytes,
                 *, file_name='sentinel-weights.gguf',
                 model_label='sentinel-model-label',
                 offset_bytes=None):
    return {
        'page_id': page_id,
        'backing_id': None,
        'offset_bytes': offset_bytes,
        'size_bytes': size_bytes,
        'proven_shared': False,
        'file_name': file_name,
        'model_label': model_label,
    }


def phase_obs(pages, private_bytes, *, page_domain='sentinel-domain-1',
              observation_epoch='sentinel-epoch-1', page_unit_bytes=4096,
              file_name='sentinel-weights.gguf',
              model_label='sentinel-model-label'):
    return {
        'pages': pages,
        'private_bytes': private_bytes,
        'page_domain': page_domain,
        'observation_epoch': observation_epoch,
        'page_unit_bytes': page_unit_bytes,
        'file_name': file_name,
        'model_label': model_label,
    }


def total_ram(obs):
    return sum(p['size_bytes'] for p in obs['pages']) + obs['private_bytes']


def _valid_page(page):
    return (
        isinstance(page, dict)
        and isinstance(page.get('page_id'), str)
        and bool(page['page_id'])
        and type(page.get('size_bytes')) is int
        and page['size_bytes'] > 0
        and type(page.get('proven_shared')) is bool
        and (page.get('backing_id') is None or isinstance(page.get('backing_id'), str))
        and (page.get('offset_bytes') is None
             or (type(page.get('offset_bytes')) is int and page['offset_bytes'] >= 0))
    )


def _page_union_bytes(phase_name, control_ram, candidate_ram, control_obs, candidate_obs):
    """Return (union_bytes_or_none, shared_page_count_or_none, uncertainty_reason_or_none).

    Matching file names or model labels alone never justify subtracting overlap.
    A page is deduplicated only when both observations are compatible, consistent
    with their individual server_ram_bytes, and mark the same backing object,
    offset, page identifier, and size as proven_shared.
    """
    if control_obs is None or candidate_obs is None:
        return None, None, f'missing_{phase_name}_page_observation'
    if control_obs.get('pages') is None or candidate_obs.get('pages') is None:
        return None, None, f'missing_{phase_name}_page_observation'
    for obs, expected_ram in ((control_obs, control_ram), (candidate_obs, candidate_ram)):
        pages = obs['pages']
        private_bytes = obs.get('private_bytes')
        if type(private_bytes) is not int or private_bytes < 0:
            return None, None, f'invalid_{phase_name}_page_observation'
        if not all(_valid_page(p) for p in pages):
            return None, None, f'invalid_{phase_name}_page_observation'
        if sum(p['size_bytes'] for p in pages) + private_bytes != expected_ram:
            return None, None, f'inconsistent_{phase_name}_page_observation'

    if (
        control_obs.get('page_domain') is None
        or control_obs.get('page_domain') != candidate_obs.get('page_domain')
        or control_obs.get('observation_epoch') is None
        or control_obs.get('observation_epoch') != candidate_obs.get('observation_epoch')
        or control_obs.get('page_unit_bytes') is None
        or control_obs.get('page_unit_bytes') != candidate_obs.get('page_unit_bytes')
    ):
        return None, None, f'incompatible_{phase_name}_page_observation'

    seen_identities = {}
    control_shared = {}
    control_private_pages_bytes = 0
    for page in control_obs['pages']:
        if (page['proven_shared'] and page['backing_id'] is not None
                and page['offset_bytes'] is not None):
            sig = (page['backing_id'], page['offset_bytes'], page['size_bytes'])
            prev = seen_identities.get(page['page_id'])
            if prev is not None and prev != sig:
                return None, None, f'incompatible_{phase_name}_page_observation'
            seen_identities[page['page_id']] = sig
            control_shared[page['page_id']] = sig
        else:
            control_private_pages_bytes += page['size_bytes']

    candidate_shared = {}
    candidate_private_pages_bytes = 0
    for page in candidate_obs['pages']:
        if (page['proven_shared'] and page['backing_id'] is not None
                and page['offset_bytes'] is not None):
            sig = (page['backing_id'], page['offset_bytes'], page['size_bytes'])
            prev = seen_identities.get(page['page_id'])
            if prev is not None and prev != sig:
                return None, None, f'incompatible_{phase_name}_page_observation'
            seen_identities[page['page_id']] = sig
            candidate_shared[page['page_id']] = sig
        else:
            candidate_private_pages_bytes += page['size_bytes']

    union_shared = {**control_shared, **candidate_shared}
    overlap_count = len(set(control_shared) & set(candidate_shared))
    union_bytes = (
        sum(sig[2] for sig in union_shared.values())
        + control_private_pages_bytes
        + candidate_private_pages_bytes
        + control_obs['private_bytes']
        + candidate_obs['private_bytes']
    )
    return union_bytes, overlap_count, None


def evaluate_pair(control_record, control_limits, candidate_record, candidate_limits,
                  control_pages, candidate_pages, physical_budget):
    """Evaluate individual and paired RAM fit without leaking identifiers."""
    ctrl_summary = compare(control_record, control_limits)
    cand_summary = compare(candidate_record, candidate_limits)

    ctrl_only_reasons = list(ctrl_summary['hold_reasons'])
    paired_reasons = []
    if ctrl_summary['status'] != 'ready':
        paired_reasons.append('control_individual_hold')
    if cand_summary['status'] != 'ready':
        paired_reasons.append('candidate_individual_hold')

    phases = {}
    for phase in PHASES:
        budget = physical_budget[LIMIT_KEY[phase]]
        ctrl_phase = ctrl_summary[phase]
        cand_phase = cand_summary[phase]
        ctrl_ram = None if ctrl_phase is None else ctrl_phase['server_ram_bytes']
        cand_ram = None if cand_phase is None else cand_phase['server_ram_bytes']

        if ctrl_ram is not None and ctrl_ram > budget:
            ctrl_only_reasons.append(f'insufficient_control_{phase}_physical_ram_bytes')

        if ctrl_ram is None or cand_ram is None:
            upper_bound = None
        else:
            upper_bound = ctrl_ram + cand_ram

        ctrl_obs = None if control_pages is None else control_pages.get(phase)
        cand_obs = None if candidate_pages is None else candidate_pages.get(phase)
        union_bytes, overlap_count, uncertainty = _page_union_bytes(
            phase, ctrl_ram, cand_ram, ctrl_obs, cand_obs) if upper_bound is not None else (
            None, None, f'missing_{phase}_server_ram_bytes')

        if upper_bound is not None and upper_bound <= budget:
            basis = 'conservative_upper_bound'
            accounted_bytes = upper_bound
            status = 'ready'
        elif uncertainty is not None:
            basis = None
            accounted_bytes = None
            status = 'hold'
            paired_reasons.append(f'uncertain_{phase}_overlap')
            paired_reasons.append(uncertainty)
        elif union_bytes <= budget:
            basis = 'proven_page_union'
            accounted_bytes = union_bytes
            status = 'ready'
        else:
            basis = 'proven_page_union'
            accounted_bytes = union_bytes
            status = 'hold'
            paired_reasons.append(f'insufficient_{phase}_physical_ram_bytes')

        phases[phase] = {
            'status': status,
            'accounting_basis': basis,
            'budget_bytes': budget,
            'upper_bound_bytes': upper_bound,
            'accounted_bytes': accounted_bytes,
            'shared_page_count': overlap_count if basis == 'proven_page_union' else None,
        }

    return {
        'paired_status': 'hold' if paired_reasons else 'ready',
        'paired_hold_reasons': paired_reasons,
        'control_only_status': 'hold' if ctrl_only_reasons else 'ready',
        'control_only_hold_reasons': ctrl_only_reasons,
        'individual_statuses': {
            'control': ctrl_summary['status'],
            'candidate': cand_summary['status'],
        },
        'phases': phases,
    }


SENTINELS = (
    'sentinel-page-',
    'sentinel-backing-',
    'sentinel-weights.gguf',
    'sentinel-model-label',
    'sentinel-domain-',
    'sentinel-epoch-',
)


class SharedServerWeightsTests(unittest.TestCase):
    def assert_no_identifiers(self, summary):
        rendered = json.dumps(summary, sort_keys=True)
        for token in SENTINELS:
            self.assertNotIn(token, rendered)

    def test_full_partial_and_zero_overlap_exact_capacity_and_one_byte_deficit(self):
        p1 = shared_page('sentinel-page-1', 'sentinel-backing-a', 0, 4096)
        p2 = shared_page('sentinel-page-2', 'sentinel-backing-a', 4096, 4096)
        p3 = shared_page('sentinel-page-3', 'sentinel-backing-b', 0, 4096)
        p4 = shared_page('sentinel-page-4', 'sentinel-backing-b', 4096, 4096)

        cases = (
            # (name, ctrl_pages, cand_pages, expected_union, expected_overlap)
            ('full', [p1, p2], [p1, p2], 4096 * 2 + 1000 + 2000, 2),
            ('partial', [p1, p2], [p2, p3], 4096 * 3 + 1000 + 2000, 1),
            ('zero', [p1, p2], [p3, p4], 4096 * 4 + 1000 + 2000, 0),
        )
        for name, c_pages, k_pages, expected_union, expected_overlap in cases:
            ctrl_obs = phase_obs(c_pages, 1000)
            cand_obs = phase_obs(k_pages, 2000)
            ctrl_ram = total_ram(ctrl_obs)
            cand_ram = total_ram(cand_obs)
            ctrl_rec = server_record('synthetic-control', ctrl_ram, ctrl_ram)
            cand_rec = server_record('synthetic-candidate', cand_ram, cand_ram)
            ctrl_lim = service_limits(ctrl_ram, ctrl_ram)
            cand_lim = service_limits(cand_ram, cand_ram)

            with self.subTest(case=name, boundary='exact'):
                budget = {
                    'max_cold_physical_ram_bytes': expected_union,
                    'max_steady_physical_ram_bytes': expected_union,
                }
                result = evaluate_pair(
                    ctrl_rec, ctrl_lim, cand_rec, cand_lim,
                    {'cold_start': ctrl_obs, 'steady_state': ctrl_obs},
                    {'cold_start': cand_obs, 'steady_state': cand_obs},
                    budget,
                )
                self.assertEqual(result['paired_status'], 'ready')
                self.assertEqual(result['control_only_status'], 'ready')
                self.assertEqual(result['paired_hold_reasons'], [])
                for phase in PHASES:
                    self.assertEqual(result['phases'][phase]['accounted_bytes'], expected_union)
                    self.assertEqual(result['phases'][phase]['shared_page_count'],
                                     expected_overlap if name != 'zero' else None)
                self.assert_no_identifiers(result)

            with self.subTest(case=name, boundary='one_byte_deficit'):
                budget = {
                    'max_cold_physical_ram_bytes': expected_union - 1,
                    'max_steady_physical_ram_bytes': expected_union,
                }
                result = evaluate_pair(
                    ctrl_rec, ctrl_lim, cand_rec, cand_lim,
                    {'cold_start': ctrl_obs, 'steady_state': ctrl_obs},
                    {'cold_start': cand_obs, 'steady_state': cand_obs},
                    budget,
                )
                self.assertEqual(result['paired_status'], 'hold')
                self.assertEqual(result['paired_hold_reasons'],
                                 ['insufficient_cold_start_physical_ram_bytes'])
                self.assertEqual(result['phases']['cold_start']['status'], 'hold')
                self.assertEqual(result['phases']['steady_state']['status'], 'ready')
                self.assertEqual(result['control_only_status'], 'ready')
                self.assert_no_identifiers(result)

    def test_different_offsets_in_same_backing_object_do_not_overlap(self):
        ctrl_page = shared_page('sentinel-page-off-0', 'sentinel-backing-same', 0, 4096)
        cand_page = shared_page('sentinel-page-off-4k', 'sentinel-backing-same', 4096, 4096)
        ctrl_obs = phase_obs([ctrl_page], 512)
        cand_obs = phase_obs([cand_page], 512)
        ctrl_ram, cand_ram = total_ram(ctrl_obs), total_ram(cand_obs)
        expected = 4096 + 4096 + 512 + 512
        budget = {
            'max_cold_physical_ram_bytes': expected,
            'max_steady_physical_ram_bytes': expected - 1,
        }
        result = evaluate_pair(
            server_record('synthetic-control', ctrl_ram, ctrl_ram),
            service_limits(ctrl_ram, ctrl_ram),
            server_record('synthetic-candidate', cand_ram, cand_ram),
            service_limits(cand_ram, cand_ram),
            {'cold_start': ctrl_obs, 'steady_state': ctrl_obs},
            {'cold_start': cand_obs, 'steady_state': cand_obs},
            budget,
        )
        self.assertEqual(result['paired_status'], 'hold')
        self.assertEqual(result['phases']['cold_start']['status'], 'ready')
        self.assertEqual(result['phases']['cold_start']['accounted_bytes'], expected)
        self.assertEqual(result['phases']['steady_state']['status'], 'hold')
        self.assertEqual(result['phases']['steady_state']['accounted_bytes'], expected)
        self.assertEqual(result['phases']['steady_state']['shared_page_count'], 0)
        self.assert_no_identifiers(result)

    def test_private_replacement_page_is_counted_separately(self):
        shared = shared_page('sentinel-page-base', 'sentinel-backing-a', 0, 4096)
        replacement = private_page(
            'sentinel-page-cow-1', 4096, offset_bytes=0)
        ctrl_obs = phase_obs([shared], 256)
        cand_obs = phase_obs([replacement], 256)
        ctrl_ram, cand_ram = total_ram(ctrl_obs), total_ram(cand_obs)
        expected = 4096 + 4096 + 256 + 256

        result = evaluate_pair(
            server_record('synthetic-control', ctrl_ram, ctrl_ram),
            service_limits(ctrl_ram, ctrl_ram),
            server_record('synthetic-candidate', cand_ram, cand_ram),
            service_limits(cand_ram, cand_ram),
            {'cold_start': ctrl_obs, 'steady_state': ctrl_obs},
            {'cold_start': cand_obs, 'steady_state': cand_obs},
            {
                'max_cold_physical_ram_bytes': expected - 1,
                'max_steady_physical_ram_bytes': expected,
            },
        )
        self.assertEqual(result['paired_status'], 'hold')
        self.assertEqual(result['phases']['cold_start']['status'], 'hold')
        self.assertEqual(result['phases']['cold_start']['shared_page_count'], 0)
        self.assertEqual(result['phases']['steady_state']['status'], 'ready')
        self.assertEqual(result['phases']['steady_state']['accounted_bytes'], expected)
        self.assert_no_identifiers(result)

    def test_matching_file_names_and_model_labels_alone_do_not_subtract_overlap(self):
        ctrl_obs = phase_obs([private_page('sentinel-page-label-a', 4096)], 128)
        cand_obs = phase_obs([private_page('sentinel-page-label-b', 4096)], 128)
        ctrl_ram, cand_ram = total_ram(ctrl_obs), total_ram(cand_obs)
        no_dedup = ctrl_ram + cand_ram

        result = evaluate_pair(
            server_record('synthetic-control', ctrl_ram, ctrl_ram),
            service_limits(ctrl_ram, ctrl_ram),
            server_record('synthetic-candidate', cand_ram, cand_ram),
            service_limits(cand_ram, cand_ram),
            {'cold_start': ctrl_obs, 'steady_state': ctrl_obs},
            {'cold_start': cand_obs, 'steady_state': cand_obs},
            {
                'max_cold_physical_ram_bytes': no_dedup - 1,
                'max_steady_physical_ram_bytes': no_dedup,
            },
        )
        self.assertEqual(result['paired_status'], 'hold')
        self.assertEqual(result['phases']['cold_start']['status'], 'hold')
        self.assertEqual(result['phases']['cold_start']['shared_page_count'], 0)
        self.assertEqual(result['phases']['steady_state']['accounting_basis'],
                         'conservative_upper_bound')
        self.assertEqual(result['phases']['steady_state']['accounted_bytes'], no_dedup)
        self.assert_no_identifiers(result)

    def test_individual_service_ram_limits_stay_intact_even_when_union_fits(self):
        shared = shared_page('sentinel-page-shared', 'sentinel-backing-shared', 0, 8192)
        ctrl_obs = phase_obs([shared], 1000)
        cand_obs = phase_obs([shared], 1000)
        ctrl_ram, cand_ram = total_ram(ctrl_obs), total_ram(cand_obs)
        union_bytes = 8192 + 1000 + 1000

        result = evaluate_pair(
            server_record('synthetic-control', ctrl_ram, ctrl_ram),
            service_limits(ctrl_ram, ctrl_ram),
            server_record('synthetic-candidate', cand_ram, cand_ram),
            service_limits(cand_ram - 1, cand_ram),
            {'cold_start': ctrl_obs, 'steady_state': ctrl_obs},
            {'cold_start': cand_obs, 'steady_state': cand_obs},
            {
                'max_cold_physical_ram_bytes': union_bytes + 5000,
                'max_steady_physical_ram_bytes': union_bytes + 5000,
            },
        )
        self.assertEqual(result['individual_statuses'],
                         {'control': 'ready', 'candidate': 'hold'})
        self.assertEqual(result['paired_status'], 'hold')
        self.assertIn('candidate_individual_hold', result['paired_hold_reasons'])
        self.assertEqual(result['control_only_status'], 'ready')
        self.assert_no_identifiers(result)

    def test_conservative_upper_bound_proves_fit_otherwise_withholds_on_uncertainty(self):
        ctrl_ram, cand_ram = 5000, 5000
        upper = ctrl_ram + cand_ram
        ctrl_rec = server_record('synthetic-control', ctrl_ram, ctrl_ram)
        cand_rec = server_record('synthetic-candidate', cand_ram, cand_ram)
        ctrl_lim = service_limits(ctrl_ram, ctrl_ram)
        cand_lim = service_limits(cand_ram, cand_ram)

        # Missing page observations still prove fit at exact upper bound.
        fit = evaluate_pair(
            ctrl_rec, ctrl_lim, cand_rec, cand_lim,
            {'cold_start': None, 'steady_state': None},
            {'cold_start': None, 'steady_state': None},
            {
                'max_cold_physical_ram_bytes': upper,
                'max_steady_physical_ram_bytes': upper,
            },
        )
        self.assertEqual(fit['paired_status'], 'ready')
        self.assertEqual(fit['control_only_status'], 'ready')
        for phase in PHASES:
            self.assertEqual(fit['phases'][phase]['accounting_basis'],
                             'conservative_upper_bound')
            self.assertEqual(fit['phases'][phase]['accounted_bytes'], upper)
        self.assert_no_identifiers(fit)

        # One-byte deficit with missing or incompatible observations withholds paired result.
        cases = (
            ('missing_observation', None, None),
            (
                'mismatched_epoch',
                phase_obs([shared_page('sentinel-page-e', 'sentinel-backing-e', 0, 4096)],
                          904, observation_epoch='sentinel-epoch-a'),
                phase_obs([shared_page('sentinel-page-e', 'sentinel-backing-e', 0, 4096)],
                          904, observation_epoch='sentinel-epoch-b'),
            ),
            (
                'mismatched_domain',
                phase_obs([shared_page('sentinel-page-d', 'sentinel-backing-d', 0, 4096)],
                          904, page_domain='sentinel-domain-a'),
                phase_obs([shared_page('sentinel-page-d', 'sentinel-backing-d', 0, 4096)],
                          904, page_domain='sentinel-domain-b'),
            ),
            (
                'contradictory_page_size',
                phase_obs([shared_page('sentinel-page-s', 'sentinel-backing-s', 0, 4096)], 904),
                phase_obs([shared_page('sentinel-page-s', 'sentinel-backing-s', 0, 4095)], 905),
            ),
            (
                'inconsistent_total',
                phase_obs([shared_page('sentinel-page-t', 'sentinel-backing-t', 0, 4096)], 100),
                phase_obs([shared_page('sentinel-page-t', 'sentinel-backing-t', 0, 4096)], 904),
            ),
        )
        for label, c_obs, k_obs in cases:
            with self.subTest(case=label):
                held = evaluate_pair(
                    ctrl_rec, ctrl_lim, cand_rec, cand_lim,
                    {'cold_start': c_obs, 'steady_state': None},
                    {'cold_start': k_obs, 'steady_state': None},
                    {
                        'max_cold_physical_ram_bytes': upper - 1,
                        'max_steady_physical_ram_bytes': upper,
                    },
                )
                self.assertEqual(held['paired_status'], 'hold')
                self.assertIn('uncertain_cold_start_overlap', held['paired_hold_reasons'])
                self.assertIsNone(held['phases']['cold_start']['accounted_bytes'])
                self.assertEqual(held['phases']['steady_state']['status'], 'ready')
                self.assertEqual(held['phases']['steady_state']['accounting_basis'],
                                 'conservative_upper_bound')
                self.assertEqual(held['control_only_status'], 'ready')
                self.assert_no_identifiers(held)

    def test_separate_cold_and_steady_accounting_preserves_distinct_results(self):
        cold_shared = shared_page('sentinel-page-cold', 'sentinel-backing-c', 0, 8192)
        steady_shared = shared_page('sentinel-page-steady', 'sentinel-backing-c', 0, 4096)
        ctrl_cold = phase_obs([cold_shared], 2000)
        cand_cold = phase_obs([cold_shared], 1000)
        ctrl_steady = phase_obs([steady_shared], 500)
        cand_steady = phase_obs([steady_shared], 500)

        ctrl_rec = server_record('synthetic-control', total_ram(ctrl_cold), total_ram(ctrl_steady))
        cand_rec = server_record('synthetic-candidate', total_ram(cand_cold), total_ram(cand_steady))
        ctrl_lim = service_limits(total_ram(ctrl_cold), total_ram(ctrl_steady))
        cand_lim = service_limits(total_ram(cand_cold), total_ram(cand_steady))

        cold_union = 8192 + 2000 + 1000
        steady_union = 4096 + 500 + 500

        # Cold fits by union, steady holds by one byte; caller data stays unchanged.
        before_ctrl, before_cand = deepcopy(ctrl_rec), deepcopy(cand_rec)
        result = evaluate_pair(
            ctrl_rec, ctrl_lim, cand_rec, cand_lim,
            {'cold_start': ctrl_cold, 'steady_state': ctrl_steady},
            {'cold_start': cand_cold, 'steady_state': cand_steady},
            {
                'max_cold_physical_ram_bytes': cold_union,
                'max_steady_physical_ram_bytes': steady_union - 1,
            },
        )
        self.assertEqual(result['paired_status'], 'hold')
        self.assertEqual(result['phases']['cold_start']['status'], 'ready')
        self.assertEqual(result['phases']['cold_start']['accounting_basis'], 'proven_page_union')
        self.assertEqual(result['phases']['cold_start']['accounted_bytes'], cold_union)
        self.assertEqual(result['phases']['steady_state']['status'], 'hold')
        self.assertEqual(result['phases']['steady_state']['accounted_bytes'], steady_union)
        self.assertEqual(result['control_only_status'], 'ready')
        self.assertEqual(ctrl_rec, before_ctrl)
        self.assertEqual(cand_rec, before_cand)
        self.assert_no_identifiers(result)

    def test_missing_server_ram_reading_holds_paired_and_control_only(self):
        ctrl_rec = server_record('synthetic-control', 5000, 4000)
        ctrl_rec['steady_state']['server_ram_bytes'] = None
        cand_rec = server_record('synthetic-candidate', 5000, 4000)
        result = evaluate_pair(
            ctrl_rec, service_limits(5000, 4000),
            cand_rec, service_limits(5000, 4000),
            {'cold_start': None, 'steady_state': None},
            {'cold_start': None, 'steady_state': None},
            {
                'max_cold_physical_ram_bytes': 20_000,
                'max_steady_physical_ram_bytes': 20_000,
            },
        )
        self.assertEqual(result['paired_status'], 'hold')
        self.assertEqual(result['control_only_status'], 'hold')
        self.assertIn('missing_steady_state_server_ram_bytes',
                      result['control_only_hold_reasons'])
        self.assertIn('uncertain_steady_state_overlap', result['paired_hold_reasons'])
        self.assert_no_identifiers(result)


if __name__ == '__main__':
    unittest.main()
