"""Synthetic execution-trace placement tests; no backend or host measurements."""

from copy import deepcopy
import itertools
import json
import re
import unittest

from measurement.schema import Invalid
from measurement.tests.server_execution import (
    CATEGORIES,
    KNOWN_DEVICES,
    MAX_COUNTER,
    MODEL_FIELDS,
    SUPPORT_ACTIVITIES,
    SUPPORT_FIELDS,
    SYNTHETIC_ID,
    apply_observed_placement,
    compare_with_execution,
    derive_observed_placement,
    model_observation,
    support_observation,
)
from measurement.tests.server_record import PHASE_FIELDS, SCHEMA, STEADY_FIELDS, compare


class EqualString(str):
    """String value that compares equal but is outside the closed contract."""


DECLARED_OPS = ('op-embed', 'op-attn', 'op-mlp', 'op-head')


def control_record(*, fixture_id='synthetic-control', configured='full', observed=None):
    return {
        'schema': SCHEMA,
        'fixture_id': fixture_id,
        'placement': {'configured': configured, 'observed': observed},
        'cold_start': {
            'duration_ms': 1200,
            'server_ram_bytes': 8_000_000_000,
            'accelerator_memory_bytes': 6_000_000_000,
            'available_headroom_bytes': 2_000_000_000,
            'storage_read_bytes': 90_000_000,
            'storage_write_bytes': 1_000_000,
            'throttling': False,
        },
        'steady_state': {
            'server_ram_bytes': 7_500_000_000,
            'accelerator_memory_bytes': 5_500_000_000,
            'available_headroom_bytes': 2_500_000_000,
            'storage_read_bytes': 0,
            'storage_write_bytes': 0,
            'throttling': False,
        },
    }


def limits(*, required_placement='accelerator'):
    return {
        'max_cold_start_ms': 2000,
        'max_cold_server_ram_bytes': 10_000_000_000,
        'max_cold_accelerator_memory_bytes': 8_000_000_000,
        'min_cold_headroom_bytes': 1_000_000_000,
        'max_cold_storage_read_bytes': 100_000_000,
        'max_cold_storage_write_bytes': 2_000_000,
        'max_steady_server_ram_bytes': 9_000_000_000,
        'max_steady_accelerator_memory_bytes': 7_000_000_000,
        'min_steady_headroom_bytes': 1_000_000_000,
        'max_steady_storage_read_bytes': 10_000_000,
        'max_steady_storage_write_bytes': 10_000_000,
        'allow_throttling': False,
        'required_placement': required_placement,
    }


def complete_trace(request_id, operations, device):
    return [model_observation(request_id, op, device) for op in operations]


def all_support_observations(request_id, operations, *, device='accelerator', layer_count=32):
    items = []
    for activity in ('allocation', 'transfer', 'cpu_orchestration'):
        items.append(support_observation(request_id, activity, device=device))
        for op in operations:
            items.append(support_observation(request_id, activity, device=device, operation=op))
    items.append(support_observation(
        request_id, 'configured_layer_count', device=device, layer_count=layer_count))
    for op in operations:
        items.append(support_observation(
            request_id, 'configured_layer_count', device=device, operation=op,
            layer_count=layer_count))
    return items


class ServerExecutionTests(unittest.TestCase):
    def test_public_constants_and_constructors(self):
        self.assertEqual(set(CATEGORIES), {'model', 'support'})
        self.assertEqual(
            set(SUPPORT_ACTIVITIES),
            {'allocation', 'transfer', 'configured_layer_count', 'cpu_orchestration'},
        )
        self.assertEqual(set(KNOWN_DEVICES), {'cpu', 'accelerator'})
        self.assertEqual(set(MODEL_FIELDS), {'request_id', 'category', 'operation', 'device'})
        self.assertEqual(
            set(SUPPORT_FIELDS),
            {'request_id', 'category', 'activity', 'operation', 'device', 'layer_count'},
        )
        self.assertEqual(MAX_COUNTER, 2**64 - 1)
        self.assertIsNotNone(re.fullmatch(SYNTHETIC_ID, 'req-001'))
        for bad_id in ('', '../escape', 'a/b', 'with space', 'req-001\n'):
            self.assertIsNone(re.fullmatch(SYNTHETIC_ID, bad_id))

        self.assertEqual(
            model_observation('req-1', 'op-embed', 'accelerator'),
            {
                'request_id': 'req-1',
                'category': 'model',
                'operation': 'op-embed',
                'device': 'accelerator',
            },
        )
        self.assertEqual(
            model_observation('req-1', 'op-embed', None),
            {
                'request_id': 'req-1',
                'category': 'model',
                'operation': 'op-embed',
                'device': None,
            },
        )
        self.assertEqual(
            support_observation('req-1', 'allocation'),
            {
                'request_id': 'req-1',
                'category': 'support',
                'activity': 'allocation',
                'operation': None,
                'device': None,
                'layer_count': None,
            },
        )
        self.assertEqual(
            support_observation(
                'req-1', 'configured_layer_count',
                device='accelerator', operation='op-attn', layer_count=24,
            ),
            {
                'request_id': 'req-1',
                'category': 'support',
                'activity': 'configured_layer_count',
                'operation': 'op-attn',
                'device': 'accelerator',
                'layer_count': 24,
            },
        )
        with self.assertRaises(TypeError):
            support_observation('req-1', 'allocation', 'accelerator')

    def test_complete_cpu_accelerator_and_mixed_traces(self):
        self.assertEqual(
            derive_observed_placement('req-cpu', DECLARED_OPS, complete_trace('req-cpu', DECLARED_OPS, 'cpu')),
            'cpu',
        )
        self.assertEqual(
            derive_observed_placement('req-accel', list(DECLARED_OPS),
                                      tuple(complete_trace('req-accel', DECLARED_OPS, 'accelerator'))),
            'accelerator',
        )

        # Mixed across different operations.
        mixed_across_ops = [
            model_observation('req-mixed-ops', 'op-embed', 'cpu'),
            model_observation('req-mixed-ops', 'op-attn', 'accelerator'),
            model_observation('req-mixed-ops', 'op-mlp', 'accelerator'),
            model_observation('req-mixed-ops', 'op-head', 'cpu'),
        ]
        self.assertEqual(
            derive_observed_placement('req-mixed-ops', DECLARED_OPS, mixed_across_ops),
            'mixed',
        )

        # Mixed across repeated invocations of the same operation.
        mixed_same_op = complete_trace('req-mixed-repeat', DECLARED_OPS, 'accelerator') + [
            model_observation('req-mixed-repeat', 'op-attn', 'cpu'),
        ]
        self.assertEqual(
            derive_observed_placement('req-mixed-repeat', DECLARED_OPS, mixed_same_op),
            'mixed',
        )

        # Single declared operation cases.
        single = ('op-only',)
        self.assertEqual(
            derive_observed_placement('req-1', single, [model_observation('req-1', 'op-only', 'cpu')]),
            'cpu',
        )
        self.assertEqual(
            derive_observed_placement('req-1', single, [model_observation('req-1', 'op-only', 'accelerator')]),
            'accelerator',
        )
        self.assertEqual(
            derive_observed_placement('req-1', single, [
                model_observation('req-1', 'op-only', 'cpu'),
                model_observation('req-1', 'op-only', 'accelerator'),
            ]),
            'mixed',
        )

    def test_permutation_invariance_and_determinism(self):
        ops = ('op-a', 'op-b', 'op-c')
        cases = (
            ('cpu', [
                model_observation('req-1', 'op-a', 'cpu'),
                model_observation('req-1', 'op-b', 'cpu'),
                model_observation('req-1', 'op-c', 'cpu'),
                support_observation('req-1', 'transfer', device='accelerator', operation='op-a'),
                model_observation('req-other', 'op-a', 'accelerator'),
            ]),
            ('accelerator', [
                model_observation('req-1', 'op-a', 'accelerator'),
                model_observation('req-1', 'op-b', 'accelerator'),
                model_observation('req-1', 'op-c', 'accelerator'),
                support_observation('req-1', 'cpu_orchestration', device='cpu', operation='op-b'),
                model_observation('req-other', 'op-b', 'cpu'),
            ]),
            ('mixed', [
                model_observation('req-1', 'op-a', 'cpu'),
                model_observation('req-1', 'op-b', 'accelerator'),
                model_observation('req-1', 'op-c', 'accelerator'),
                model_observation('req-1', 'op-a', 'accelerator'),
            ]),
            (None, [
                model_observation('req-1', 'op-a', 'accelerator'),
                model_observation('req-1', 'op-b', 'accelerator'),
                model_observation('req-other', 'op-c', 'accelerator'),
                support_observation('req-1', 'configured_layer_count', device='accelerator',
                                    operation='op-c', layer_count=16),
            ]),
        )
        for expected, trace in cases:
            with self.subTest(expected=expected):
                for perm in itertools.permutations(trace):
                    self.assertEqual(derive_observed_placement('req-1', ops, list(perm)), expected)
                for ops_perm in itertools.permutations(ops):
                    self.assertEqual(derive_observed_placement('req-1', ops_perm, trace), expected)
                # Repeated calls are deterministic.
                first = derive_observed_placement('req-1', ops, trace)
                second = derive_observed_placement('req-1', ops, deepcopy(trace))
                self.assertEqual(first, expected)
                self.assertEqual(first, second)

    def test_support_activities_alone_never_establish_placement(self):
        for activity in sorted(SUPPORT_ACTIVITIES):
            for device in ('accelerator', 'cpu', None):
                with self.subTest(activity=activity, device=device):
                    kwargs = {'device': device}
                    if activity == 'configured_layer_count':
                        kwargs['layer_count'] = len(DECLARED_OPS) + 8
                    # Request-level support activity.
                    single_support = [support_observation('req-1', activity, **kwargs)]
                    self.assertIsNone(
                        derive_observed_placement('req-1', DECLARED_OPS, single_support))
                    # Per-operation support activity covering every declared op.
                    per_op_support = [
                        support_observation('req-1', activity, operation=op, **kwargs)
                        for op in DECLARED_OPS
                    ]
                    self.assertIsNone(
                        derive_observed_placement('req-1', DECLARED_OPS, per_op_support))

        # All 4 support activities together targeting every declared op with layer_count >= len(ops).
        for device in ('accelerator', 'cpu'):
            with self.subTest(combined_device=device):
                combined = all_support_observations(
                    'req-1', DECLARED_OPS, device=device, layer_count=len(DECLARED_OPS) * 4)
                self.assertIsNone(derive_observed_placement('req-1', DECLARED_OPS, combined))

    def test_support_activities_do_not_distort_complete_model_traces(self):
        # CPU orchestration on CPU alongside complete accelerator model ops -> accelerator.
        accel_with_cpu_orch = (
            complete_trace('req-accel', DECLARED_OPS, 'accelerator')
            + [support_observation('req-accel', 'cpu_orchestration', device='cpu')]
            + [support_observation('req-accel', 'cpu_orchestration', device='cpu', operation=op)
               for op in DECLARED_OPS]
            + all_support_observations('req-accel', DECLARED_OPS, device='cpu', layer_count=64)
        )
        self.assertEqual(
            derive_observed_placement('req-accel', DECLARED_OPS, accel_with_cpu_orch),
            'accelerator',
        )

        # Accelerator allocation, transfer, and configured_layer_count alongside complete CPU ops -> cpu.
        cpu_with_accel_support = (
            complete_trace('req-cpu', DECLARED_OPS, 'cpu')
            + [support_observation('req-cpu', 'allocation', device='accelerator')]
            + [support_observation('req-cpu', 'transfer', device='accelerator', operation=op)
               for op in DECLARED_OPS]
            + [support_observation('req-cpu', 'configured_layer_count', device='accelerator',
                                   layer_count=len(DECLARED_OPS) + 32)]
            + [support_observation('req-cpu', 'configured_layer_count', device='accelerator',
                                   operation=op, layer_count=32)
               for op in DECLARED_OPS]
        )
        self.assertEqual(
            derive_observed_placement('req-cpu', DECLARED_OPS, cpu_with_accel_support),
            'cpu',
        )

    def test_repeated_operations_behavior(self):
        # Repeated same-device model operations preserve cpu or accelerator.
        for device in ('cpu', 'accelerator'):
            with self.subTest(repeated_device=device):
                trace = complete_trace('req-1', DECLARED_OPS, device) * 3
                self.assertEqual(derive_observed_placement('req-1', DECLARED_OPS, trace), device)

        # Repeated op on both cpu and accelerator yields mixed.
        for base, flip in (('accelerator', 'cpu'), ('cpu', 'accelerator')):
            with self.subTest(base=base, flip=flip):
                trace = complete_trace('req-1', DECLARED_OPS, base) + [
                    model_observation('req-1', 'op-mlp', flip),
                ]
                self.assertEqual(derive_observed_placement('req-1', DECLARED_OPS, trace), 'mixed')

        # Repeated subset with count >= len(declared_operations) still has incomplete coverage.
        subset_repeated = [
            model_observation('req-1', 'op-embed', 'accelerator'),
            model_observation('req-1', 'op-embed', 'accelerator'),
            model_observation('req-1', 'op-attn', 'accelerator'),
            model_observation('req-1', 'op-attn', 'accelerator'),
            model_observation('req-1', 'op-mlp', 'accelerator'),
        ]
        self.assertGreaterEqual(len(subset_repeated), len(DECLARED_OPS))
        self.assertIsNone(derive_observed_placement('req-1', DECLARED_OPS, subset_repeated))

        # Repeated op where one run is on accelerator (or cpu) and another run is on unknown device.
        for known in ('accelerator', 'cpu'):
            for unknown_device in (None, 'unknown', 'unclassified-device'):
                with self.subTest(known=known, unknown_device=unknown_device):
                    trace = complete_trace('req-1', DECLARED_OPS, known) + [
                        model_observation('req-1', 'op-attn', unknown_device),
                    ]
                    self.assertIsNone(derive_observed_placement('req-1', DECLARED_OPS, trace))

    def test_incomplete_coverage_returns_none(self):
        # Empty observations.
        self.assertIsNone(derive_observed_placement('req-1', DECLARED_OPS, []))
        self.assertIsNone(derive_observed_placement('req-1', DECLARED_OPS, ()))

        # Missing any single declared operation from cpu, accelerator, or mixed trace.
        mixed_base = [
            model_observation('req-1', 'op-embed', 'cpu'),
            model_observation('req-1', 'op-attn', 'accelerator'),
            model_observation('req-1', 'op-mlp', 'cpu'),
            model_observation('req-1', 'op-head', 'accelerator'),
        ]
        bases = (
            ('cpu', complete_trace('req-1', DECLARED_OPS, 'cpu')),
            ('accelerator', complete_trace('req-1', DECLARED_OPS, 'accelerator')),
            ('mixed', mixed_base),
        )
        for label, full_trace in bases:
            for omit_index in range(len(DECLARED_OPS)):
                with self.subTest(trace=label, omitted=DECLARED_OPS[omit_index]):
                    incomplete = full_trace[:omit_index] + full_trace[omit_index + 1:]
                    self.assertIsNone(derive_observed_placement('req-1', DECLARED_OPS, incomplete))

        # Undeclared model operation replacing a declared operation.
        replaced = complete_trace('req-1', DECLARED_OPS[:-1], 'accelerator') + [
            model_observation('req-1', 'op-undeclared', 'accelerator'),
        ]
        self.assertIsNone(derive_observed_placement('req-1', DECLARED_OPS, replaced))

        # Undeclared model operation added alongside all declared operations.
        for label, full_trace in bases:
            for extra_device in ('cpu', 'accelerator', None, 'unclassified-device'):
                with self.subTest(trace=label, extra_device=extra_device):
                    with_extra = full_trace + [
                        model_observation('req-1', 'op-undeclared', extra_device),
                    ]
                    self.assertIsNone(derive_observed_placement('req-1', DECLARED_OPS, with_extra))

    def test_unknown_devices_on_target_model_ops_return_none(self):
        for unknown_device in (None, 'unknown', 'unclassified-device'):
            with self.subTest(unknown_device=unknown_device, case='all_unknown'):
                trace = complete_trace('req-1', DECLARED_OPS, unknown_device)
                self.assertIsNone(derive_observed_placement('req-1', DECLARED_OPS, trace))

            for other_device in ('cpu', 'accelerator'):
                with self.subTest(unknown_device=unknown_device, case=f'with_{other_device}'):
                    trace = complete_trace('req-1', DECLARED_OPS[:-1], other_device) + [
                        model_observation('req-1', DECLARED_OPS[-1], unknown_device),
                    ]
                    self.assertIsNone(derive_observed_placement('req-1', DECLARED_OPS, trace))

            with self.subTest(unknown_device=unknown_device, case='with_mixed'):
                trace = [
                    model_observation('req-1', 'op-embed', 'cpu'),
                    model_observation('req-1', 'op-attn', 'accelerator'),
                    model_observation('req-1', 'op-mlp', 'cpu'),
                    model_observation('req-1', 'op-head', unknown_device),
                ]
                self.assertIsNone(derive_observed_placement('req-1', DECLARED_OPS, trace))

    def test_unknown_devices_on_support_or_other_request_do_not_block_derivation(self):
        noise = [
            support_observation('req-1', 'allocation', device=None, operation='op-embed'),
            support_observation('req-1', 'transfer', device='unknown', operation='op-attn'),
            support_observation('req-1', 'cpu_orchestration', device='unclassified-device', operation='op-mlp'),
            support_observation('req-1', 'configured_layer_count', device='unclassified-device', layer_count=12),
            model_observation('req-other', 'op-embed', None),
            model_observation('req-other', 'op-attn', 'unknown'),
            model_observation('req-other', 'op-mlp', 'unclassified-device'),
            model_observation('req-other', 'op-undeclared', 'unclassified-device'),
        ]
        self.assertEqual(
            derive_observed_placement('req-1', DECLARED_OPS,
                                      complete_trace('req-1', DECLARED_OPS, 'cpu') + noise),
            'cpu',
        )
        self.assertEqual(
            derive_observed_placement('req-1', DECLARED_OPS,
                                      complete_trace('req-1', DECLARED_OPS, 'accelerator') + noise),
            'accelerator',
        )
        mixed = [
            model_observation('req-1', 'op-embed', 'cpu'),
            model_observation('req-1', 'op-attn', 'accelerator'),
            model_observation('req-1', 'op-mlp', 'accelerator'),
            model_observation('req-1', 'op-head', 'cpu'),
        ]
        self.assertEqual(derive_observed_placement('req-1', DECLARED_OPS, mixed + noise), 'mixed')

    def test_other_request_evidence_is_isolated(self):
        # Trace containing only another request's complete ops.
        for device in ('cpu', 'accelerator'):
            with self.subTest(other_only=device):
                other_trace = complete_trace('req-other', DECLARED_OPS, device)
                self.assertIsNone(derive_observed_placement('req-target', DECLARED_OPS, other_trace))

        # Missing declared op present only on another request.
        split_across_requests = (
            complete_trace('req-target', DECLARED_OPS[:-1], 'accelerator')
            + [model_observation('req-other', DECLARED_OPS[-1], 'accelerator')]
        )
        self.assertIsNone(
            derive_observed_placement('req-target', DECLARED_OPS, split_across_requests))

        # Complete CPU trace for target + accelerator trace for another request -> target stays cpu.
        cpu_plus_other_accel = (
            complete_trace('req-target', DECLARED_OPS, 'cpu')
            + complete_trace('req-other', DECLARED_OPS, 'accelerator')
        )
        self.assertEqual(
            derive_observed_placement('req-target', DECLARED_OPS, cpu_plus_other_accel),
            'cpu',
        )

        # Complete accelerator trace for target + CPU or unknown-device trace for another request -> accelerator.
        accel_plus_other_cpu = (
            complete_trace('req-target', DECLARED_OPS, 'accelerator')
            + complete_trace('req-other', DECLARED_OPS, 'cpu')
        )
        self.assertEqual(
            derive_observed_placement('req-target', DECLARED_OPS, accel_plus_other_cpu),
            'accelerator',
        )
        accel_plus_other_unknown = (
            complete_trace('req-target', DECLARED_OPS, 'accelerator')
            + complete_trace('req-other', DECLARED_OPS, 'unclassified-device')
            + [model_observation('req-other', 'op-undeclared', None)]
        )
        self.assertEqual(
            derive_observed_placement('req-target', DECLARED_OPS, accel_plus_other_unknown),
            'accelerator',
        )

        # Interleaved multi-request trace derives each request's placement independently.
        interleaved = [
            model_observation('req-a', 'op-embed', 'cpu'),
            model_observation('req-b', 'op-embed', 'accelerator'),
            support_observation('req-a', 'allocation', device='accelerator'),
            model_observation('req-c', 'op-embed', 'cpu'),
            model_observation('req-b', 'op-attn', 'accelerator'),
            model_observation('req-d', 'op-embed', 'accelerator'),
            model_observation('req-a', 'op-attn', 'cpu'),
            model_observation('req-c', 'op-attn', 'accelerator'),
            support_observation('req-b', 'cpu_orchestration', device='cpu'),
            model_observation('req-a', 'op-mlp', 'cpu'),
            model_observation('req-b', 'op-mlp', 'accelerator'),
            model_observation('req-c', 'op-mlp', 'accelerator'),
            model_observation('req-d', 'op-attn', 'unknown'),
            model_observation('req-a', 'op-head', 'cpu'),
            model_observation('req-b', 'op-head', 'accelerator'),
            model_observation('req-c', 'op-head', 'cpu'),
        ]
        self.assertEqual(derive_observed_placement('req-a', DECLARED_OPS, interleaved), 'cpu')
        self.assertEqual(derive_observed_placement('req-b', DECLARED_OPS, interleaved), 'accelerator')
        self.assertEqual(derive_observed_placement('req-c', DECLARED_OPS, interleaved), 'mixed')
        self.assertIsNone(derive_observed_placement('req-d', DECLARED_OPS, interleaved))
        self.assertIsNone(derive_observed_placement('req-absent', DECLARED_OPS, interleaved))

    def test_silently_cpu_executed_control_holds_with_contradictory_and_mismatch(self):
        # Even if the input fixture originally claimed observed='accelerator', derived CPU wins.
        fixture = control_record(fixture_id='synthetic-control', configured='full', observed='accelerator')
        trace = (
            [
                support_observation('req-ctrl', 'allocation', device='accelerator'),
                support_observation('req-ctrl', 'transfer', device='accelerator', operation='op-embed'),
                support_observation('req-ctrl', 'configured_layer_count', device='accelerator', layer_count=48),
            ]
            + complete_trace('req-ctrl', DECLARED_OPS, 'cpu')
        )

        applied = apply_observed_placement(fixture, 'req-ctrl', DECLARED_OPS, trace)
        self.assertEqual(applied['placement'], {'configured': 'full', 'observed': 'cpu'})
        self.assertEqual(fixture['placement']['observed'], 'accelerator')

        cap_accel = limits(required_placement='accelerator')
        result_accel = compare_with_execution(fixture, cap_accel, 'req-ctrl', DECLARED_OPS, trace)
        self.assertEqual(result_accel, compare(applied, cap_accel))
        self.assertEqual(result_accel['status'], 'hold')
        self.assertEqual(result_accel['placement'], {'configured': 'full', 'observed': 'cpu'})
        self.assertEqual(
            result_accel['hold_reasons'],
            ['contradictory_placement', 'required_placement_mismatch'],
        )

        cap_none = limits(required_placement=None)
        result_none = compare_with_execution(fixture, cap_none, 'req-ctrl', DECLARED_OPS, trace)
        self.assertEqual(result_none, compare(applied, cap_none))
        self.assertEqual(result_none['status'], 'hold')
        self.assertEqual(result_none['hold_reasons'], ['contradictory_placement'])

    def test_incomplete_evidence_holds_with_missing_observed_placement(self):
        cases = (
            ('missing_op', complete_trace('req-1', DECLARED_OPS[:-1], 'accelerator')),
            ('support_only', all_support_observations('req-1', DECLARED_OPS, device='accelerator', layer_count=64)),
            ('other_request_only', complete_trace('req-other', DECLARED_OPS, 'accelerator')),
            ('unknown_device_none', complete_trace('req-1', DECLARED_OPS[:-1], 'accelerator')
             + [model_observation('req-1', DECLARED_OPS[-1], None)]),
            ('unknown_device_label', complete_trace('req-1', DECLARED_OPS[:-1], 'accelerator')
             + [model_observation('req-1', DECLARED_OPS[-1], 'unclassified-device')]),
            ('undeclared_op', complete_trace('req-1', DECLARED_OPS, 'accelerator')
             + [model_observation('req-1', 'op-extra', 'accelerator')]),
        )
        for name, trace in cases:
            for initial_observed in (None, 'accelerator'):
                for req_place in ('accelerator', None):
                    with self.subTest(case=name, initial_observed=initial_observed, required=req_place):
                        fixture = control_record(configured='full', observed=initial_observed)
                        cap = limits(required_placement=req_place)
                        applied = apply_observed_placement(fixture, 'req-1', DECLARED_OPS, trace)
                        self.assertIsNone(applied['placement']['observed'])
                        result = compare_with_execution(fixture, cap, 'req-1', DECLARED_OPS, trace)
                        self.assertEqual(result, compare(applied, cap))
                        self.assertEqual(result['status'], 'hold')
                        self.assertIsNone(result['placement']['observed'])
                        self.assertEqual(result['hold_reasons'], ['missing_observed_placement'])

    def test_matching_controls_pass_ready(self):
        # Full-offload accelerator control with support noise, repeated ops, and other-request noise.
        full_fixture = control_record(fixture_id='synthetic-control', configured='full', observed=None)
        full_trace = (
            complete_trace('req-full', DECLARED_OPS, 'accelerator')
            + [model_observation('req-full', 'op-attn', 'accelerator')]
            + [support_observation('req-full', 'cpu_orchestration', device='cpu', operation='op-embed')]
            + [support_observation('req-full', 'allocation', device='accelerator')]
            + [support_observation('req-full', 'transfer', device='accelerator', operation='op-head')]
            + [support_observation('req-full', 'configured_layer_count', device='accelerator', layer_count=32)]
            + complete_trace('req-other', DECLARED_OPS, 'cpu')
            + [model_observation('req-other-2', 'op-embed', 'unclassified-device')]
        )
        full_result = compare_with_execution(
            full_fixture, limits(required_placement='accelerator'),
            'req-full', DECLARED_OPS, full_trace,
        )
        self.assertEqual(full_result['status'], 'ready')
        self.assertEqual(full_result['hold_reasons'], [])
        self.assertEqual(full_result['placement'], {'configured': 'full', 'observed': 'accelerator'})

        # None-offload CPU control with accelerator support noise.
        cpu_fixture = control_record(fixture_id='synthetic-control', configured='none', observed=None)
        cpu_trace = (
            complete_trace('req-cpu', DECLARED_OPS, 'cpu')
            + all_support_observations('req-cpu', DECLARED_OPS, device='accelerator', layer_count=16)
        )
        cpu_result = compare_with_execution(
            cpu_fixture, limits(required_placement='cpu'),
            'req-cpu', DECLARED_OPS, cpu_trace,
        )
        self.assertEqual(cpu_result['status'], 'ready')
        self.assertEqual(cpu_result['hold_reasons'], [])
        self.assertEqual(cpu_result['placement'], {'configured': 'none', 'observed': 'cpu'})

        # Partial-offload mixed control.
        mixed_fixture = control_record(fixture_id='synthetic-control', configured='partial', observed=None)
        mixed_trace = [
            model_observation('req-partial', 'op-embed', 'cpu'),
            model_observation('req-partial', 'op-attn', 'accelerator'),
            model_observation('req-partial', 'op-mlp', 'accelerator'),
            model_observation('req-partial', 'op-head', 'cpu'),
        ]
        mixed_result = compare_with_execution(
            mixed_fixture, limits(required_placement='mixed'),
            'req-partial', DECLARED_OPS, mixed_trace,
        )
        self.assertEqual(mixed_result['status'], 'ready')
        self.assertEqual(mixed_result['hold_reasons'], [])
        self.assertEqual(mixed_result['placement'], {'configured': 'partial', 'observed': 'mixed'})

    def test_inputs_are_never_mutated_and_missing_record_holds_after_validation(self):
        fixture = control_record(configured='full', observed='cpu')
        cap = limits(required_placement='accelerator')
        ops = list(DECLARED_OPS)
        trace = complete_trace('req-1', ops, 'accelerator') + [
            support_observation('req-1', 'cpu_orchestration', device='cpu'),
        ]
        orig_fixture = deepcopy(fixture)
        orig_cap = deepcopy(cap)
        orig_ops = deepcopy(ops)
        orig_trace = deepcopy(trace)

        self.assertEqual(derive_observed_placement('req-1', ops, trace), 'accelerator')
        self.assertEqual(ops, orig_ops)
        self.assertEqual(trace, orig_trace)

        applied = apply_observed_placement(fixture, 'req-1', ops, trace)
        self.assertEqual(fixture, orig_fixture)
        self.assertEqual(ops, orig_ops)
        self.assertEqual(trace, orig_trace)
        # Mutating returned record must not affect caller record.
        applied['placement']['observed'] = 'mixed'
        applied['cold_start']['duration_ms'] = 99999
        applied['steady_state']['server_ram_bytes'] = 12345
        self.assertEqual(fixture, orig_fixture)

        summary = compare_with_execution(fixture, cap, 'req-1', ops, trace)
        self.assertEqual(summary['status'], 'ready')
        self.assertEqual(fixture, orig_fixture)
        self.assertEqual(cap, orig_cap)
        self.assertEqual(ops, orig_ops)
        self.assertEqual(trace, orig_trace)

        # Missing record holds with server_record_missing without mutating inputs.
        missing_summary = compare_with_execution(None, cap, 'req-1', ops, trace)
        self.assertEqual(missing_summary['status'], 'hold')
        self.assertEqual(missing_summary['hold_reasons'], ['server_record_missing'])
        self.assertIsNone(missing_summary['fixture_id'])
        self.assertIsNone(missing_summary['placement'])
        self.assertIsNone(missing_summary['cold_start'])
        self.assertIsNone(missing_summary['steady_state'])
        self.assertEqual(cap, orig_cap)
        self.assertEqual(ops, orig_ops)
        self.assertEqual(trace, orig_trace)

        # Missing record still validates limits and trace.
        bad_cap = limits()
        bad_cap['required_placement'] = 'sentinel-bad-limit'
        with self.assertRaises(Invalid) as raised:
            compare_with_execution(None, bad_cap, 'req-1', ops, trace)
        self.assertEqual(str(raised.exception), 'invalid_required_placement')
        self.assertNotIn('sentinel-bad-limit', str(raised.exception))

        with self.assertRaises(Invalid) as raised:
            compare_with_execution(None, cap, 'sentinel bad req', ops, trace)
        self.assertEqual(str(raised.exception), 'invalid_request_id')
        self.assertNotIn('sentinel', str(raised.exception))

        with self.assertRaises(Invalid) as raised:
            compare_with_execution(None, cap, 'req-1', [], trace)
        self.assertEqual(str(raised.exception), 'invalid_declared_operations')

        with self.assertRaises(Invalid) as raised:
            compare_with_execution(None, cap, 'req-1', ops, [{'category': 'sentinel-cat'}])
        self.assertIn(str(raised.exception), {'invalid_category', 'invalid_fields'})
        self.assertNotIn('sentinel-cat', str(raised.exception))

    def test_privacy_and_closed_server_record_schema(self):
        sentinel_req = 'sentinel-req-alpha'
        sentinel_other = 'sentinel-req-other'
        sentinel_ops = ('sentinel-op-one', 'sentinel-op-two')
        sentinel_extra_op = 'sentinel-op-extra'
        sentinel_device = 'sentinel-device-xyz'

        traces = (
            ('cpu', complete_trace(sentinel_req, sentinel_ops, 'cpu')
             + all_support_observations(sentinel_req, sentinel_ops, device='accelerator', layer_count=16)),
            ('accelerator', complete_trace(sentinel_req, sentinel_ops, 'accelerator')
             + [support_observation(sentinel_req, 'cpu_orchestration', device='cpu', operation=sentinel_ops[0])]
             + [model_observation(sentinel_other, sentinel_ops[0], sentinel_device)]),
            ('mixed', [
                model_observation(sentinel_req, sentinel_ops[0], 'cpu'),
                model_observation(sentinel_req, sentinel_ops[1], 'accelerator'),
            ]),
            ('unknown', [
                model_observation(sentinel_req, sentinel_ops[0], 'accelerator'),
                model_observation(sentinel_req, sentinel_ops[1], sentinel_device),
                model_observation(sentinel_req, sentinel_extra_op, 'accelerator'),
            ]),
        )
        forbidden_tokens = (
            'sentinel-',
            sentinel_req,
            sentinel_other,
            sentinel_ops[0],
            sentinel_ops[1],
            sentinel_extra_op,
            sentinel_device,
            'allocation',
            'transfer',
            'configured_layer_count',
            'cpu_orchestration',
            'request_id',
            'operation',
            'layer_count',
            'observations',
        )
        for label, trace in traces:
            with self.subTest(trace=label):
                fixture = control_record(configured='full', observed=None)
                cap = limits(required_placement='accelerator')
                derived = apply_observed_placement(fixture, sentinel_req, sentinel_ops, trace)
                summary = compare_with_execution(fixture, cap, sentinel_req, sentinel_ops, trace)

                # Closed schema check.
                self.assertEqual(derived['schema'], 'lab/server-record/1.0.0')
                self.assertEqual(
                    set(derived),
                    {'schema', 'fixture_id', 'placement', 'cold_start', 'steady_state'},
                )
                self.assertEqual(set(derived['placement']), {'configured', 'observed'})
                self.assertEqual(set(derived['cold_start']), set(PHASE_FIELDS))
                self.assertEqual(set(derived['steady_state']), set(STEADY_FIELDS))

                serialized = '\n'.join((
                    str(derived),
                    json.dumps(derived),
                    str(summary),
                    json.dumps(summary),
                ))
                for token in forbidden_tokens:
                    self.assertNotIn(token, serialized)

    def test_invalid_exceptions_never_echo_caller_sentinels(self):
        cases = (
            ('invalid_request_id', lambda: model_observation('sentinel-leak bad', 'op-1', 'cpu')),
            ('invalid_operation', lambda: model_observation('req-1', '../sentinel-leak', 'cpu')),
            ('invalid_device', lambda: model_observation('req-1', 'op-1', 'sentinel-leak bad')),
            ('invalid_support_activity', lambda: support_observation('req-1', 'sentinel-leak')),
            ('invalid_layer_count', lambda: support_observation(
                'req-1', 'configured_layer_count', layer_count='sentinel-leak')),
            ('invalid_category', lambda: derive_observed_placement(
                'req-1', ('op-1',), [{
                    'request_id': 'req-1', 'category': 'sentinel-leak',
                    'operation': 'op-1', 'device': 'cpu',
                }])),
            ('invalid_fields', lambda: derive_observed_placement(
                'req-1', ('op-1',), [{
                    **model_observation('req-1', 'op-1', 'cpu'),
                    'sentinel-leak': 'value',
                }])),
            ('unexpected_fixture_id', lambda: apply_observed_placement(
                control_record(fixture_id='sentinel-leak'), 'req-1', ('op-1',), [])),
        )
        for expected_code, fn in cases:
            with self.subTest(expected_code=expected_code):
                with self.assertRaises(Invalid) as raised:
                    fn()
                self.assertEqual(str(raised.exception), expected_code)
                self.assertNotIn('sentinel-leak', str(raised.exception))

    def test_equal_string_rejected_for_every_key_and_string_value(self):
        # String values in constructors.
        with self.assertRaises(Invalid) as raised:
            model_observation(EqualString('req-1'), 'op-1', 'cpu')
        self.assertEqual(str(raised.exception), 'invalid_request_id')

        with self.assertRaises(Invalid) as raised:
            model_observation('req-1', EqualString('op-1'), 'cpu')
        self.assertEqual(str(raised.exception), 'invalid_operation')

        for dev in ('cpu', 'accelerator', 'unknown'):
            with self.subTest(model_device=dev):
                with self.assertRaises(Invalid) as raised:
                    model_observation('req-1', 'op-1', EqualString(dev))
                self.assertEqual(str(raised.exception), 'invalid_device')

        with self.assertRaises(Invalid) as raised:
            support_observation(EqualString('req-1'), 'allocation')
        self.assertEqual(str(raised.exception), 'invalid_request_id')

        for activity in sorted(SUPPORT_ACTIVITIES):
            kwargs = {'layer_count': 1} if activity == 'configured_layer_count' else {}
            with self.subTest(support_activity=activity):
                with self.assertRaises(Invalid) as raised:
                    support_observation('req-1', EqualString(activity), **kwargs)
                self.assertEqual(str(raised.exception), 'invalid_support_activity')

        with self.assertRaises(Invalid) as raised:
            support_observation('req-1', 'allocation', device=EqualString('accelerator'))
        self.assertEqual(str(raised.exception), 'invalid_device')

        with self.assertRaises(Invalid) as raised:
            support_observation('req-1', 'allocation', operation=EqualString('op-1'))
        self.assertEqual(str(raised.exception), 'invalid_operation')

        # String values passed to derive / apply / compare_with_execution.
        valid_trace = [model_observation('req-1', 'op-1', 'cpu')]
        with self.assertRaises(Invalid) as raised:
            derive_observed_placement(EqualString('req-1'), ('op-1',), valid_trace)
        self.assertEqual(str(raised.exception), 'invalid_request_id')

        with self.assertRaises(Invalid) as raised:
            apply_observed_placement(control_record(), EqualString('req-1'), ('op-1',), valid_trace)
        self.assertEqual(str(raised.exception), 'invalid_request_id')

        with self.assertRaises(Invalid) as raised:
            compare_with_execution(control_record(), limits(), EqualString('req-1'), ('op-1',), valid_trace)
        self.assertEqual(str(raised.exception), 'invalid_request_id')

        with self.assertRaises(Invalid) as raised:
            derive_observed_placement('req-1', (EqualString('op-1'),), valid_trace)
        self.assertIn(str(raised.exception), {'invalid_declared_operations', 'invalid_operation'})

        # EqualString values in raw observation dicts.
        raw_value_cases = (
            ({'request_id': EqualString('req-1'), 'category': 'model', 'operation': 'op-1', 'device': 'cpu'},
             'invalid_request_id'),
            ({'request_id': 'req-1', 'category': EqualString('model'), 'operation': 'op-1', 'device': 'cpu'},
             'invalid_category'),
            ({'request_id': 'req-1', 'category': 'model', 'operation': EqualString('op-1'), 'device': 'cpu'},
             'invalid_operation'),
            ({'request_id': 'req-1', 'category': 'model', 'operation': 'op-1', 'device': EqualString('cpu')},
             'invalid_device'),
            ({'request_id': EqualString('req-1'), 'category': 'support', 'activity': 'allocation',
              'operation': None, 'device': None, 'layer_count': None},
             'invalid_request_id'),
            ({'request_id': 'req-1', 'category': EqualString('support'), 'activity': 'allocation',
              'operation': None, 'device': None, 'layer_count': None},
             'invalid_category'),
            ({'request_id': 'req-1', 'category': 'support', 'activity': EqualString('allocation'),
              'operation': None, 'device': None, 'layer_count': None},
             'invalid_support_activity'),
            ({'request_id': 'req-1', 'category': 'support', 'activity': 'allocation',
              'operation': EqualString('op-1'), 'device': None, 'layer_count': None},
             'invalid_operation'),
            ({'request_id': 'req-1', 'category': 'support', 'activity': 'allocation',
              'operation': None, 'device': EqualString('cpu'), 'layer_count': None},
             'invalid_device'),
        )
        for bad_obs, expected_code in raw_value_cases:
            with self.subTest(raw_value=expected_code, obs=bad_obs):
                with self.assertRaises(Invalid) as raised:
                    derive_observed_placement('req-1', ('op-1',), [bad_obs])
                self.assertEqual(str(raised.exception), expected_code)

        # EqualString dict keys for EVERY field in model and support observations.
        base_model = model_observation('req-1', 'op-1', 'cpu')
        for key in tuple(base_model):
            with self.subTest(model_key=key):
                bad = deepcopy(base_model)
                bad[EqualString(key)] = bad.pop(key)
                with self.assertRaises(Invalid) as raised:
                    derive_observed_placement('req-1', ('op-1',), [bad])
                self.assertEqual(str(raised.exception), 'invalid_fields')

        base_support = support_observation('req-1', 'configured_layer_count', layer_count=4)
        for key in tuple(base_support):
            with self.subTest(support_key=key):
                bad = deepcopy(base_support)
                bad[EqualString(key)] = bad.pop(key)
                with self.assertRaises(Invalid) as raised:
                    derive_observed_placement('req-1', ('op-1',), [bad])
                self.assertEqual(str(raised.exception), 'invalid_fields')

    def test_layer_count_boundaries_and_activity_rules(self):
        # Valid boundaries for configured_layer_count.
        for valid_count in (0, 1, 2**64 - 1):
            with self.subTest(valid_count=valid_count):
                obs = support_observation('req-1', 'configured_layer_count', layer_count=valid_count)
                self.assertEqual(obs['layer_count'], valid_count)
                self.assertIsNone(derive_observed_placement('req-1', ('op-1',), [obs]))

        # Invalid values for configured_layer_count (including bool, negative, overflow, None).
        for bad_count in (None, True, False, -1, 2**64, 1.0, '1', [1]):
            with self.subTest(configured_bad_count=bad_count):
                with self.assertRaises(Invalid) as raised:
                    support_observation('req-1', 'configured_layer_count', layer_count=bad_count)
                self.assertEqual(str(raised.exception), 'invalid_layer_count')

                raw = {
                    'request_id': 'req-1',
                    'category': 'support',
                    'activity': 'configured_layer_count',
                    'operation': None,
                    'device': 'accelerator',
                    'layer_count': bad_count,
                }
                with self.assertRaises(Invalid) as raised:
                    derive_observed_placement('req-1', ('op-1',), [raw])
                self.assertEqual(str(raised.exception), 'invalid_layer_count')

        # layer_count must be None for all other support activities.
        for activity in ('allocation', 'transfer', 'cpu_orchestration'):
            obs = support_observation('req-1', activity, layer_count=None)
            self.assertIsNone(obs['layer_count'])
            for bad_count in (0, 1, 2**64 - 1, True, False, -1, '0'):
                with self.subTest(activity=activity, bad_count=bad_count):
                    with self.assertRaises(Invalid) as raised:
                        support_observation('req-1', activity, layer_count=bad_count)
                    self.assertEqual(str(raised.exception), 'invalid_layer_count')

                    raw = {
                        'request_id': 'req-1',
                        'category': 'support',
                        'activity': activity,
                        'operation': None,
                        'device': None,
                        'layer_count': bad_count,
                    }
                    with self.assertRaises(Invalid) as raised:
                        derive_observed_placement('req-1', ('op-1',), [raw])
                    self.assertEqual(str(raised.exception), 'invalid_layer_count')

    def test_declared_operations_and_container_validation(self):
        valid_trace = [model_observation('req-1', 'op-1', 'cpu')]

        # Empty, duplicate, and bad container types for declared_operations.
        bad_declared = (
            [],
            (),
            ['op-1', 'op-1'],
            ('op-1', 'op-2', 'op-1'),
            None,
            'op-1',
            b'op-1',
            {'op-1': True},
            123,
            (op for op in ('op-1',)),
        )
        for bad in bad_declared:
            with self.subTest(declared_operations=bad):
                with self.assertRaises(Invalid) as raised:
                    derive_observed_placement('req-1', bad, valid_trace)
                self.assertEqual(str(raised.exception), 'invalid_declared_operations')

        # Bad container types for observations.
        bad_observations = (
            None,
            'obs',
            b'obs',
            model_observation('req-1', 'op-1', 'cpu'),
            123,
            (obs for obs in valid_trace),
        )
        for bad in bad_observations:
            with self.subTest(observations=bad):
                with self.assertRaises(Invalid) as raised:
                    derive_observed_placement('req-1', ('op-1',), bad)
                self.assertEqual(str(raised.exception), 'invalid_observations')

        # Non-dict elements inside observations.
        for bad_item in (None, 'obs', 123, True, list(model_observation('req-1', 'op-1', 'cpu').items())):
            with self.subTest(bad_item=bad_item):
                with self.assertRaises(Invalid) as raised:
                    derive_observed_placement('req-1', ('op-1',), [bad_item])
                self.assertIn(str(raised.exception), {'invalid_observation', 'invalid_fields'})

    def test_observation_field_closure_and_category_validation(self):
        base_model = model_observation('req-1', 'op-1', 'cpu')
        for missing in ('request_id', 'operation', 'device'):
            with self.subTest(model_missing=missing):
                bad = deepcopy(base_model)
                del bad[missing]
                with self.assertRaises(Invalid) as raised:
                    derive_observed_placement('req-1', ('op-1',), [bad])
                self.assertEqual(str(raised.exception), 'invalid_fields')

        model_no_cat = deepcopy(base_model)
        del model_no_cat['category']
        with self.assertRaises(Invalid) as raised:
            derive_observed_placement('req-1', ('op-1',), [model_no_cat])
        self.assertIn(str(raised.exception), {'invalid_fields', 'invalid_category'})

        for extra_key, extra_val in (('extra', 'x'), ('activity', 'allocation'), ('layer_count', None)):
            with self.subTest(model_extra=extra_key):
                bad = deepcopy(base_model)
                bad[extra_key] = extra_val
                with self.assertRaises(Invalid) as raised:
                    derive_observed_placement('req-1', ('op-1',), [bad])
                self.assertEqual(str(raised.exception), 'invalid_fields')

        base_support = support_observation('req-1', 'allocation')
        for missing in ('request_id', 'activity', 'operation', 'device', 'layer_count'):
            with self.subTest(support_missing=missing):
                bad = deepcopy(base_support)
                del bad[missing]
                with self.assertRaises(Invalid) as raised:
                    derive_observed_placement('req-1', ('op-1',), [bad])
                self.assertEqual(str(raised.exception), 'invalid_fields')

        support_no_cat = deepcopy(base_support)
        del support_no_cat['category']
        with self.assertRaises(Invalid) as raised:
            derive_observed_placement('req-1', ('op-1',), [support_no_cat])
        self.assertIn(str(raised.exception), {'invalid_fields', 'invalid_category'})

        support_extra = deepcopy(base_support)
        support_extra['extra'] = 'x'
        with self.assertRaises(Invalid) as raised:
            derive_observed_placement('req-1', ('op-1',), [support_extra])
        self.assertEqual(str(raised.exception), 'invalid_fields')

        for bad_category in (None, '', 'other', 'model\n', 123):
            with self.subTest(bad_category=bad_category):
                bad = {
                    'request_id': 'req-1',
                    'category': bad_category,
                    'operation': 'op-1',
                    'device': 'cpu',
                }
                with self.assertRaises(Invalid) as raised:
                    derive_observed_placement('req-1', ('op-1',), [bad])
                self.assertEqual(str(raised.exception), 'invalid_category')

        for bad_activity in (None, '', 'unknown', 'allocation\n', 123):
            with self.subTest(bad_activity=bad_activity):
                with self.assertRaises(Invalid) as raised:
                    support_observation('req-1', bad_activity)
                self.assertEqual(str(raised.exception), 'invalid_support_activity')

    def test_invalid_identifier_characters_rejected(self):
        bad_ids = (
            '',
            '../escape',
            'a/../b',
            'dir/sub',
            'has space',
            ' leading',
            'trailing\n',
            'mid\nline',
            123,
            True,
            ['id'],
        )
        for bad_id in bad_ids:
            with self.subTest(field='request_id', bad_id=bad_id):
                with self.assertRaises(Invalid) as raised:
                    model_observation(bad_id, 'op-1', 'cpu')
                self.assertEqual(str(raised.exception), 'invalid_request_id')
                with self.assertRaises(Invalid) as raised:
                    support_observation(bad_id, 'allocation')
                self.assertEqual(str(raised.exception), 'invalid_request_id')
                with self.assertRaises(Invalid) as raised:
                    derive_observed_placement(bad_id, ('op-1',), [])
                self.assertEqual(str(raised.exception), 'invalid_request_id')

            with self.subTest(field='operation', bad_id=bad_id):
                with self.assertRaises(Invalid) as raised:
                    model_observation('req-1', bad_id, 'cpu')
                self.assertEqual(str(raised.exception), 'invalid_operation')
                with self.assertRaises(Invalid) as raised:
                    support_observation('req-1', 'allocation', operation=bad_id)
                self.assertEqual(str(raised.exception), 'invalid_operation')
                with self.assertRaises(Invalid) as raised:
                    derive_observed_placement('req-1', (bad_id,), [])
                self.assertIn(str(raised.exception), {'invalid_declared_operations', 'invalid_operation'})

            with self.subTest(field='device', bad_id=bad_id):
                with self.assertRaises(Invalid) as raised:
                    model_observation('req-1', 'op-1', bad_id)
                self.assertEqual(str(raised.exception), 'invalid_device')
                with self.assertRaises(Invalid) as raised:
                    support_observation('req-1', 'allocation', device=bad_id)
                self.assertEqual(str(raised.exception), 'invalid_device')

        # None is invalid for request_id and model operation (though valid for device and support operation).
        with self.assertRaises(Invalid) as raised:
            model_observation(None, 'op-1', 'cpu')
        self.assertEqual(str(raised.exception), 'invalid_request_id')
        with self.assertRaises(Invalid) as raised:
            model_observation('req-1', None, 'cpu')
        self.assertEqual(str(raised.exception), 'invalid_operation')
        with self.assertRaises(Invalid) as raised:
            derive_observed_placement(None, ('op-1',), [])
        self.assertEqual(str(raised.exception), 'invalid_request_id')
        with self.assertRaises(Invalid) as raised:
            derive_observed_placement('req-1', (None,), [])
        self.assertIn(str(raised.exception), {'invalid_declared_operations', 'invalid_operation'})

    def test_malformed_observation_in_other_request_is_still_rejected(self):
        target_trace = complete_trace('req-target', DECLARED_OPS, 'accelerator')
        malformed_others = (
            ({'request_id': 'req-other', 'category': 'bad', 'operation': 'op-embed', 'device': 'cpu'},
             {'invalid_category'}),
            ({'request_id': 'req-other', 'category': 'model', 'operation': '../bad', 'device': 'cpu'},
             {'invalid_operation'}),
            ({'request_id': 'req-other', 'category': 'model', 'operation': 'op-embed', 'device': 'bad device'},
             {'invalid_device'}),
            ({'request_id': '../other', 'category': 'model', 'operation': 'op-embed', 'device': 'cpu'},
             {'invalid_request_id'}),
            ({'request_id': 'req-other', 'category': 'support', 'activity': 'bad',
              'operation': None, 'device': None, 'layer_count': None},
             {'invalid_support_activity'}),
            ({'request_id': 'req-other', 'category': 'support', 'activity': 'allocation',
              'operation': None, 'device': None, 'layer_count': 1},
             {'invalid_layer_count'}),
            ({'request_id': 'req-other', 'category': 'support', 'activity': 'configured_layer_count',
              'operation': None, 'device': None, 'layer_count': None},
             {'invalid_layer_count'}),
            ({'request_id': 'req-other', 'category': 'support', 'activity': 'configured_layer_count',
              'operation': None, 'device': None, 'layer_count': 2**64},
             {'invalid_layer_count'}),
            ({**model_observation('req-other', 'op-embed', 'cpu'), 'extra': 1},
             {'invalid_fields'}),
            ('not-a-dict', {'invalid_observation', 'invalid_fields'}),
        )
        for bad_other, expected_codes in malformed_others:
            trace = target_trace + [bad_other]
            with self.subTest(bad_other=bad_other):
                with self.assertRaises(Invalid) as raised:
                    derive_observed_placement('req-target', DECLARED_OPS, trace)
                self.assertIn(str(raised.exception), expected_codes)

                with self.assertRaises(Invalid) as raised:
                    apply_observed_placement(control_record(), 'req-target', DECLARED_OPS, trace)
                self.assertIn(str(raised.exception), expected_codes)

                with self.assertRaises(Invalid) as raised:
                    compare_with_execution(control_record(), limits(), 'req-target', DECLARED_OPS, trace)
                self.assertIn(str(raised.exception), expected_codes)

    def test_malformed_record_and_placement_rejected(self):
        trace = complete_trace('req-1', DECLARED_OPS, 'accelerator')

        with self.assertRaises(Invalid) as raised:
            apply_observed_placement(None, 'req-1', DECLARED_OPS, trace)
        self.assertEqual(str(raised.exception), 'invalid_fields')

        cases = []
        cases.append(('record_pairs', list(control_record().items()), 'invalid_fields'))

        bad = control_record(); bad['schema'] = 'lab/server-record/2.0.0'
        cases.append(('bad_schema', bad, 'unsupported_schema'))

        bad = control_record(); bad['schema'] = EqualString(SCHEMA)
        cases.append(('equal_string_schema', bad, 'unsupported_schema'))

        bad = control_record(); bad['fixture_id'] = 'sentinel-host'
        cases.append(('bad_fixture', bad, 'unexpected_fixture_id'))

        bad = control_record(); bad['trace'] = trace
        cases.append(('extra_record_field', bad, 'invalid_fields'))

        bad = control_record(); bad['placement'] = None
        cases.append(('null_placement', bad, 'invalid_fields'))

        bad = control_record(); bad['placement']['extra'] = 'sentinel'
        cases.append(('extra_placement_field', bad, 'invalid_fields'))

        bad = control_record(); del bad['placement']['observed']
        cases.append(('missing_observed_key', bad, 'invalid_fields'))

        bad = control_record(); bad['placement']['configured'] = 'invalid'
        cases.append(('bad_configured', bad, 'invalid_configured_placement'))

        bad = control_record(); bad['placement']['configured'] = EqualString('full')
        cases.append(('equal_string_configured', bad, 'invalid_configured_placement'))

        bad = control_record(); bad['placement']['observed'] = 'sentinel-device'
        cases.append(('bad_input_observed', bad, 'invalid_observed_placement'))

        bad = control_record(); bad['placement']['observed'] = EqualString('accelerator')
        cases.append(('equal_string_observed', bad, 'invalid_observed_placement'))

        bad = control_record(); bad['cold_start']['duration_ms'] = True
        cases.append(('bad_cold_counter', bad, 'invalid_counter'))

        bad = control_record(); bad['steady_state']['throttling'] = 0
        cases.append(('bad_steady_throttling', bad, 'invalid_throttling'))

        for name, bad_record, expected_code in cases:
            with self.subTest(case=name):
                with self.assertRaises(Invalid) as raised:
                    apply_observed_placement(bad_record, 'req-1', DECLARED_OPS, trace)
                self.assertEqual(str(raised.exception), expected_code)
                self.assertNotIn('sentinel', str(raised.exception))

                with self.assertRaises(Invalid) as raised:
                    compare_with_execution(bad_record, limits(), 'req-1', DECLARED_OPS, trace)
                self.assertEqual(str(raised.exception), expected_code)
                self.assertNotIn('sentinel', str(raised.exception))


if __name__ == '__main__':
    unittest.main()
