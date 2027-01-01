"""Deterministic offline kernel admission and dispatch tests; never open a GPU."""
from contextlib import contextmanager
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'device-lab' / 'scripts'))
import kernels


class Fake:
    verified = True
    visible_devices = 1
    name = 'cuda'

    def __init__(self, free=2 * kernels.RESERVE_BYTES):
        self.free = free
        self.calls = []

    def memory_info(self):
        return self.free, 2 * kernels.RESERVE_BYTES

    def execute(self, weights, inputs, block_size, workspace):
        self.calls.append((weights, inputs, block_size, workspace))
        result = [[sum(a * b for a, b in zip(row, weight)) for weight in weights] for row in inputs]
        return result, {'dispatches': 1, 'synchronized': True, 'block_size': block_size}


class KernelTests(unittest.TestCase):
    def test_variants_dispatch_and_exact_results(self):
        weights = [[2, -1, 0], [0, 0, 0], [-1, 1, 2]]
        inputs = [[3, 5, -2], [-7, 8, 3]]
        for variant, block in [('cuda-64', 64), ('cuda-128', 128)]:
            backend = Fake()
            result, details = kernels.score(weights, inputs, variant, backend=backend)
            self.assertEqual(result, [[1, 0, -2], [-22, 0, 21]])
            self.assertEqual(len(backend.calls), 1)
            self.assertEqual((backend.calls[0][2], details['block_size']), (block, block))
            self.assertEqual(details['dispatches'], 1)
            self.assertIs(details['synchronized'], True)
            self.assertIs(details['parity_verified'], True)
            json.dumps(details, allow_nan=False)

    def test_odd_shapes_and_signed_boundary(self):
        for weights, inputs, expected in [([[1]], [[-2147483648]], [[-2147483648]]),
                                          ([[1], [-1], [0]], [[3], [-4]], [[3, -3, 0], [-4, 4, 0]])]:
            self.assertEqual(kernels.score(weights, inputs, 'cuda-64', backend=Fake())[0], expected)

    def test_dimension_and_matrix_element_limits_before_backend_lookup(self):
        class CountingFake(Fake):
            def __init__(self):
                super().__init__()
                self.memory_queries = 0

            def memory_info(self):
                self.memory_queries += 1
                return super().memory_info()

        # Small patched ceilings exercise the production comparisons without
        # allocating the full 4096 by 4096 permitted dimensions.
        with patch.object(kernels, 'MAX_DIM', 4), \
                patch.object(kernels, 'MAX_ELEMENTS', 32), \
                patch.object(kernels, 'MAX_MULTIPLIES', 128), \
                patch.object(kernels, '_CuPyBackend', side_effect=AssertionError('backend lookup')):
            accepted = [
                # Exact row, class and feature dimension limits, all rectangular.
                ([[1, 1, 1, 1]] * 4, [[1, 1, 1, 1]] * 4),
                ([[1, 1, 1]] * 4, [[1, 1, 1]] * 4),
            ]
            for weights, inputs in accepted:
                backend = CountingFake()
                result, details = kernels.score(weights, inputs, 'cuda-64', backend=backend)
                self.assertEqual((len(result), len(result[0])), (len(inputs), len(weights)))
                self.assertEqual((len(backend.calls), details['dispatches']), (1, 1))

            rejected = [
                # One beyond input rows, weight classes and either feature width.
                ([[1]], [[1]] * 5),
                ([[1]] * 5, [[1]]),
                ([[1] * 5], [[1] * 5]),
                ([[1] * 5], [[1] * 5]),
            ]
            for weights, inputs in rejected:
                backend = CountingFake()
                with self.subTest(weight_shape=(len(weights), len(weights[0])),
                                  input_shape=(len(inputs), len(inputs[0]))):
                    with self.assertRaises(kernels.KernelError):
                        kernels.score(weights, inputs, 'cuda-64', backend=backend)
                    self.assertEqual((backend.memory_queries, backend.calls), (0, []))

        # Exact input and weight matrix footprints are admitted at MAX_ELEMENTS;
        # adding one row or class makes just that matrix footprint too large.
        with patch.object(kernels, 'MAX_DIM', 4), \
                patch.object(kernels, 'MAX_ELEMENTS', 12), \
                patch.object(kernels, 'MAX_MULTIPLIES', 64), \
                patch.object(kernels, '_CuPyBackend', side_effect=AssertionError('backend lookup')):
            for weights, inputs in [([[1] * 4], [[1] * 4] * 3),
                                    ([[1] * 4] * 3, [[1] * 4])]:
                backend = CountingFake()
                result, details = kernels.score(weights, inputs, 'cuda-64', backend=backend)
                self.assertEqual((len(result), len(result[0])), (len(inputs), len(weights)))
                self.assertEqual(details['workspace_bytes'], 4 * (3 * 4 + 1 * 4 + 3 * 1))
                self.assertEqual((len(backend.calls), details['dispatches']), (1, 1))

            for weights, inputs in [([[1] * 4], [[1] * 4] * 4),
                                    ([[1] * 4] * 4, [[1] * 4])]:
                backend = CountingFake()
                with self.assertRaisesRegex(kernels.KernelError, '^shape_limit$'):
                    kernels.score(weights, inputs, 'cuda-64', backend=backend)
                self.assertEqual((backend.memory_queries, backend.calls), (0, []))

    def test_output_element_limit_exact_fit_and_next_shape(self):
        class CountingFake(Fake):
            def __init__(self):
                super().__init__()
                self.memory_queries = 0

            def memory_info(self):
                self.memory_queries += 1
                return super().memory_info()

        # Rows x classes is the output footprint; dimensions and both matrix
        # footprints stay below the patched cap in these cases.
        with patch.object(kernels, 'MAX_DIM', 8), \
                patch.object(kernels, 'MAX_ELEMENTS', 8), \
                patch.object(kernels, 'MAX_MULTIPLIES', 64), \
                patch.object(kernels, '_CuPyBackend', side_effect=AssertionError('backend lookup')):
            weights = [[1], [2]]
            exact_inputs = [[1], [2], [3], [4]]
            backend = CountingFake()
            result, details = kernels.score(weights, exact_inputs, 'cuda-128', backend=backend)
            self.assertEqual(result, [[1, 2], [2, 4], [3, 6], [4, 8]])
            self.assertEqual(details['workspace_bytes'], 4 * (4 + 2 + 8))
            self.assertEqual((len(backend.calls), details['block_size'], details['dispatches']), (1, 128, 1))

            backend = CountingFake()
            with self.assertRaisesRegex(kernels.KernelError, '^shape_limit$'):
                kernels.score(weights, exact_inputs + [[5]], 'cuda-64', backend=backend)
            self.assertEqual((backend.memory_queries, backend.calls), (0, []))

    def test_multiply_limit_exact_fit_next_shape_and_transpose_footprint(self):
        class CountingFake(Fake):
            def __init__(self):
                super().__init__()
                self.memory_queries = 0

            def memory_info(self):
                self.memory_queries += 1
                return super().memory_info()

        with patch.object(kernels, 'MAX_DIM', 8), \
                patch.object(kernels, 'MAX_ELEMENTS', 32), \
                patch.object(kernels, 'MAX_MULTIPLIES', 12), \
                patch.object(kernels, '_CuPyBackend', side_effect=AssertionError('backend lookup')):
            # 2 rows x 2 classes x 3 features is an exact multiply fit.
            weights = [[1, 2, 3], [2, 1, 0]]
            inputs = [[1, 1, 1], [2, 0, 1]]
            expected_workspace = 4 * (2 * 3 + 2 * 3 + 2 * 2)
            for variant, block in [('cuda-64', 64), ('cuda-128', 128)]:
                backend = CountingFake()
                result, details = kernels.score(weights, inputs, variant, backend=backend)
                self.assertEqual(result, [[6, 3], [5, 4]])
                self.assertEqual(details['workspace_bytes'], expected_workspace)
                self.assertEqual((len(backend.calls), backend.calls[0][2:],
                                  details['block_size'], details['dispatches']),
                                 (1, (block, expected_workspace), block, 1))

            # Increasing rows by one exceeds only the multiply ceiling.
            backend = CountingFake()
            with self.assertRaisesRegex(kernels.KernelError, '^shape_limit$'):
                kernels.score(weights, inputs + [[1, 1, 1]], 'cuda-64', backend=backend)
            self.assertEqual((backend.memory_queries, backend.calls), (0, []))

            # Swapping to a 3-row rectangular input shape changes the output
            # footprint and workspace; retain the same feature width.
            with patch.object(kernels, 'MAX_MULTIPLIES', 18):
                backend = CountingFake()
                result, details = kernels.score(weights, inputs + [[0, 1, 0]], 'cuda-64', backend=backend)
                self.assertEqual((len(result), len(result[0])), (3, 2))
                self.assertEqual(result, [[6, 3], [5, 4], [2, 1]])
                self.assertEqual(details['workspace_bytes'], 4 * (3 * 3 + 2 * 3 + 3 * 2))
                self.assertEqual((len(backend.calls), details['dispatches']), (1, 1))

    def test_intermediate_int64_bound_allows_near_limit_and_rejects_cancellation(self):
        # Exact products: 2**62, -(2**62 - 2**31), -(2**31 - 1).
        # Their absolute sum is 2**63 - 1 and their signed sum is 1.
        near_weights = [[-(2**31), 2**31 - 1, 2**31 - 1]]
        near_inputs = [[-(2**31), -(2**31), -1]]
        # Exact products: 2**62, -(2**62 - 2**31), -2**31; sum is zero,
        # while absolute products sum to exactly 2**63.
        zero_weights = [[-(2**31), 2**31 - 1, 1]]
        zero_inputs = [[-(2**31), -(2**31), -(2**31)]]
        # Add a final product of +1 to the same cancellation: score 1,
        # absolute-product sum 2**63 + 1.
        small_weights = [[-(2**31), 2**31 - 1, 1, 1]]
        small_inputs = [[-(2**31), -(2**31), -(2**31), 1]]

        with patch.object(kernels, '_CuPyBackend', side_effect=AssertionError('default adapter reached')):
            admitted = Fake()
            result, details = kernels.score(near_weights, near_inputs, 'cuda-64', backend=admitted)
            self.assertEqual(result, [[1]])
            self.assertEqual((len(admitted.calls), details['dispatches']), (1, 1))

            for weights, inputs, absolute_sum, result_value in [
                    (zero_weights, zero_inputs, 2**63, 0),
                    (small_weights, small_inputs, 2**63 + 1, 1)]:
                self.assertGreaterEqual(absolute_sum, 2**63)
                self.assertEqual(sum(a * b for a, b in zip(inputs[0], weights[0])), result_value)
                backend = Fake()
                with self.subTest(absolute_sum=absolute_sum):
                    with self.assertRaisesRegex(kernels.KernelError, '^int32_overflow$'):
                        kernels.score(weights, inputs, 'cuda-64', backend=backend)
                    self.assertEqual(backend.calls, [])

    def test_final_int32_endpoints_and_adjacent_values(self):
        cases = [
            # 1 * -2**31 reaches the inclusive lower endpoint.
            ([[-(2**31)]], [[1]], -(2**31), True),
            # 1 * (2**31 - 1) reaches the inclusive upper endpoint.
            ([[2**31 - 1]], [[1]], 2**31 - 1, True),
            # (-2**31) * 1 + (-1) * 1 is one below the lower endpoint.
            ([[1, 1]], [[-(2**31), -1]], -(2**31) - 1, False),
            # 2 * 2**30 is one above the upper endpoint.
            ([[2**30]], [[2]], 2**31, False),
        ]
        with patch.object(kernels, '_CuPyBackend', side_effect=AssertionError('default adapter reached')):
            for weights, inputs, expected, allowed in cases:
                backend = Fake()
                with self.subTest(expected=expected):
                    if allowed:
                        result, details = kernels.score(weights, inputs, 'cuda-64', backend=backend)
                        self.assertEqual(result, [[expected]])
                        self.assertEqual((len(backend.calls), details['dispatches']), (1, 1))
                    else:
                        with self.assertRaisesRegex(kernels.KernelError, '^int32_overflow$'):
                            kernels.score(weights, inputs, 'cuda-64', backend=backend)
                        self.assertEqual(backend.calls, [])

    def test_late_bad_cell_refused_before_any_backend_query(self):
        class CountingFake(Fake):
            def __init__(self):
                super().__init__()
                self.memory_queries = 0

            def memory_info(self):
                self.memory_queries += 1
                return super().memory_info()

        # Row zero is admissible. The final cell in row one has products
        # [2**62, 2**62, -(2**62 - 2**31)], so its abs sum exceeds int64
        # even though every input and weight individually fits int32.
        weights = [[-(2**31), -(2**31), 2**31 - 1]]
        inputs = [[1, 0, 0], [-(2**31), -(2**31), -(2**31)]]
        with patch.object(kernels, '_CuPyBackend', side_effect=AssertionError('default adapter reached')):
            backend = CountingFake()
            with self.assertRaisesRegex(kernels.KernelError, '^int32_overflow$'):
                kernels.score(weights, inputs, 'cuda-64', backend=backend)
            self.assertEqual(backend.memory_queries, 0)
            self.assertEqual(backend.calls, [])

    def test_bad_input_denied_without_backend_work(self):
        for weights, inputs, variant in [([], [[1]], 'cuda-64'), ([[1]], [], 'cuda-64'),
                                         ([[1], [1, 2]], [[1]], 'cuda-64'),
                                         ([[1]], [[1, 2]], 'cuda-64'),
                                         ([[True]], [[1]], 'cuda-64'),
                                         ([[2**31]], [[1]], 'cuda-64'),
                                         ([[2**30]], [[2]], 'cuda-64'),
                                         ([[1]], [[1]], 'other')]:
            backend = Fake()
            with self.subTest(weights=weights, inputs=inputs, variant=variant):
                with self.assertRaises(kernels.KernelError):
                    kernels.score(weights, inputs, variant, backend=backend)
                self.assertEqual(backend.calls, [])

    def test_admission_and_headroom_boundary(self):
        workspace = 12
        for free, allowed in [(kernels.RESERVE_BYTES + workspace - 1, False),
                              (kernels.RESERVE_BYTES + workspace, True)]:
            b = Fake(free)
            if allowed:
                kernels.score([[1]], [[1]], 'cuda-64', backend=b)
            else:
                with self.assertRaisesRegex(kernels.KernelError, '^insufficient_memory$'):
                    kernels.score([[1]], [[1]], 'cuda-64', backend=b)
            self.assertEqual(len(b.calls), int(allowed))
        for field, value in [('verified', False), ('visible_devices', 0), ('visible_devices', 2),
                             ('visible_devices', True), ('name', 'cpu')]:
            b = Fake(); setattr(b, field, value)
            with self.assertRaisesRegex(kernels.KernelError, '^unverified_device$'):
                kernels.score([[1]], [[1]], 'cuda-64', backend=b)
            self.assertEqual(b.calls, [])

    def test_memory_readback_requires_ordered_two_counter_pairs(self):
        malformed = [
            {kernels.RESERVE_BYTES * 2: kernels.RESERVE_BYTES * 2,
             kernels.RESERVE_BYTES * 3: kernels.RESERVE_BYTES * 3},
            {kernels.RESERVE_BYTES * 2, kernels.RESERVE_BYTES * 3},
            (kernels.RESERVE_BYTES * 2,),
            (kernels.RESERVE_BYTES * 2, kernels.RESERVE_BYTES * 3, 7),
        ]

        class ReadingFake(Fake):
            def __init__(self, reading, name):
                super().__init__()
                self.reading = reading
                self.name = name

            def memory_info(self):
                return self.reading

        for name in ('cuda', 'rocm'):
            for reading in malformed:
                with self.subTest(backend=name, reading_type=type(reading).__name__):
                    adapter = ReadingFake(reading, name)
                    with self.assertRaisesRegex(kernels.KernelError, '^invalid_memory_info$'):
                        kernels.score([[1]], [[1]], name + '-64', backend=adapter)
                    self.assertEqual(adapter.calls, [])

                    probe_adapter = ReadingFake(reading, name)
                    with patch.object(kernels, '_CuPyBackend', return_value=probe_adapter):
                        with self.assertRaisesRegex(kernels.KernelError, '^invalid_memory_info$'):
                            kernels.probe(name)

        # Tuple and list pairs remain supported at the exact reserve boundary.
        for name in ('cuda', 'rocm'):
            for reading in ([kernels.RESERVE_BYTES + 12, kernels.RESERVE_BYTES + 12],
                            (kernels.RESERVE_BYTES + 12, kernels.RESERVE_BYTES + 12)):
                adapter = ReadingFake(reading, name)
                result, details = kernels.score([[1]], [[1]], name + '-64', backend=adapter)
                self.assertEqual(result, [[1]])
                self.assertEqual(details['backend'], name)
                self.assertEqual(details['free_bytes_before'], kernels.RESERVE_BYTES + 12)

                probe_adapter = ReadingFake(reading, name)
                probe_adapter.device_key = 'a' * 64
                with patch.object(kernels, '_CuPyBackend', return_value=probe_adapter):
                    info = kernels.probe(name, 12)
                self.assertEqual(info['backend'], name)
                self.assertEqual(info['free_bytes'], kernels.RESERVE_BYTES + 12)

        for memory in [(True, 10), (-1, 10), (11, 10), (1, 0)]:
            b = Fake(); b.memory_info = lambda: memory
            with self.assertRaisesRegex(kernels.KernelError, '^invalid_memory_info$'):
                kernels.score([[1]], [[1]], 'cuda-64', backend=b)
            self.assertEqual(b.calls, [])

    def test_failure_and_false_proof_never_produce_results(self):
        class Broken(Fake):
            def execute(self, *args):
                raise RuntimeError('private data')
        with self.assertRaisesRegex(kernels.KernelError, '^cuda_execution_failed$'):
            kernels.score([[1]], [[1]], 'cuda-64', backend=Broken())
        for output in [([[2]], {'dispatches': 1, 'synchronized': True, 'block_size': 64}),
                       ([[1]], {'dispatches': 0, 'synchronized': True, 'block_size': 64}),
                       ([[1]], {'dispatches': 1, 'synchronized': False, 'block_size': 64}),
                       ([[True]], {'dispatches': 1, 'synchronized': True, 'block_size': 64})]:
            b = Fake(); b.execute = lambda *args: output
            with self.assertRaises(kernels.KernelError):
                kernels.score([[1]], [[1]], 'cuda-64', backend=b)

    def test_clock_readings_gate_dispatch_and_report_exact_elapsed_time(self):
        weights, inputs = [[2]], [[3]]
        variants = [('cuda-64', 'cuda', 64), ('cuda-128', 'cuda', 128),
                    ('rocm-64', 'rocm', 64), ('rocm-128', 'rocm', 128)]

        class NamedFake(Fake):
            def __init__(self, name):
                super().__init__()
                self.name = name

        for variant, name, block in variants:
            with self.subTest(variant=variant, clock='bad start'):
                for bad_start in (True, -1, 1.5):
                    backend = NamedFake(name)
                    with patch.object(kernels.time, 'monotonic_ns', return_value=bad_start):
                        with self.assertRaisesRegex(kernels.KernelError, '^invalid_clock$'):
                            kernels.score(weights, inputs, variant, backend=backend)
                    self.assertEqual(backend.calls, [])

            for bad_finish in (True, -1, 1.5, 9):
                with self.subTest(variant=variant, clock='bad finish', finish=bad_finish):
                    backend = NamedFake(name)
                    with patch.object(kernels.time, 'monotonic_ns', side_effect=[10, bad_finish]):
                        with self.assertRaisesRegex(kernels.KernelError, '^invalid_clock$'):
                            kernels.score(weights, inputs, variant, backend=backend)
                    self.assertEqual(len(backend.calls), 1)
                    self.assertEqual(backend.calls[0][2], block)

            for start, finish, elapsed in [(10, 10, 0), (2**60, 2**60 + 1, 1)]:
                with self.subTest(variant=variant, clock='valid', start=start):
                    backend = NamedFake(name)
                    with patch.object(kernels.time, 'monotonic_ns', side_effect=[start, finish]):
                        result, details = kernels.score(weights, inputs, variant, backend=backend)
                    self.assertEqual(result, [[6]])
                    self.assertEqual(len(backend.calls), 1)
                    self.assertEqual(details['elapsed_ns'], elapsed)
                    self.assertEqual(details['dispatches'], 1)
                    self.assertIs(details['parity_verified'], True)


class FakeCuPy:
    """A CuPy-shaped recorder; never imports CuPy or communicates with a device."""
    class Int32(int):
        pass

    class Array:
        def __init__(self, data, events):
            self.data, self.events = data, events

        def get(self):
            self.events.append('get')
            return self

        def tolist(self):
            return self.data

    def __init__(self, *, low_after_sync=False, fail_at=None, hip=False, arch=b'gfx90a:sramecc+:xnack-',
                 ordinal=0, memory_values=None, shortened_threads=0):
        self.events = []
        self.launch = None
        self.low_after_sync = low_after_sync
        self.fail_at = fail_at
        self.synced = False
        self.ordinal = ordinal
        self.memory_values = list(memory_values) if memory_values is not None else None
        self.shortened_threads = shortened_threads
        self.covered = []
        self.int32 = self.Int32
        runtime = SimpleNamespace(is_hip=hip, getDeviceCount=lambda: 1, getDevice=lambda: self.ordinal,
                                  getDeviceProperties=lambda device: {'major': 8, 'minor': 0,
                                                                         'name': b'Fake GPU', 'gcnArchName': arch},
                                  runtimeGetVersion=lambda: 12000, memGetInfo=self.memory_info)
        self.cuda = SimpleNamespace(runtime=runtime, MemoryPool=self.pool,
                                    using_allocator=self.using_allocator,
                                    get_current_stream=lambda: SimpleNamespace(synchronize=self.synchronize))

    def event(self, name):
        self.events.append(name)
        if self.fail_at == name:
            raise RuntimeError('fake failure')

    def memory_info(self):
        self.event('memory')
        if self.memory_values is not None:
            return self.memory_values.pop(0)
        free = kernels.RESERVE_BYTES - 1 if self.low_after_sync and self.synced else 2 * kernels.RESERVE_BYTES
        return free, 2 * kernels.RESERVE_BYTES

    def pool(self):
        self.event('pool')
        return SimpleNamespace(malloc=lambda *args: None,
                               free_all_blocks=lambda: self.event('free_pool'))

    @contextmanager
    def using_allocator(self, allocator):
        self.event('enter_allocator')
        try:
            yield
        finally:
            self.event('exit_allocator')

    def asarray(self, data, dtype):
        self.event('asarray')
        if dtype is not self.int32:
            raise AssertionError('wrong dtype')
        return self.Array(data, self.events)

    def empty(self, shape, dtype):
        self.event('empty')
        if dtype is not self.int32:
            raise AssertionError('wrong dtype')
        return self.Array([[None] * shape[1] for _ in range(shape[0])], self.events)

    def RawKernel(self, source, name):
        self.event('compile')
        if source != kernels._SOURCE or name != 'exact_scores':
            raise AssertionError('unexpected kernel')
        def launch(grid, block, args):
            self.event('launch')
            self.launch = (grid, block, args)
            weights, inputs, out, rows, classes, features = args
            if not all(type(x) is self.Int32 for x in (rows, classes, features)):
                raise AssertionError('kernel scalar ABI mismatch')
            cells = rows * classes
            launched = max(0, grid[0] * block[0] - self.shortened_threads)
            for index in range(min(cells, launched)):
                row_index, class_index = divmod(index, classes)
                out.data[row_index][class_index] = sum(
                    inputs.data[row_index][feature] * weights.data[class_index][feature]
                    for feature in range(features))
                self.covered.append(index)
        return launch

    def synchronize(self):
        self.event('sync')
        self.synced = True


class CuPyAdapterTests(unittest.TestCase):
    def test_flattened_grid_coverage_at_block_boundaries(self):
        for name, hip in [('cuda', False), ('rocm', True)]:
            for block in (64, 128):
                for cells in (block - 1, block, block + 1,
                              2 * block - 1, 2 * block, 2 * block + 1):
                    # Rectangular, signed, non-repeating values make a
                    # row/class transpose produce a visibly different score.
                    rows = 3 if cells % 3 == 0 else 1
                    classes, features = cells // rows, 2
                    weights = [[-7 + cls * 3, 11 - cls * 2] for cls in range(classes)]
                    inputs = [[5 - row * 4, -3 + row * 7] for row in range(rows)]
                    expected = [[sum(a * b for a, b in zip(input_row, weight))
                                 for weight in weights] for input_row in inputs]
                    fake = FakeCuPy(hip=hip)
                    variant = name + '-' + str(block)
                    with self.subTest(backend=name, block=block, cells=cells), \
                            patch.dict(sys.modules, {'cupy': fake}):
                        result, details = kernels.score(weights, inputs, variant)
                    actual_cells = cells
                    self.assertEqual(result, expected)
                    self.assertEqual(fake.launch[0], ((actual_cells + block - 1) // block,))
                    self.assertEqual(fake.launch[1], (block,))
                    args = fake.launch[2]
                    self.assertEqual(tuple(args[3:]), (fake.Int32(rows), fake.Int32(classes),
                                                        fake.Int32(features)))
                    self.assertEqual(fake.covered, list(range(actual_cells)))
                    self.assertEqual(details['parity_verified'], True)
                    self.assertLess(fake.events.index('sync'), fake.events.index('get'))
                    self.assertEqual(details['synchronized'], True)

    def test_shortened_grid_is_rejected_and_pool_is_freed(self):
        for name, hip in [('cuda', False), ('rocm', True)]:
            fake = FakeCuPy(hip=hip, shortened_threads=1)
            with self.subTest(backend=name), patch.dict(sys.modules, {'cupy': fake}), \
                    self.assertRaisesRegex(kernels.KernelError, '^parity_failed$'):
                # Exactly one block means the shortened fake leaves one cell unwritten.
                weights = [[cls - 9, 2 * cls + 1] for cls in range(16)]
                inputs = [[row * 3 - 4, 5 - row * 2] for row in range(4)]
                kernels.score(weights, inputs, name + '-64')
            self.assertEqual(fake.covered, list(range(63)))
            self.assertIn('sync', fake.events)
            self.assertIn('get', fake.events)
            self.assertIn('free_pool', fake.events)
            self.assertLess(fake.events.index('get'), fake.events.index('free_pool'))

    def test_default_adapter_rejects_malformed_runtime_memory_shapes(self):
        malformed = [
            {2 * kernels.RESERVE_BYTES: 3 * kernels.RESERVE_BYTES,
             3 * kernels.RESERVE_BYTES: 2 * kernels.RESERVE_BYTES},
            {2 * kernels.RESERVE_BYTES, 3 * kernels.RESERVE_BYTES},
            (2 * kernels.RESERVE_BYTES,),
            (2 * kernels.RESERVE_BYTES, 3 * kernels.RESERVE_BYTES, 9),
        ]
        for name, hip in [('cuda', False), ('rocm', True)]:
            for reading in malformed:
                for operation in ('probe', 'score'):
                    fake = FakeCuPy(hip=hip, memory_values=[reading])
                    with self.subTest(backend=name, operation=operation,
                                      shape=type(reading).__name__), \
                            patch.dict(sys.modules, {'cupy': fake}), \
                            self.assertRaisesRegex(kernels.KernelError, '^invalid_memory_info$'):
                        if operation == 'probe':
                            kernels.probe(name)
                        else:
                            kernels.score([[1]], [[1]], name + '-64')
                    self.assertEqual(fake.events, ['memory'])

    def test_default_adapter_launches_with_int32_scalars_and_synchronizes(self):
        for variant, block in [('cuda-64', 64), ('cuda-128', 128)]:
            fake = FakeCuPy()
            with self.subTest(variant=variant), patch.dict(sys.modules, {'cupy': fake}):
                result, details = kernels.score([[1, 2], [-1, 3]], [[4, 5], [2, -1]], variant)
            self.assertEqual(result, [[14, 11], [0, -5]])
            grid, actual_block, args = fake.launch
            self.assertEqual((grid, actual_block), ((1,), (block,)))
            self.assertEqual(tuple(args[3:]), (2, 2, 2))
            self.assertTrue(all(type(n) is fake.Int32 for n in args[3:]))
            self.assertEqual(details['dispatches'], 1)
            self.assertTrue(details['synchronized'])
            self.assertEqual(fake.events, ['memory', 'pool', 'enter_allocator', 'memory', 'asarray',
                                           'memory', 'asarray', 'memory', 'empty', 'compile',
                                           'memory', 'launch', 'sync', 'memory', 'get',
                                           'exit_allocator', 'free_pool'])

    def test_memory_loss_after_sync_refuses_result_and_releases_pool(self):
        fake = FakeCuPy(low_after_sync=True)
        with patch.dict(sys.modules, {'cupy': fake}), self.assertRaisesRegex(kernels.KernelError, '^insufficient_memory$'):
            kernels.score([[1]], [[1]], 'cuda-64')
        self.assertEqual(fake.events[-4:], ['sync', 'memory', 'exit_allocator', 'free_pool'])
        self.assertNotIn('get', fake.events)
        self.assertIsNotNone(fake.launch)

    def test_malformed_memory_read_stops_work_and_releases_pool(self):
        good = (2 * kernels.RESERVE_BYTES, 3 * kernels.RESERVE_BYTES)
        # Integer keys can look like counters, but a mapping is not a pair.
        bad = {2 * kernels.RESERVE_BYTES: 3 * kernels.RESERVE_BYTES,
               3 * kernels.RESERVE_BYTES: 2 * kernels.RESERVE_BYTES}
        for name, hip in [('cuda', False), ('rocm', True)]:
            for bad_index, expected in [
                    (2, ['memory', 'pool', 'enter_allocator', 'memory', 'asarray',
                         'memory', 'exit_allocator', 'free_pool']),
                    (5, ['memory', 'pool', 'enter_allocator', 'memory', 'asarray',
                         'memory', 'asarray', 'memory', 'empty', 'compile', 'memory',
                         'launch', 'sync', 'memory', 'exit_allocator', 'free_pool'])]:
                readings = [good] * bad_index + [bad]
                fake = FakeCuPy(hip=hip, memory_values=readings)
                with self.subTest(backend=name, bad_index=bad_index), \
                        patch.dict(sys.modules, {'cupy': fake}), \
                        self.assertRaisesRegex(kernels.KernelError, '^invalid_memory_info$'):
                    kernels.score([[1]], [[1]], name + '-64')
                self.assertEqual(fake.events, expected)
                self.assertNotIn('get', fake.events)
                self.assertEqual(fake.events[-2:], ['exit_allocator', 'free_pool'])
    def test_bad_finish_clock_releases_fake_runtime_without_returning_scores(self):
        for backend, hip in [('cuda', False), ('rocm', True)]:
            for width in (64, 128):
                fake = FakeCuPy(hip=hip)
                with self.subTest(backend=backend, width=width), \
                        patch.dict(sys.modules, {'cupy': fake}), \
                        patch.object(kernels.time, 'monotonic_ns', side_effect=[100, 99]), \
                        self.assertRaisesRegex(kernels.KernelError, '^invalid_clock$'):
                    kernels.score([[1]], [[1]], backend + '-' + str(width))
                self.assertIn('launch', fake.events)
                self.assertEqual(fake.events.count('get'), 1)
                self.assertEqual(fake.events[-3:], ['get', 'exit_allocator', 'free_pool'])

    def test_remaining_workspace_at_each_allocation_and_launch_boundary(self):
        # Distinct dimensions make the three allocation sizes distinguishable:
        # weights=60, inputs=40, outputs=24, total workspace=124 bytes.
        weights = [[1, 0, 0, 0, 0], [0, 1, 0, 0, 0], [0, 0, 1, 0, 0]]
        inputs = [[1, 2, 3, 4, 5], [5, 4, 3, 2, 1]]
        rows, classes, features = 2, 3, 5
        workspace = 4 * (rows * features + classes * features + rows * classes)
        reserve = kernels.RESERVE_BYTES
        thresholds = [reserve + workspace, reserve + 64, reserve + 24, reserve]
        total = 3 * reserve

        for backend, hip in [('cuda', False), ('rocm', True)]:
            readings = [(reserve + workspace, total)]
            readings.extend((threshold, total) for threshold in thresholds)
            readings.append((reserve, total))
            fake = FakeCuPy(hip=hip, memory_values=readings)
            with self.subTest(backend=backend, exact_headroom=True), \
                    patch.dict(sys.modules, {'cupy': fake}):
                result, details = kernels.score(weights, inputs, backend + '-64')
            self.assertEqual(result, [[1, 2, 3], [5, 4, 3]])
            self.assertTrue(details['parity_verified'])
            self.assertEqual(fake.events.count('memory'), 6)
            self.assertEqual(fake.events[-5:], ['sync', 'memory', 'get', 'exit_allocator', 'free_pool'])

        # Each run has a successful outer admission, then exact headroom at
        # every earlier boundary and a one-byte deficit at its selected check.
        for backend, hip, failing_check in [
                (name, name == 'rocm', check)
                for name in ('cuda', 'rocm') for check in range(len(thresholds))]:
            readings = [(reserve + workspace, total)]
            readings.extend((threshold, total) for threshold in thresholds[:failing_check])
            readings.append((thresholds[failing_check] - 1, total))
            fake = FakeCuPy(hip=hip, memory_values=readings)
            with self.subTest(backend=backend, failing_check=failing_check), \
                    patch.dict(sys.modules, {'cupy': fake}), \
                    self.assertRaisesRegex(kernels.KernelError, '^insufficient_memory$'):
                kernels.score(weights, inputs, backend + '-64')

            expected_events = ['memory', 'pool', 'enter_allocator']
            for check in range(failing_check + 1):
                expected_events.append('memory')
                if check < failing_check:
                    expected_events.append(('asarray', 'asarray', 'empty')[check])
                    if check == 2:
                        expected_events.append('compile')
            expected_events.extend(['exit_allocator', 'free_pool'])
            self.assertEqual(fake.events, expected_events)
            self.assertIsNone(fake.launch)
            self.assertNotIn('launch', fake.events)
            self.assertEqual(fake.events.count('asarray'), min(failing_check, 2))
            self.assertEqual(fake.events.count('empty'), int(failing_check == 3))
            self.assertEqual(fake.events.count('compile'), int(failing_check == 3))
            self.assertEqual(fake.events.count('memory'), failing_check + 2)

    def test_total_memory_change_at_each_boundary_rejects_and_releases_pool(self):
        weights = [[1, 0, 0, 0, 0], [0, 1, 0, 0, 0], [0, 0, 1, 0, 0]]
        inputs = [[1, 2, 3, 4, 5], [5, 4, 3, 2, 1]]
        rows, classes, features = 2, 3, 5
        workspace = 4 * (rows * features + classes * features + rows * classes)
        reserve = kernels.RESERVE_BYTES
        initial_total = 3 * reserve
        free = reserve + workspace
        expected_by_index = {
            1: ['memory', 'pool', 'enter_allocator', 'memory', 'exit_allocator', 'free_pool'],
            2: ['memory', 'pool', 'enter_allocator', 'memory', 'asarray', 'memory',
                'exit_allocator', 'free_pool'],
            3: ['memory', 'pool', 'enter_allocator', 'memory', 'asarray', 'memory',
                'asarray', 'memory', 'exit_allocator', 'free_pool'],
            4: ['memory', 'pool', 'enter_allocator', 'memory', 'asarray', 'memory',
                'asarray', 'memory', 'empty', 'compile', 'memory', 'exit_allocator', 'free_pool'],
            5: ['memory', 'pool', 'enter_allocator', 'memory', 'asarray', 'memory',
                'asarray', 'memory', 'empty', 'compile', 'memory', 'launch', 'sync',
                'memory', 'exit_allocator', 'free_pool'],
        }
        for backend, hip in [('cuda', False), ('rocm', True)]:
            for bad_index, expected_events in expected_by_index.items():
                for changed_total in (initial_total + 4096, initial_total - 4096):
                    readings = [(free, initial_total)] * bad_index + [(free, changed_total)]
                    fake = FakeCuPy(hip=hip, memory_values=readings)
                    with self.subTest(backend=backend, bad_index=bad_index,
                                      delta=changed_total - initial_total), \
                            patch.dict(sys.modules, {'cupy': fake}), \
                            self.assertRaisesRegex(kernels.KernelError, '^invalid_memory_info$'):
                        kernels.score(weights, inputs, backend + '-64')
                    self.assertEqual(fake.events, expected_events)
                    self.assertEqual(fake.events[-2:], ['exit_allocator', 'free_pool'])
                    self.assertNotIn('get', fake.events)
                    if bad_index < 5:
                        self.assertIsNone(fake.launch)
                        self.assertNotIn('launch', fake.events)
                        self.assertEqual(fake.events.count('asarray'), min(bad_index - 1, 2))
                        self.assertEqual(fake.events.count('empty'), int(bad_index == 4))
                        self.assertEqual(fake.events.count('compile'), int(bad_index == 4))
                    else:
                        self.assertIsNotNone(fake.launch)
                        self.assertIn('sync', fake.events)

    def test_fluctuating_free_memory_with_constant_total_succeeds(self):
        weights = [[1, 0, 0, 0, 0], [0, 1, 0, 0, 0], [0, 0, 1, 0, 0]]
        inputs = [[1, 2, 3, 4, 5], [5, 4, 3, 2, 1]]
        workspace = 4 * (2 * 5 + 3 * 5 + 2 * 3)
        reserve = kernels.RESERVE_BYTES
        total = 3 * reserve
        free_values = [
            reserve + workspace + 8192,
            reserve + workspace + 1024,
            reserve + 64 + 4096,
            reserve + 24 + 512,
            reserve + 2048,
            reserve + 4096,
        ]
        for backend, hip in [('cuda', False), ('rocm', True)]:
            readings = [(free, total) for free in free_values]
            fake = FakeCuPy(hip=hip, memory_values=readings)
            with self.subTest(backend=backend), patch.dict(sys.modules, {'cupy': fake}):
                result, details = kernels.score(weights, inputs, backend + '-64')
            self.assertEqual(result, [[1, 2, 3], [5, 4, 3]])
            self.assertEqual(details['total_bytes'], total)
            self.assertEqual(details['free_bytes_before'], free_values[0])
            self.assertIs(details['parity_verified'], True)
            self.assertEqual(fake.events.count('memory'), 6)

    def test_separate_operations_allow_different_totals(self):
        weights = [[1, 0, 0, 0, 0], [0, 1, 0, 0, 0], [0, 0, 1, 0, 0]]
        inputs = [[1, 2, 3, 4, 5], [5, 4, 3, 2, 1]]
        workspace = 4 * (2 * 5 + 3 * 5 + 2 * 3)
        reserve = kernels.RESERVE_BYTES
        free = reserve + workspace
        total_a = 3 * reserve
        total_b = 4 * reserve
        for backend, hip in [('cuda', False), ('rocm', True)]:
            fake = FakeCuPy(hip=hip, memory_values=[(free, total_a)] * 6 + [(free, total_b)] * 6)
            with self.subTest(backend=backend, reused=False), \
                    patch.dict(sys.modules, {'cupy': fake}):
                result_a, details_a = kernels.score(weights, inputs, backend + '-64')
                result_b, details_b = kernels.score(weights, inputs, backend + '-64')
            self.assertEqual(result_a, [[1, 2, 3], [5, 4, 3]])
            self.assertEqual(result_b, [[1, 2, 3], [5, 4, 3]])
            self.assertEqual(details_a['total_bytes'], total_a)
            self.assertEqual(details_b['total_bytes'], total_b)
            self.assertEqual(fake.events.count('memory'), 12)

            reused_fake = FakeCuPy(hip=hip,
                                   memory_values=[(free, total_a)] * 6 + [(free, total_b)] * 6)
            with self.subTest(backend=backend, reused=True), \
                    patch.dict(sys.modules, {'cupy': reused_fake}):
                adapter = kernels._CuPyBackend(backend)
                result_a, details_a = kernels.score(weights, inputs, backend + '-64',
                                                    backend=adapter)
                result_b, details_b = kernels.score(weights, inputs, backend + '-64',
                                                    backend=adapter)
            self.assertEqual(result_a, [[1, 2, 3], [5, 4, 3]])
            self.assertEqual(result_b, [[1, 2, 3], [5, 4, 3]])
            self.assertEqual(details_a['total_bytes'], total_a)
            self.assertEqual(details_b['total_bytes'], total_b)
            self.assertEqual(reused_fake.events.count('memory'), 12)

    def test_failure_releases_pool_and_never_returns_result(self):
        for stage in ('asarray', 'empty', 'compile', 'launch', 'sync', 'get'):
            fake = FakeCuPy(fail_at=stage)
            # Array.get records directly, so replace it for the readback failure case.
            if stage == 'get':
                def failing_get(array):
                    fake.event('get')
                get_patch = patch.object(FakeCuPy.Array, 'get', failing_get)
            else:
                get_patch = patch.object(FakeCuPy.Array, 'get', FakeCuPy.Array.get)
            with self.subTest(stage=stage), get_patch, patch.dict(sys.modules, {'cupy': fake}):
                with self.assertRaisesRegex(kernels.KernelError, '^cuda_execution_failed$'):
                    kernels.score([[1]], [[1]], 'cuda-64')
            self.assertEqual(fake.events[-2:], ['exit_allocator', 'free_pool'])


class BackendProbeTests(unittest.TestCase):
    def test_probe_is_stable_and_never_dispatches(self):
        for name, hip in [('cuda', False), ('rocm', True)]:
            fake = FakeCuPy(hip=hip)
            with self.subTest(backend=name), patch.dict(sys.modules, {'cupy': fake}):
                a = kernels.probe(name, 16)
                b = kernels.probe(name, 16)
            self.assertEqual(a, b)
            self.assertEqual(set(a), {'backend', 'device_key', 'free_bytes', 'total_bytes', 'reserve_bytes'})
            self.assertEqual(a['backend'], name)
            self.assertRegex(a['device_key'], '^[0-9a-f]{64}$')
            self.assertEqual(fake.events, ['memory', 'memory'])
            json.dumps(a, allow_nan=False)

    def test_rocm_launch_and_backend_confusion_denied(self):
        for variant, block in [('rocm-64', 64), ('rocm-128', 128)]:
            fake = FakeCuPy(hip=True)
            with self.subTest(variant=variant), patch.dict(sys.modules, {'cupy': fake}):
                result, info = kernels.score([[1, -1]], [[3, 2]], variant)
            self.assertEqual(result, [[1]])
            self.assertEqual((info['backend'], info['block_size']), ('rocm', block))
            self.assertEqual(fake.launch[1], (block,))
            self.assertLess(fake.events.index('launch'), fake.events.index('sync'))
        for requested, hip in [('cuda', True), ('rocm', False)]:
            fake = FakeCuPy(hip=hip)
            with self.subTest(requested=requested), patch.dict(sys.modules, {'cupy': fake}):
                with self.assertRaisesRegex(kernels.KernelError, '^unverified_device$'):
                    kernels.probe(requested)
                with self.assertRaisesRegex(kernels.KernelError, '^unverified_device$'):
                    kernels.score([[1]], [[1]], requested + '-64')
            self.assertEqual(fake.events, [])
        b = Fake()
        with self.assertRaisesRegex(kernels.KernelError, '^unverified_device$'):
            kernels.score([[1]], [[1]], 'rocm-64', backend=b)
        self.assertEqual(b.calls, [])
        b.name = 'rocm'
        self.assertEqual(kernels.score([[1]], [[1]], 'rocm-64', backend=b)[1]['backend'], 'rocm')

    def test_invalid_current_ordinal_is_refused_for_both_backend_names(self):
        for name, hip in [('cuda', False), ('rocm', True)]:
            for ordinal in (False, 0.0):
                fake = FakeCuPy(hip=hip, ordinal=ordinal)
                with self.subTest(backend=name, ordinal=ordinal), patch.dict(sys.modules, {'cupy': fake}):
                    with self.assertRaisesRegex(kernels.KernelError, '^unverified_device$'):
                        kernels.probe(name)
                    with self.assertRaisesRegex(kernels.KernelError, '^unverified_device$'):
                        kernels.score([[1]], [[1]], name + '-64')
                self.assertNotIn('pool', fake.events)

    def test_maximum_legal_memory_totals_probe_and_score_for_both_backends(self):
        maximum = 2**63 - 1
        for name, hip in [('cuda', False), ('rocm', True)]:
            fake = FakeCuPy(hip=hip, memory_values=[(maximum, maximum)] * 8)
            with self.subTest(backend=name), patch.dict(sys.modules, {'cupy': fake}):
                info = kernels.probe(name)
                result, details = kernels.score([[1]], [[1]], name + '-64')
            self.assertEqual(info['total_bytes'], maximum)
            self.assertEqual(details['total_bytes'], maximum)
            self.assertEqual(result, [[1]])

    def test_overrange_free_memory_is_refused_before_allocation(self):
        maximum = 2**63 - 1
        for name, hip in [('cuda', False), ('rocm', True)]:
            fake = FakeCuPy(hip=hip, memory_values=[(maximum + 1, maximum + 1)] * 2)
            with self.subTest(backend=name), patch.dict(sys.modules, {'cupy': fake}):
                with self.assertRaisesRegex(kernels.KernelError, '^invalid_memory_info$'):
                    kernels.probe(name)
                with self.assertRaisesRegex(kernels.KernelError, '^invalid_memory_info$'):
                    kernels.score([[1]], [[1]], name + '-64')
            self.assertNotIn('pool', fake.events)

    def test_late_invalid_memory_read_refuses_scores_and_releases_pool(self):
        maximum = 2**63 - 1
        for name, hip in [('cuda', False), ('rocm', True)]:
            # Initial admission and the pre-allocation recheck succeed. The next
            # read rejects an over-range total after weights were allocated.
            fake = FakeCuPy(hip=hip, memory_values=[(maximum, maximum), (maximum, maximum),
                                                    (maximum, maximum + 1)])
            with self.subTest(backend=name), patch.dict(sys.modules, {'cupy': fake}):
                with self.assertRaisesRegex(kernels.KernelError, '^invalid_memory_info$'):
                    kernels.score([[1]], [[1]], name + '-64')
            self.assertEqual(fake.events[-3:], ['memory', 'exit_allocator', 'free_pool'])
            self.assertEqual(fake.events.count('asarray'), 1)
            self.assertNotIn('get', fake.events)

    def test_arch_device_runtime_and_memory_refusals(self):
        for arch in (b'gfx', b'gfx90z', b'notgfx90a', b'', b'gfx90a' + b'x' * 130):
            fake = FakeCuPy(hip=True, arch=arch)
            with self.subTest(arch=arch), patch.dict(sys.modules, {'cupy': fake}):
                with self.assertRaisesRegex(kernels.KernelError, '^unverified_device$'):
                    kernels.probe('rocm')
                self.assertEqual(fake.events, [])
        for update in ({'getDeviceCount': lambda: 2}, {'getDevice': lambda: 1},
                       {'is_hip': 0}, {'runtimeGetVersion': lambda: 0}):
            fake = FakeCuPy()
            for key, value in update.items(): setattr(fake.cuda.runtime, key, value)
            with self.subTest(update=update), patch.dict(sys.modules, {'cupy': fake}):
                with self.assertRaisesRegex(kernels.KernelError, '^unverified_device$'):
                    kernels.probe('cuda')
                self.assertEqual(fake.events, [])
        fake = FakeCuPy()
        fake.cuda.runtime.memGetInfo = lambda: (kernels.RESERVE_BYTES + 11, 2 * kernels.RESERVE_BYTES)
        with patch.dict(sys.modules, {'cupy': fake}):
            self.assertEqual(kernels.probe('cuda', 11)['free_bytes'], kernels.RESERVE_BYTES + 11)
            with self.assertRaisesRegex(kernels.KernelError, '^insufficient_memory$'):
                kernels.probe('cuda', 12)
        for workspace in (-1, True, 2**63, '1'):
            with self.assertRaisesRegex(kernels.KernelError, '^invalid_workspace$'):
                kernels.probe('cuda', workspace)
        with self.assertRaisesRegex(kernels.KernelError, '^unsupported_backend$'):
            kernels.probe('cpu')

    def test_recognized_architecture_names_and_future_cuda(self):
        for arch in (b'gfx90a', b'gfx942', b'gfx1030', b'gfx1100', b'gfx1200'):
            fake = FakeCuPy(hip=True, arch=arch)
            with self.subTest(arch=arch), patch.dict(sys.modules, {'cupy': fake}):
                self.assertEqual(kernels.probe('rocm')['backend'], 'rocm')
                self.assertEqual(kernels.score([[1]], [[2]], 'rocm-64')[0], [[2]])
        fake = FakeCuPy()
        fake.cuda.runtime.getDeviceProperties = lambda _: {'major': 20, 'minor': 0, 'name': b'Future GPU'}
        with patch.dict(sys.modules, {'cupy': fake}):
            self.assertEqual(kernels.probe('cuda')['backend'], 'cuda')

    def test_wrong_runtime_refused_before_device_enumeration(self):
        for requested, hip in [('cuda', True), ('rocm', False)]:
            fake = FakeCuPy(hip=hip)
            def forbidden():
                self.fail('incompatible runtime enumerated devices')
            fake.cuda.runtime.getDeviceCount = forbidden
            with self.subTest(requested=requested), patch.dict(sys.modules, {'cupy': fake}):
                with self.assertRaisesRegex(kernels.KernelError, '^unverified_device$'):
                    kernels.probe(requested)
                with self.assertRaisesRegex(kernels.KernelError, '^unverified_device$'):
                    kernels.score([[1]], [[1]], requested + '-64')

    def test_fingerprint_changes_for_backend_or_model_without_exposing_metadata(self):
        a, b = FakeCuPy(), FakeCuPy(hip=True)
        with patch.dict(sys.modules, {'cupy': a}): cuda = kernels.probe('cuda')
        with patch.dict(sys.modules, {'cupy': b}): rocm = kernels.probe('rocm')
        self.assertNotEqual(cuda['device_key'], rocm['device_key'])
        self.assertNotIn('Fake GPU', json.dumps(cuda))
        a.cuda.runtime.getDeviceProperties = lambda device: {'major': 8, 'minor': 0, 'name': b'Other GPU'}
        with patch.dict(sys.modules, {'cupy': a}): changed = kernels.probe('cuda')
        self.assertNotEqual(cuda['device_key'], changed['device_key'])


if __name__ == '__main__':
    unittest.main()
