"""Installed manifest admission, real CPU evaluation and private input handling."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import tracemalloc
import unittest
from unittest.mock import patch

SKILL = Path(__file__).resolve().parents[1] / 'device-lab'
sys.path.insert(0, str(SKILL / 'scripts'))
import tune
import profiles


def wire(data):
    return json.dumps(data, separators=(',', ':')).encode()


def supplied_model():
    weights = [[int(r == i) for i in range(1024)] for r in range(4)]
    cases = {split: [{'tokens': [label, extra], 'label': label} for label in range(4)]
             for extra, split in enumerate(['baseline', 'dev', 'confirm-1'], 8)}
    return {'schema': 'device-lab/linear/1', 'weights': weights, 'cases': cases}


def supplied_gguf(path):
    return {
        'schema': 'device-lab/gguf/1',
        'model': {'family': 'example', 'revision': 'v1', 'tokenizer': 'test',
                  'variants': [{'id': 'control', 'path': str(path),
                                'sha256': '0' * 64, 'file_type': 1}]},
        'base': {'variant': 'control', 'n_ctx': 2048, 'n_batch': 32,
                 'n_threads': 1, 'use_mmap': True},
        'space': {'use_mmap': [False]},
        'cases': {split: [{'prompt': 'private-example-' + split, 'expected_token': 2}]
                  for split in ('baseline', 'dev', 'confirm-1')}}


class ProfileDispatch(unittest.TestCase):
    """Exercise dispatcher routing without invoking adapter implementations."""

    def test_missing_profile_uses_generated_plan_and_measure_only(self):
        plan, result = ('generated-plan', {'generated': ['only']}), {'generated': 'measurement'}
        with patch.object(profiles.model, 'plan', return_value=plan) as generated_plan, \
                patch.object(profiles.model, 'measure', return_value=result) as generated_measure, \
                patch.object(profiles.model, 'private_plan') as private_plan, \
                patch.object(profiles.model, 'private_measure') as private_measure, \
                patch.object(profiles.ADAPTERS['device-lab/gguf/1'], 'plan') as gguf_plan, \
                patch.object(profiles.ADAPTERS['device-lab/gguf/1'], 'measure') as gguf_measure, \
                patch.object(profiles.ADAPTERS['device-lab/onnx-classifier/1'], 'plan') as onnx_plan, \
                patch.object(profiles.ADAPTERS['device-lab/onnx-classifier/1'], 'measure') as onnx_measure:
            self.assertIs(profiles.plan(None, cuda=True, rocm=True), plan)
            config = {'opaque': object()}
            self.assertIs(profiles.measure(None, config, 'confirm-7', 91), result)
        generated_plan.assert_called_once_with(cuda=True, rocm=True)
        generated_measure.assert_called_once_with(config, 'confirm-7', 91)
        for mock in (private_plan, private_measure, gguf_plan, gguf_measure, onnx_plan, onnx_measure):
            mock.assert_not_called()

    def test_linear_private_dispatch_forwards_full_manifest_and_options(self):
        manifest = supplied_model()
        plan, result = ('private-plan', {'private': 'sentinel'}), {'private': 'measurement'}
        with patch.object(profiles.model, 'private_plan', return_value=plan) as private_plan, \
                patch.object(profiles.model, 'private_measure', return_value=result) as private_measure, \
                patch.object(profiles.model, 'plan') as generated_plan, \
                patch.object(profiles.model, 'measure') as generated_measure, \
                patch.object(profiles.ADAPTERS['device-lab/gguf/1'], 'plan') as gguf_plan, \
                patch.object(profiles.ADAPTERS['device-lab/gguf/1'], 'measure') as gguf_measure, \
                patch.object(profiles.ADAPTERS['device-lab/onnx-classifier/1'], 'plan') as onnx_plan, \
                patch.object(profiles.ADAPTERS['device-lab/onnx-classifier/1'], 'measure') as onnx_measure:
            self.assertIs(profiles.plan(manifest, cuda=True, rocm=True), plan)
            config = {'custom': ['sentinel']}
            self.assertIs(profiles.measure(manifest, config, 'confirm-3', 77), result)
        private_plan.assert_called_once_with(manifest, cuda=True, rocm=True)
        private_measure.assert_called_once_with(manifest, config, 'confirm-3', 77)
        for mock in (generated_plan, generated_measure, gguf_plan, gguf_measure, onnx_plan, onnx_measure):
            mock.assert_not_called()

    def test_named_adapters_get_manifest_and_measurement_arguments(self):
        for schema, adapter in profiles.ADAPTERS.items():
            with self.subTest(schema=schema):
                manifest = {'schema': schema, 'opaque': object()}
                plan, result = (schema, 'plan-sentinel'), (schema, 'measure-sentinel')
                config = {'configuration': object()}
                other = next(value for key, value in profiles.ADAPTERS.items() if key != schema)
                with patch.object(adapter, 'plan', return_value=plan) as adapter_plan, \
                        patch.object(adapter, 'measure', return_value=result) as adapter_measure, \
                        patch.object(other, 'plan') as other_plan, \
                        patch.object(other, 'measure') as other_measure, \
                        patch.object(profiles.model, 'plan') as generated_plan, \
                        patch.object(profiles.model, 'measure') as generated_measure, \
                        patch.object(profiles.model, 'private_plan') as private_plan, \
                        patch.object(profiles.model, 'private_measure') as private_measure:
                    self.assertIs(profiles.plan(manifest, cuda=False, rocm=False), plan)
                    self.assertIs(profiles.measure(manifest, config, 'dev', 29), result)
                adapter_plan.assert_called_once_with(manifest)
                adapter_measure.assert_called_once_with(manifest, config, 'dev', 29)
                for mock in (other_plan, other_measure, generated_plan, generated_measure,
                             private_plan, private_measure):
                    mock.assert_not_called()

    def test_invalid_profiles_and_adapter_failures_never_fall_back_or_retry(self):
        gguf, onnx = profiles.ADAPTERS['device-lab/gguf/1'], profiles.ADAPTERS['device-lab/onnx-classifier/1']
        invalid = ('not a manifest', [], 0, {'schema': 'unknown/1'})
        with patch.object(profiles.model, 'plan') as generated_plan, \
                patch.object(profiles.model, 'measure') as generated_measure, \
                patch.object(profiles.model, 'private_plan') as private_plan, \
                patch.object(profiles.model, 'private_measure') as private_measure, \
                patch.object(gguf, 'plan') as gguf_plan, patch.object(gguf, 'measure') as gguf_measure, \
                patch.object(onnx, 'plan') as onnx_plan, patch.object(onnx, 'measure') as onnx_measure:
            for profile in invalid:
                with self.subTest(profile=profile), self.assertRaises(ValueError):
                    profiles.plan(profile, cuda=False)
                with self.subTest(profile=profile), self.assertRaises(ValueError):
                    profiles.measure(profile, {}, 'dev', 17)
            for mock in (generated_plan, generated_measure, private_plan, private_measure,
                         gguf_plan, gguf_measure, onnx_plan, onnx_measure):
                mock.assert_not_called()

        for schema, adapter, other in (('device-lab/gguf/1', gguf, onnx),
                                       ('device-lab/onnx-classifier/1', onnx, gguf)):
            manifest = {'schema': schema, 'opaque': object()}
            with self.subTest(schema=schema), \
                    patch.object(adapter, 'plan', side_effect=RuntimeError('adapter plan failed')) as failed_plan, \
                    patch.object(adapter, 'measure', side_effect=RuntimeError('adapter measure failed')) as failed_measure, \
                    patch.object(other, 'plan') as other_plan, patch.object(other, 'measure') as other_measure, \
                    patch.object(profiles.model, 'plan') as generated_plan, \
                    patch.object(profiles.model, 'measure') as generated_measure:
                with self.assertRaisesRegex(RuntimeError, 'adapter plan failed'):
                    profiles.plan(manifest, cuda=False)
                with self.assertRaisesRegex(RuntimeError, 'adapter measure failed'):
                    profiles.measure(manifest, {}, 'dev', 17)
                failed_plan.assert_called_once_with(manifest)
                failed_measure.assert_called_once_with(manifest, {}, 'dev', 17)
                for mock in (other_plan, other_measure, generated_plan, generated_measure):
                    mock.assert_not_called()


class RecordingStream(BytesIO):
    def __init__(self, raw=b'', fragments=None, fail=False):
        super().__init__(raw)
        self.read_sizes = []
        self.read_lengths = []
        self.fragments = list(fragments or [])
        self.fail = fail
        self.eof_reads = 0

    def read(self, size=-1):
        self.read_sizes.append(size)
        if self.fail:
            raise OSError('read failed')
        if self.fragments:
            size = min(size, self.fragments.pop(0))
        result = super().read(size)
        self.read_lengths.append(len(result))
        if not result:
            self.eof_reads += 1
        return result

    def isatty(self):
        return False


class ProbeStream:
    """Return scripted values to verify the one-byte unpinned probe."""

    def __init__(self, first, *, terminal=False, later=b''):
        self.first = first
        self.terminal = terminal
        self.later = later
        self.read_sizes = []

    def isatty(self):
        return self.terminal

    def read(self, size=-1):
        self.read_sizes.append(size)
        if len(self.read_sizes) == 1:
            return self.first
        return self.later


class ProfileRead(unittest.TestCase):
    def pin(self, raw):
        return sha256(raw).hexdigest()

    def test_input_limit_accepts_exact_bytes_and_rejects_one_over(self):
        prefix = b'{"schema":"device-lab/linear/1","padding":"'
        suffix = b'"}'
        exact = prefix + b'x' * (profiles.MAX_INPUT - len(prefix) - len(suffix)) + suffix
        over = exact + b' '
        self.assertEqual(len(exact), profiles.MAX_INPUT)
        stream = RecordingStream(exact)
        self.assertEqual(profiles.read(stream, self.pin(exact))['schema'], profiles.LINEAR)
        self.assertEqual(stream.eof_reads, 1)
        consumed = 0
        for size, length in zip(stream.read_sizes, stream.read_lengths):
            self.assertLessEqual(size, profiles.MAX_INPUT + 1 - consumed)
            consumed += length
        stream = RecordingStream(over)
        with self.assertRaises(ValueError):
            profiles.read(stream, self.pin(over))
        self.assertEqual(stream.eof_reads, 0)
        consumed = 0
        for size, length in zip(stream.read_sizes, stream.read_lengths):
            self.assertLessEqual(size, profiles.MAX_INPUT + 1 - consumed)
            consumed += length

    def test_fragmented_utf8_and_split_final_newline_are_fully_read(self):
        raw = '{"schema":"device-lab/linear/1","label":"café"}\n'.encode()
        stream = RecordingStream(raw, fragments=[1] * len(raw))
        self.assertEqual(profiles.read(stream, self.pin(raw))['label'], 'café')
        self.assertEqual(stream.eof_reads, 1)
        self.assertEqual(stream.read_lengths[-2:], [1, 0])

    def test_pinned_valid_prefix_followed_by_extra_data_is_rejected(self):
        prefix = b'{"schema":"device-lab/linear/1"}'
        stream = RecordingStream(prefix + b' trailing', fragments=[len(prefix), 2, 5])
        with self.assertRaises(ValueError):
            profiles.read(stream, self.pin(prefix))
        self.assertEqual(stream.eof_reads, 1)

    def test_short_input_is_read_through_eof_before_json_rejection(self):
        raw = b'{"schema":"device-lab/linear/1"'
        stream = RecordingStream(raw, fragments=[3, 4, 1])
        with self.assertRaises(json.JSONDecodeError):
            profiles.read(stream, self.pin(raw))
        self.assertEqual(stream.eof_reads, 1)

    def test_read_error_and_invalid_read_are_rejected(self):
        with self.assertRaisesRegex(OSError, 'read failed'):
            profiles.read(RecordingStream(b'{}', fail=True), self.pin(b'{}'))

        class InvalidRead:
            def read(self, size):
                return None

        with self.assertRaises(ValueError):
            profiles.read(InvalidRead(), self.pin(b'{}'))

    def test_canonical_encoding_has_a_separate_limit(self):
        raw = json.dumps({'schema': profiles.LINEAR, 'padding': 'é' * 90000},
                         ensure_ascii=False, separators=(',', ':')).encode('utf-8')
        self.assertLessEqual(len(raw), profiles.MAX_INPUT)
        self.assertGreater(len(profiles.canonical(json.loads(raw))), profiles.MAX_INPUT)
        with self.assertRaises(ValueError):
            profiles.read(BytesIO(raw), self.pin(raw))

    def test_newline_is_part_of_the_pin(self):
        raw = b'{"schema":"device-lab/linear/1"}'
        newline = raw + b'\n'
        self.assertEqual(profiles.read(BytesIO(raw), self.pin(raw))['schema'], profiles.LINEAR)
        with self.assertRaises(ValueError):
            profiles.read(BytesIO(newline), self.pin(raw))
        self.assertEqual(profiles.read(BytesIO(newline), self.pin(newline))['schema'], profiles.LINEAR)

    def test_invalid_utf8_and_nested_duplicate_keys_are_rejected(self):
        invalid_utf8 = b'{"schema":"device-lab/linear/1","x":"\xff"}'
        with self.assertRaises(UnicodeDecodeError):
            profiles.read(BytesIO(invalid_utf8), self.pin(invalid_utf8))
        nested_duplicate = b'{"schema":"device-lab/linear/1","nested":{"x":1,"x":2}}'
        with self.assertRaisesRegex(ValueError, 'duplicate_key'):
            profiles.read(BytesIO(nested_duplicate), self.pin(nested_duplicate))

    def test_unpinned_empty_input_is_distinct_from_supplied_bytes(self):
        empty = RecordingStream()
        self.assertIsNone(profiles.read(empty, None))
        self.assertEqual(empty.read_sizes, [1])
        supplied = RecordingStream(b'{')
        with self.assertRaisesRegex(ValueError, 'manifest_pin_required'):
            profiles.read(supplied, None)
        self.assertEqual(supplied.read_sizes, [1])

    def test_unpinned_probe_accepts_only_binary_eof_and_terminal_shortcut(self):
        stream = ProbeStream(b'')
        self.assertIsNone(profiles.read(stream, None))
        self.assertEqual(stream.read_sizes, [1])

        terminal = ProbeStream(None, terminal=True)
        self.assertIsNone(profiles.read(terminal, None))
        self.assertEqual(terminal.read_sizes, [])

        supplied = ProbeStream(b'\0')
        with self.assertRaisesRegex(ValueError, 'manifest_pin_required'):
            profiles.read(supplied, None)
        self.assertEqual(supplied.read_sizes, [1])

    def test_unpinned_invalid_probe_rejects_without_reading_another_chunk_or_dispatching(self):
        invalid = (None, '', 0, False, bytearray(), b'xy')
        gguf = profiles.ADAPTERS['device-lab/gguf/1']
        onnx = profiles.ADAPTERS['device-lab/onnx-classifier/1']
        with patch.object(profiles.model, 'plan') as generated_plan, \
                patch.object(profiles.model, 'private_plan') as private_plan, \
                patch.object(gguf, 'plan') as gguf_plan, patch.object(onnx, 'plan') as onnx_plan:
            for response in invalid:
                stream = ProbeStream(response, later=b'')
                with self.subTest(response=response), \
                        self.assertRaisesRegex(ValueError, 'manifest_read_invalid'):
                    profile = profiles.read(stream, None)
                    profiles.plan(profile, cuda=False)
                self.assertEqual(stream.read_sizes, [1])
        for mock in (generated_plan, private_plan, gguf_plan, onnx_plan):
            mock.assert_not_called()

    def test_unpinned_probe_read_failure_propagates_without_retry(self):
        class FailingProbe(ProbeStream):
            def read(self, size=-1):
                self.read_sizes.append(size)
                raise OSError('probe failed')

        stream = FailingProbe(None)
        with self.assertRaisesRegex(OSError, 'probe failed'):
            profiles.read(stream, None)
        self.assertEqual(stream.read_sizes, [1])

    def test_rejected_private_input_cannot_select_generated_workload(self):
        prefix = b'{"schema":"device-lab/linear/1"}'
        stream = RecordingStream(prefix + b' extra', fragments=[len(prefix), 6])
        with patch.object(profiles, 'name', wraps=profiles.name) as name, \
                patch.object(profiles.model, 'plan') as generated_plan:
            with self.assertRaises(ValueError):
                profile = profiles.read(stream, self.pin(prefix))
                profiles.name(profile)
            name.assert_not_called()
            generated_plan.assert_not_called()


class OneByteStream:
    """Supply bytes one at a time without retaining a fragment list."""

    def __init__(self, source, *, fail_at=None):
        self._source = source
        self._fail_at = fail_at
        self.offset = 0
        self.reads = 0
        self.eof_reads = 0
        self.max_allowance = 0
        self.allowance_exceeded = False

    def isatty(self):
        return False

    def read(self, size=-1):
        self.reads += 1
        if size > self.max_allowance:
            self.max_allowance = size
        if size > profiles.MAX_INPUT + 1 - self.offset:
            self.allowance_exceeded = True
        if self._fail_at is not None and self.offset == self._fail_at:
            raise OSError('late read failed')
        if size <= 0 or self.offset >= len(self._source):
            self.eof_reads += 1
            return b''
        byte = self._source[self.offset:self.offset + 1]
        self.offset += 1
        return byte


class ProfileReadFragmented(unittest.TestCase):
    def _exact_manifest(self, marker='private-marker-value', text='café'):
        # Leave leading whitespace so raw UTF-8 hits MAX_INPUT while escaped
        # canonical JSON stays within MAX_INPUT.
        body = f'{{"label":"{text}","padding":"'.encode('utf-8')
        suffix = f'-{marker}","schema":"{profiles.LINEAR}"}}'.encode('utf-8')
        lead = b' ' * 16
        fill_len = profiles.MAX_INPUT - len(lead) - len(body) - len(suffix)
        self.assertGreater(fill_len, 0)
        return lead + body + b'x' * fill_len + suffix

    def _no_dispatch_patches(self):
        gguf = profiles.ADAPTERS['device-lab/gguf/1']
        onnx = profiles.ADAPTERS['device-lab/onnx-classifier/1']
        return (
            patch.object(profiles, 'name', wraps=profiles.name),
            patch.object(profiles.model, 'plan'),
            patch.object(profiles.model, 'private_plan'),
            patch.object(gguf, 'plan'),
            patch.object(onnx, 'plan'),
        )

    def test_exact_limit_one_byte_stream_with_split_multibyte_text(self):
        raw = self._exact_manifest(text='café-€')
        self.assertEqual(len(raw), profiles.MAX_INPUT)
        pin = sha256(raw).hexdigest()
        stream = OneByteStream(raw)
        data = profiles.read(stream, pin)
        self.assertEqual(data['schema'], profiles.LINEAR)
        self.assertEqual(data['label'], 'café-€')
        self.assertEqual(stream.offset, profiles.MAX_INPUT)
        self.assertEqual(stream.eof_reads, 1)
        self.assertEqual(stream.reads, profiles.MAX_INPUT + 1)
        self.assertFalse(stream.allowance_exceeded)

    def test_one_byte_stream_oversized_suffix_and_wrong_pin_refuse_without_leak_or_dispatch(self):
        marker = 'private-sentinel-xyz'
        raw = self._exact_manifest(marker=marker)
        over = raw + b' '
        wrong_pin = '0' * 64
        cases = (
            ('oversized suffix', over, sha256(raw).hexdigest()),
            ('wrong pin', raw, wrong_pin),
        )
        for label, payload, pin in cases:
            with self.subTest(label=label):
                stream = OneByteStream(payload)
                patches = self._no_dispatch_patches()
                with patches[0] as name, patches[1] as gen_plan, patches[2] as priv_plan, \
                        patches[3] as gguf_plan, patches[4] as onnx_plan, \
                        patch.object(profiles.json, 'loads', wraps=profiles.json.loads) as loads:
                    with self.assertRaisesRegex(ValueError, '^manifest_mismatch$') as raised:
                        profile = profiles.read(stream, pin)
                        profiles.plan(profile, cuda=False)
                self.assertNotIn(marker, str(raised.exception))
                loads.assert_not_called()
                self.assertFalse(stream.allowance_exceeded)
                if label == 'oversized suffix':
                    self.assertEqual(stream.offset, profiles.MAX_INPUT + 1)
                    self.assertEqual(stream.eof_reads, 0)
                else:
                    self.assertEqual(stream.offset, profiles.MAX_INPUT)
                    self.assertEqual(stream.eof_reads, 1)
                for mock in (name, gen_plan, priv_plan, gguf_plan, onnx_plan):
                    mock.assert_not_called()

    def test_one_byte_stream_late_read_error_propagates_without_leak_or_dispatch(self):
        marker = 'private-sentinel-late'
        raw = self._exact_manifest(marker=marker)
        pin = sha256(raw).hexdigest()
        for fail_at in (profiles.MAX_INPUT - 1, profiles.MAX_INPUT):
            with self.subTest(fail_at=fail_at):
                stream = OneByteStream(raw, fail_at=fail_at)
                patches = self._no_dispatch_patches()
                with patches[0] as name, patches[1] as gen_plan, patches[2] as priv_plan, \
                        patches[3] as gguf_plan, patches[4] as onnx_plan, \
                        patch.object(profiles.json, 'loads', wraps=profiles.json.loads) as loads:
                    with self.assertRaisesRegex(OSError, '^late read failed$') as raised:
                        profile = profiles.read(stream, pin)
                        profiles.plan(profile, cuda=False)
                self.assertNotIn(marker, str(raised.exception))
                self.assertEqual(stream.offset, fail_at)
                self.assertFalse(stream.allowance_exceeded)
                loads.assert_not_called()
                for mock in (name, gen_plan, priv_plan, gguf_plan, onnx_plan):
                    mock.assert_not_called()

    def test_fragmented_collection_uses_bounded_allocation_before_parsing(self):
        raw = self._exact_manifest(text='café')
        pin = sha256(raw).hexdigest()
        stream = OneByteStream(raw)
        observed = {}

        class StopAfterCollection(Exception):
            pass

        def isolated_hash(buffer):
            observed['current'], observed['peak'] = tracemalloc.get_traced_memory()
            raise StopAfterCollection()

        was_tracing = tracemalloc.is_tracing()
        if not was_tracing:
            tracemalloc.start()
        try:
            tracemalloc.reset_peak()
            with patch.object(profiles, 'sha256', side_effect=isolated_hash), \
                    patch.object(profiles.json, 'loads') as loads:
                with self.assertRaises(StopAfterCollection):
                    profiles.read(stream, pin)
        finally:
            if not was_tracing:
                tracemalloc.stop()

        loads.assert_not_called()
        self.assertIn('peak', observed)
        self.assertEqual(stream.offset, profiles.MAX_INPUT)
        self.assertEqual(stream.eof_reads, 1)
        # Contiguous buffer stays well below 2x MAX_INPUT (a list of 524k
        # one-byte fragments requires over 40 MiB).
        self.assertLess(observed['peak'], 2 * profiles.MAX_INPUT)


class ProfileVersions(unittest.TestCase):
    def test_generated_and_private_linear_profiles_do_not_look_up_packages(self):
        with patch.object(profiles, 'version', side_effect=AssertionError('unexpected lookup')) as lookup:
            self.assertEqual(profiles.versions(None), {})
            self.assertEqual(profiles.versions(supplied_model()), {})
        lookup.assert_not_called()

    def test_gguf_only_looks_up_its_distribution(self):
        profile = supplied_gguf('/not/read/model.gguf')
        with patch.object(profiles, 'version', return_value='7.8.9') as lookup:
            self.assertEqual(profiles.versions(profile), {'llama-cpp-python': '7.8.9'})
        lookup.assert_called_once_with('llama-cpp-python')

    def test_onnx_looks_up_declared_engines_in_order_and_maps_cuda_distribution(self):
        profile = {
            'schema': 'device-lab/onnx-classifier/1',
            'space': {'engine': ['openvino', 'onnxruntime-cuda', 'onnxruntime']},
        }
        returned = {
            'numpy': '1.26.4', 'onnx': '1.16.1', 'openvino': '2024.2',
            'onnxruntime-gpu': '1.18.0', 'onnxruntime': '1.18.1',
        }
        calls = []

        def distribution(package):
            calls.append(package)
            return returned[package]

        with patch.object(profiles, 'version', side_effect=distribution):
            self.assertEqual(profiles.versions(profile), returned)
        self.assertEqual(calls, ['numpy', 'onnx', 'openvino', 'onnxruntime-gpu', 'onnxruntime'])

    def test_missing_distribution_is_explicit_null_and_available_versions_are_exact(self):
        profile = {
            'schema': 'device-lab/onnx-classifier/1',
            'space': {'engine': ['onnxruntime', 'openvino']},
        }

        def distribution(package):
            if package == 'onnx':
                raise profiles.PackageNotFoundError(package)
            return {'numpy': ' 1.2+local ', 'onnxruntime': '9.0rc1', 'openvino': '4!3.1'}[package]

        with patch.object(profiles, 'version', side_effect=distribution):
            self.assertEqual(profiles.versions(profile), {
                'numpy': ' 1.2+local ', 'onnx': None,
                'onnxruntime': '9.0rc1', 'openvino': '4!3.1',
            })

    def test_repeated_snapshots_are_fresh_without_mutating_profile_or_first_result(self):
        profile = {
            'schema': 'device-lab/onnx-classifier/1',
            'space': {'engine': ['openvino']},
        }
        original = json.loads(json.dumps(profile))
        available = {'numpy': '1.0', 'onnx': '2.0'}

        def distribution(package):
            if package not in available:
                raise profiles.PackageNotFoundError(package)
            return available[package]

        with patch.object(profiles, 'version', side_effect=distribution):
            first = profiles.versions(profile)
            available.update({'numpy': '1.1', 'openvino': '3.0'})
            second = profiles.versions(profile)
        self.assertEqual(first, {'numpy': '1.0', 'onnx': '2.0', 'openvino': None})
        self.assertEqual(second, {'numpy': '1.1', 'onnx': '2.0', 'openvino': '3.0'})
        self.assertEqual(profile, original)

    def test_version_snapshots_do_not_import_runtimes_or_read_model_bytes(self):
        profile = supplied_gguf('/not/read/model.gguf')
        real_import = __import__

        def guarded_import(name, *args, **kwargs):
            if name.split('.')[0] in {'llama_cpp', 'onnxruntime', 'openvino', 'numpy', 'onnx'}:
                raise AssertionError(f'unexpected runtime import: {name}')
            return real_import(name, *args, **kwargs)

        with patch.object(profiles, 'version', return_value='1'), \
                patch('builtins.__import__', side_effect=guarded_import), \
                patch('builtins.open', side_effect=AssertionError('unexpected file read')):
            self.assertEqual(profiles.versions(profile), {'llama-cpp-python': '1'})


class InstalledProfiles(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        dest = cls.root / 'installed lab'
        shutil.copytree(SKILL, dest)
        cls.script = str(dest / 'scripts' / 'tune.py')

    def invoke(self, action, payload, *opts, code=0, sign=True):
        args = [sys.executable, '-IB', self.script, action, *opts]
        if sign:
            args.extend(['--manifest-sha256', sha256(payload).hexdigest()])
        p = subprocess.run(args, input=payload, cwd=self.root, timeout=20,
                           env={'HOME': str(self.root), 'PATH': '/usr/bin:/bin'},
                           capture_output=True)
        self.assertEqual(p.returncode, code, p.stderr or p.stdout[-512:])
        self.assertNotIn(b'private-example-', p.stdout + p.stderr)
        self.assertNotIn(str(self.root).encode(), p.stdout + p.stderr)
        self.assertNotIn(b'"weights"', p.stdout + p.stderr)
        return p.stdout

    def test_operator_weight_matrix_and_confirmations(self):
        raw = wire(supplied_model())
        plan = json.loads(self.invoke('plan', raw, '--trials', '2'))
        self.assertEqual(plan['missing_confirmations'], [2])
        self.assertEqual(plan['workload'], 'device-lab/linear/1')
        self.assertFalse(self.invoke('run', raw, '--trials', '2', code=2))
        log = self.invoke('run', raw, '--trials', '1', '--axes', 'engine')
        self.assertEqual(json.loads(log.splitlines()[-1])['data']['baseline']['correct'], 4)
        result = json.loads(self.invoke('verify', log, sign=False))
        self.assertEqual(result['workload'], plan['workload'])
        self.assertEqual(result['trials'][0]['change'], {'engine': 'sparse'})

    def test_missing_pin_duplicate_key_bad_digest_and_unapproved_model(self):
        raw = wire(supplied_model())
        self.assertFalse(self.invoke('plan', raw, sign=False, code=2))
        self.assertFalse(self.invoke('plan', raw, '--manifest-sha256', '0' * 64, sign=False, code=2))
        self.assertFalse(self.invoke('plan', b'{"schema":"ignore",' + raw[1:], code=2))
        self.assertFalse(self.invoke('plan', b'{"schema":"external-command"}', code=2))

    def test_gguf_plan_is_read_only_and_worker_refuses_changed_artifact(self):
        path = self.root / 'private-example-artifact.gguf'
        raw = wire(supplied_gguf(path))
        plan = json.loads(self.invoke('plan', raw, '--trials', '1'))
        self.assertEqual(plan['plan']['space']['use_mmap'], [True, False])
        self.assertFalse(self.invoke('plan', raw, '--cuda', code=2))
        path.write_bytes(b'changed')
        log = self.invoke('baseline', raw, code=3)
        self.assertEqual(json.loads(log.splitlines()[-1])['data']['baseline']['error'],
                         'sha256_mismatch')
        replay = json.loads(self.invoke('verify', log, sign=False, code=3))
        self.assertEqual(replay['workload'], 'device-lab/gguf/1')
        self.assertIsNone(replay['recommendation'])

    def test_onnx_plan_and_missing_graph_refusal(self):
        base = dict(engine='onnxruntime', model='fp32', context=16,
                    padding='context', memory='default')
        raw = wire({'schema': 'device-lab/onnx-classifier/1', 'pad_id': 0,
                    'models': {'fp32': {'path': str(self.root / 'private-example-absent.onnx'),
                                         'sha256': '0' * 64, 'precision': 'fp32', 'family': 'example'}},
                    'baseline': base, 'space': {k: [v] for k, v in base.items()},
                    'cases': {'baseline': [{'input_ids': [1], 'expected': 0}],
                              'dev': [{'input_ids': [2], 'expected': 0}]}})
        self.assertEqual(json.loads(self.invoke('plan', raw))['plan']['base']['model'], 'fp32')
        log = self.invoke('baseline', raw, code=3)
        self.assertEqual(json.loads(log.splitlines()[-1])['data']['baseline']['error'],
                         'artifact_unavailable')
        replay = json.loads(self.invoke('verify', log, sign=False, code=3))
        self.assertEqual(replay['workload'], 'device-lab/onnx-classifier/1')
        self.assertIsNone(replay['recommendation'])

        # A strict GPU pin removes CPU choices from the routed plan. The
        # original choices and their packages must still match the profile.
        model = json.loads(raw)
        model['space']['engine'].append('onnxruntime-cuda')
        header = json.loads(self.invoke('plan', wire(model), '--backend', 'cuda', '--trials', '0'))
        self.assertEqual(header['plan']['space']['engine'], ['onnxruntime-cuda'])
        tune.validate_workload(header)
        for engine in ('dense', 'openvino'):
            route = dict(header['route'], initial_engine=engine,
                         engine_options=[engine, 'onnxruntime-cuda'])
            with self.subTest(engine=engine), self.assertRaises(ValueError):
                tune.validate_workload(dict(header, route=route))


class WorkerMeasure(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import worker
        cls.worker = worker
        from core import digest
        cls.digest = staticmethod(digest)

    def payload(self):
        profile = supplied_model()
        state = {'affinity_cpus': [2, 4], 'scheduler_policy': 0,
                 'nice': 0, 'address_soft_bytes': 0, 'address_hard_bytes': 0}
        controls = {'affinity': 'inherit', 'scheduler': 'inherit',
                    'nice_delta': 0, 'address_mib': 0}
        config = {'engine': 'sparse', 'precision': 'i16', 'context': 64,
                  'memory': 'stream', 'batch': 32, **controls}
        return {'kind': 'arm', 'build': 'build-pin', 'controls': self.digest(state),
                'backend': 'cpu', 'device_index': None, 'device_key': None,
                'config': config, 'split': 'baseline', 'seed': 17,
                'profile': profile, 'binding': self.digest(profile), 'runtimes': {}}, state

    def test_early_admission_refusals_do_not_apply_controls_or_infer(self):
        worker = self.worker
        failures = (
            ('installed build', 'build_changed', lambda p, s: p.update(build='wrong')),
            ('parent snapshot', 'control_drift', lambda p, s: p.update(controls=self.digest({'changed': True}))),
            ('profile contents', 'manifest_drift', lambda p, s: p['profile'].update(extra='changed')),
            ('runtime map', 'runtime_drift', lambda p, s: p.update(runtimes={'unexpected': '1'})),
            ('CPU device selection', 'invalid_device_selection', lambda p, s: p.update(device_index=0)),
        )
        for label, refusal, change in failures:
            with self.subTest(label=label):
                payload, state = self.payload()
                change(payload, state)
                with patch('resource.getrusage') as getrusage, \
                     patch.object(worker.system, 'parent_state', return_value=state), \
                     patch.object(worker.system, 'control_space', return_value=(dict(affinity='inherit', scheduler='inherit', nice_delta=0, address_mib=0), {})), \
                     patch.object(worker.system, 'apply_controls') as apply, \
                     patch.object(profiles, 'versions', return_value={}), \
                     patch.object(profiles, 'measure') as measure, \
                     patch.object(tune, 'build_digest', return_value='build-pin'):
                    with self.assertRaisesRegex(ValueError, refusal):
                        worker.measure(payload)
                    apply.assert_not_called()
                    measure.assert_not_called()
                    getrusage.assert_not_called()

    def probe_payload(self):
        payload, state = self.payload()
        return {'kind': 'probe', 'build': 'build-pin',
                'controls': self.digest(state), 'backend': 'cuda',
                'device_index': 0}, state

    def test_probe_rechecks_build_before_returning_evidence(self):
        worker = self.worker
        payload, state = self.probe_payload()
        evidence = {'device_key': 'device-a', 'free_bytes': 123}
        cases = (('stable', ['build-pin', 'build-pin'], None),
                 ('changed', ['build-pin', 'changed-build'], 'build_changed'),
                 ('unreadable', ['build-pin', OSError('read failed')], 'read failed'))
        for label, observations, error in cases:
            with self.subTest(label=label), \
                 patch.object(worker.system, 'parent_state', return_value=state), \
                 patch('kernels.probe', return_value=evidence) as probe, \
                 patch.object(tune, 'build_digest', side_effect=observations) as build:
                if error:
                    with self.assertRaisesRegex(Exception, error):
                        worker.measure(payload)
                else:
                    self.assertEqual(worker.measure(payload), {'probe': evidence})
                self.assertEqual(build.call_count, 2)
                probe.assert_called_once_with('cuda')

    def test_cpu_arm_rechecks_build_after_last_readback(self):
        worker = self.worker
        cases = (('stable', ['build-pin', 'build-pin'], None),
                 ('changed on final readback', ['build-pin', 'changed-build'], 'build_changed'),
                 ('unreadable on final readback', ['build-pin', OSError('read failed')], 'read failed'))
        for label, observations, error in cases:
            with self.subTest(label=label):
                payload, state = self.payload()
                settings = {k: payload['config'][k] for k in
                            ('affinity', 'scheduler', 'nice_delta', 'address_mib')}
                applied = {**settings, **state}
                result = {'details': {'score': 4}, 'effective': {}, 'total': 4, 'peak_bytes': 0}
                with patch.object(worker.system, 'parent_state', return_value=state), \
                     patch.object(worker.system, 'control_space', return_value=(settings, {})), \
                     patch.object(worker.system, 'apply_controls', return_value=applied), \
                     patch.object(profiles, 'versions', return_value={}) as versions, \
                     patch.object(profiles, 'measure', return_value=result) as measure, \
                     patch.object(tune, 'build_digest', side_effect=observations) as build:
                    if error:
                        with self.assertRaisesRegex(Exception, error):
                            worker.measure(payload)
                    else:
                        self.assertIs(worker.measure(payload), result)
                    self.assertEqual(build.call_count, 2)
                    self.assertEqual(versions.call_count, 2)
                    measure.assert_called_once()

    def test_valid_arm_measures_and_detects_parent_drift_after_evaluation(self):
        worker = self.worker
        payload, state = self.payload()
        profile = payload['profile']
        result = {'details': {}, 'effective': {}, 'total': 4, 'peak_bytes': 0}
        settings = {k: payload['config'][k] for k in ('affinity', 'scheduler', 'nice_delta', 'address_mib')}
        with patch.object(worker.system, 'parent_state', side_effect=[state, {**state, 'nice': 1}]), \
             patch.object(worker.system, 'control_space', return_value=(dict(affinity='inherit', scheduler='inherit', nice_delta=0, address_mib=0), {})), \
             patch.object(worker.system, 'apply_controls', return_value={**settings, **state}) as apply, \
             patch.object(profiles, 'versions', return_value={}) as versions, \
             patch.object(profiles, 'measure', return_value=result) as measure, \
             patch.object(tune, 'build_digest', return_value='build-pin'), \
             patch('resource.getrusage', return_value=type('Usage', (), {'ru_maxrss': 1})()):
            with self.assertRaisesRegex(ValueError, 'control_drift'):
                worker.measure(payload)
        apply.assert_called_once_with({'affinity': 'inherit', 'scheduler': 'inherit',
                                       'nice_delta': 0, 'address_mib': 0})
        measure.assert_called_once_with(profile, {k: v for k, v in payload['config'].items()
                                                  if k not in {'affinity', 'scheduler', 'nice_delta', 'address_mib'}},
                                        'baseline', 17)
        versions.assert_called_once_with(profile)

    def test_runtime_inventory_is_rechecked_after_measurement(self):
        worker = self.worker
        cases = (
            ('changed version', {'engine-runtime': '1.0'}, {'engine-runtime': '2.0'}),
            ('disappearance', {'engine-runtime': '1.0'}, {'engine-runtime': None}),
            ('appearance after missing', {'engine-runtime': None}, {'engine-runtime': '1.0'}),
        )
        for label, original, fresh in cases:
            with self.subTest(label=label):
                payload, state = self.payload()
                payload['runtimes'] = original
                result = {'details': {}, 'effective': {}, 'total': 4, 'peak_bytes': 0}
                with patch.object(worker.system, 'parent_state', return_value=state), \
                     patch.object(worker.system, 'control_space', return_value=(dict(affinity='inherit', scheduler='inherit', nice_delta=0, address_mib=0), {})), \
                     patch.object(worker.system, 'apply_controls', return_value={
                         **{k: payload['config'][k] for k in
                            ('affinity', 'scheduler', 'nice_delta', 'address_mib')}, **state}), \
                     patch.object(profiles, 'versions', side_effect=[original, fresh]) as versions, \
                     patch.object(profiles, 'measure', return_value=result) as measure, \
                     patch.object(tune, 'build_digest', return_value='build-pin'), \
                     patch('resource.getrusage') as getrusage:
                    with self.assertRaisesRegex(ValueError, '^runtime_drift$') as raised:
                        worker.measure(payload)
                self.assertNotIn('engine-runtime', str(raised.exception))
                self.assertNotIn('1.0', str(raised.exception))
                self.assertNotIn('2.0', str(raised.exception))
                self.assertEqual(versions.call_count, 2)
                versions.assert_called_with(payload['profile'])
                measure.assert_called_once()
                getrusage.assert_not_called()

    def test_unchanged_runtime_inventory_returns_measured_result(self):
        worker = self.worker
        payload, state = self.payload()
        snapshot = {}
        payload['runtimes'] = snapshot
        result = {'details': {}, 'effective': {}, 'total': 4, 'peak_bytes': 0}
        with patch.object(worker.system, 'parent_state', return_value=state), \
             patch.object(worker.system, 'control_space', return_value=(dict(affinity='inherit', scheduler='inherit', nice_delta=0, address_mib=0), {})), \
             patch.object(worker.system, 'apply_controls', return_value={
                 **{k: payload['config'][k] for k in
                    ('affinity', 'scheduler', 'nice_delta', 'address_mib')}, **state}), \
             patch.object(profiles, 'versions', side_effect=[dict(snapshot), dict(snapshot)]) as versions, \
             patch.object(profiles, 'measure', return_value=result) as measure, \
             patch.object(tune, 'build_digest', return_value='build-pin'), \
             patch('resource.getrusage', return_value=type('Usage', (), {'ru_maxrss': 1})()):
            returned = worker.measure(payload)
        self.assertIs(returned, result)
        self.assertEqual(versions.call_count, 2)
        versions.assert_called_with(payload['profile'])
        measure.assert_called_once()

    def accelerator_payload(self):
        payload, state = self.payload()
        payload.update(backend='cuda', device_index=0, device_key='device-a')
        payload['config'].update(engine='cuda-64', batch=32)
        return payload, state

    @staticmethod
    def accelerator_result():
        mib = 1024 * 1024
        return {'details': {'batch': 32, 'kernel_backend': 'cuda',
                            'kernel_variant': 'cuda-64', 'kernel_block_size': 64,
                            'kernel_dispatches': 1, 'kernel_synchronized': True,
                            'kernel_parity_verified': True,
                            'kernel_elapsed_ns': 1,
                            'kernel_free_bytes_before': 900 * mib,
                            'kernel_total_bytes': 2 * 1024 * mib,
                            'kernel_workspace_bytes': 100 * mib,
                            'kernel_reserve_bytes': 768 * mib},
                'effective': {}, 'total': 4, 'peak_bytes': 0}

    def accelerator_probe(self, key='device-a', free=900):
        return {'backend': 'cuda', 'device_key': key, 'free_bytes': free}

    def test_accelerator_wrong_initial_device_prevents_inference(self):
        worker = self.worker
        payload, state = self.accelerator_payload()
        before = self.accelerator_probe(key='other-device')
        with patch.object(worker.system, 'parent_state', return_value=state), \
             patch.object(worker.system, 'control_space', return_value=(dict(affinity='inherit', scheduler='inherit', nice_delta=0, address_mib=0), {})), \
             patch.object(worker.system, 'apply_controls', return_value={**payload['config'], **state}), \
             patch.object(profiles, 'versions', return_value={}), \
             patch.object(profiles, 'measure') as measure, \
             patch('kernels.probe', return_value=before) as probe, \
             patch.object(tune, 'build_digest', return_value='build-pin'):
            with self.assertRaisesRegex(ValueError, 'device_changed'):
                worker.measure(payload)
        measure.assert_not_called()
        probe.assert_called_once_with('cuda')

    def test_accelerator_dispatch_failure_still_checks_final_device(self):
        worker = self.worker
        payload, state = self.accelerator_payload()
        result = self.accelerator_result()
        result['details']['kernel_dispatches'] = 0
        observations = [self.accelerator_probe(), self.accelerator_probe(key='other-device')]
        with patch.object(worker.system, 'parent_state', return_value=state), \
             patch.object(worker.system, 'control_space', return_value=(dict(affinity='inherit', scheduler='inherit', nice_delta=0, address_mib=0), {})), \
             patch.object(worker.system, 'apply_controls', return_value={**payload['config'], **state}), \
             patch.object(profiles, 'versions', return_value={}), \
             patch.object(profiles, 'measure', return_value=result) as measure, \
             patch('kernels.probe', side_effect=observations) as probe, \
             patch.object(tune, 'build_digest', return_value='build-pin'):
            with self.assertRaisesRegex(ValueError, 'device_changed'):
                worker.measure(payload)
        measure.assert_called_once()
        self.assertEqual(probe.call_count, 2)

    def test_accelerator_final_device_change_prevents_returning_result(self):
        worker = self.worker
        payload, state = self.accelerator_payload()
        observations = [self.accelerator_probe(), self.accelerator_probe(key='other-device')]
        with patch.object(worker.system, 'parent_state', return_value=state), \
             patch.object(worker.system, 'control_space', return_value=(dict(affinity='inherit', scheduler='inherit', nice_delta=0, address_mib=0), {})), \
             patch.object(worker.system, 'apply_controls', return_value={**payload['config'], **state}), \
             patch.object(profiles, 'versions', return_value={}), \
             patch.object(profiles, 'measure', return_value=self.accelerator_result()) as measure, \
             patch('kernels.probe', side_effect=observations) as probe, \
             patch.object(tune, 'build_digest', return_value='build-pin'):
            with self.assertRaisesRegex(ValueError, 'device_changed'):
                worker.measure(payload)
        measure.assert_called_once()
        self.assertEqual(probe.call_args_list, [unittest.mock.call('cuda'), unittest.mock.call('cuda')])

    def test_accelerator_invalid_dispatch_evidence_cannot_succeed(self):
        worker = self.worker
        payload, state = self.accelerator_payload()
        result = self.accelerator_result()
        result['details']['kernel_dispatches'] = 0
        with patch.object(worker.system, 'parent_state', return_value=state), \
             patch.object(worker.system, 'control_space', return_value=(dict(affinity='inherit', scheduler='inherit', nice_delta=0, address_mib=0), {})), \
             patch.object(worker.system, 'apply_controls', return_value={**payload['config'], **state}), \
             patch.object(profiles, 'versions', return_value={}), \
             patch.object(profiles, 'measure', return_value=result) as measure, \
             patch('kernels.probe', return_value=self.accelerator_probe()) as probe, \
             patch.object(tune, 'build_digest', return_value='build-pin'):
            with self.assertRaisesRegex(ValueError, 'missing_dispatch'):
                worker.measure(payload)
        measure.assert_called_once()
        self.assertEqual(probe.call_count, 2)

    def test_accelerator_matching_devices_report_observations_and_call_order(self):
        worker = self.worker
        payload, state = self.accelerator_payload()
        before, after = self.accelerator_probe(free=900), self.accelerator_probe(free=875)
        events = []
        applied = {k: payload['config'][k] for k in ('affinity', 'scheduler', 'nice_delta', 'address_mib')}
        applied.update(state)

        def parent():
            events.append('parent')
            return state

        def control_space():
            events.append('control_space')
            return dict(affinity='inherit', scheduler='inherit', nice_delta=0, address_mib=0), {}

        def apply(settings):
            events.append('apply_controls')
            self.assertEqual(settings, {k: payload['config'][k] for k in
                                        ('affinity', 'scheduler', 'nice_delta', 'address_mib')})
            return applied

        def versions(profile):
            events.append('versions')
            return {}

        def probe(target):
            events.append('probe')
            return (before, after)[events.count('probe') - 1]

        def measure(profile, config, split, seed):
            events.append('measure')
            self.assertEqual(config, {k: v for k, v in payload['config'].items()
                                      if k not in {'affinity', 'scheduler', 'nice_delta', 'address_mib'}})
            return self.accelerator_result()

        with patch.object(worker.system, 'parent_state', side_effect=parent), \
             patch.object(worker.system, 'control_space', side_effect=control_space), \
             patch.object(worker.system, 'apply_controls', side_effect=apply), \
             patch.object(profiles, 'versions', side_effect=versions), \
             patch.object(profiles, 'measure', side_effect=measure), \
             patch('kernels.probe', side_effect=probe), \
             patch.object(tune, 'build_digest', return_value='build-pin'), \
             patch('resource.getrusage', return_value=type('Usage', (), {'ru_maxrss': 2})()):
            result = worker.measure(payload)

        self.assertEqual(events, ['parent', 'versions', 'control_space', 'apply_controls',
                                  'probe', 'measure', 'probe', 'parent', 'versions'])
        self.assertEqual(result['details']['executed_backend'], 'cuda')
        self.assertEqual(result['details']['device_key'], 'device-a')
        self.assertEqual(result['details']['free_device_bytes_before'], 900)
        self.assertEqual(result['details']['free_device_bytes_after'], 875)
        self.assertEqual(result['details']['controls_sha256'], self.digest(applied))
        self.assertEqual(result['effective'], {k: payload['config'][k] for k in
                                               ('affinity', 'scheduler', 'nice_delta', 'address_mib')})
        self.assertEqual(result['peak_bytes'], 2048)

    def test_accelerator_build_drift_at_final_readback_refuses_evidence(self):
        worker = self.worker
        payload, state = self.accelerator_payload()
        settings = {k: payload['config'][k] for k in
                    ('affinity', 'scheduler', 'nice_delta', 'address_mib')}
        applied = {**settings, **state}
        probes = [self.accelerator_probe(), self.accelerator_probe(free=875)]
        result = self.accelerator_result()
        with patch.object(worker.system, 'parent_state', return_value=state), \
             patch.object(worker.system, 'control_space', return_value=(settings, {})), \
             patch.object(worker.system, 'apply_controls', return_value=applied), \
             patch.object(profiles, 'versions', return_value={}) as versions, \
             patch.object(profiles, 'measure', return_value=result) as measure, \
             patch('kernels.probe', side_effect=probes) as probe, \
             patch.object(tune, 'build_digest', side_effect=['build-pin', 'changed-build']) as build:
            with self.assertRaisesRegex(ValueError, '^build_changed$'):
                worker.measure(payload)
        self.assertEqual(build.call_count, 2)
        self.assertEqual(probe.call_count, 2)
        self.assertEqual(versions.call_count, 2)
        versions.assert_called_with(payload['profile'])
        measure.assert_called_once()


if __name__ == '__main__':
    unittest.main()
