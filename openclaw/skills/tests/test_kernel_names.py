"""Deterministic offline tests for exact str types on kernel variants and proof keys."""
from itertools import permutations
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'device-lab' / 'scripts'))
import kernels


class RecordingFake:
    verified = True
    visible_devices = 1

    def __init__(self, name='cuda', proof_override=None):
        self.name = name
        self.proof_override = proof_override
        self.memory_queries = 0
        self.calls = []

    def memory_info(self):
        self.memory_queries += 1
        return 2 * kernels.RESERVE_BYTES, 2 * kernels.RESERVE_BYTES

    def execute(self, weights, inputs, block_size, workspace):
        self.calls.append((weights, inputs, block_size, workspace))
        result = [[sum(a * b for a, b in zip(row, weight)) for weight in weights] for row in inputs]
        if self.proof_override is not None:
            proof = self.proof_override(block_size)
        else:
            proof = {'dispatches': 1, 'synchronized': True, 'block_size': block_size}
        return result, proof


class StrKeySubclass(str):
    pass


class CustomProofKey:
    def __init__(self, text):
        self._text = text

    def __hash__(self):
        return hash(self._text)

    def __eq__(self, other):
        return other == self._text


class VariantNameTypeTests(unittest.TestCase):
    def test_str_subclass_variant_with_overridden_split_rejected_before_backend(self):
        weights = [[2, -1], [0, 3]]
        inputs = [[1, 4]]

        for base_variant, spoofed_parts in [('cuda-64', ('cuda', '32')),
                                            ('rocm-128', ('rocm', '16'))]:
            split_calls = []

            class SpoofSplitVariant(str):
                def split(self, sep=None, maxsplit=-1):
                    split_calls.append((sep, maxsplit))
                    return spoofed_parts

            variant = SpoofSplitVariant(base_variant)
            backend = RecordingFake(name=spoofed_parts[0])
            with self.subTest(variant=base_variant), \
                    patch.object(kernels, '_CuPyBackend',
                                 side_effect=AssertionError('default backend reached')):
                with self.assertRaisesRegex(kernels.KernelError, '^unsupported_variant$'):
                    kernels.score(weights, inputs, variant, backend=backend)
            self.assertEqual(split_calls, [])
            self.assertEqual(backend.memory_queries, 0)
            self.assertEqual(backend.calls, [])

    def test_str_subclass_overriding_eq_and_non_str_variant_rejected_before_backend(self):
        weights = [[1]]
        inputs = [[2]]

        class SpoofEqStrVariant(str):
            def __eq__(self, other):
                return other == 'cuda-64'

            def split(self, sep=None, maxsplit=-1):
                raise AssertionError('variant.split should not be called')

        class NonStrVariant:
            def __eq__(self, other):
                return other == 'cuda-64'

            def split(self, sep=None, maxsplit=-1):
                raise AssertionError('variant.split should not be called')

        for label, variant in [('str_eq_subclass', SpoofEqStrVariant('invalid')),
                               ('non_str_eq_object', NonStrVariant())]:
            backend = RecordingFake(name='cuda')
            with self.subTest(case=label), \
                    patch.object(kernels, '_CuPyBackend',
                                 side_effect=AssertionError('default backend reached')):
                with self.assertRaisesRegex(kernels.KernelError, '^unsupported_variant$'):
                    kernels.score(weights, inputs, variant, backend=backend)
            self.assertEqual(backend.memory_queries, 0)
            self.assertEqual(backend.calls, [])


class DispatchProofKeyTypeTests(unittest.TestCase):
    EXPECTED_KEYS = ('dispatches', 'synchronized', 'block_size')

    def test_non_exact_str_proof_keys_rejected(self):
        weights = [[2, -1], [0, 3]]
        inputs = [[3, 5]]

        for target_key in self.EXPECTED_KEYS:
            for key_label, key_factory in [('str_subclass', StrKeySubclass),
                                           ('non_str_custom', CustomProofKey)]:
                def make_proof(block_size, key=target_key, factory=key_factory):
                    values = {
                        'dispatches': 1,
                        'synchronized': True,
                        'block_size': block_size,
                    }
                    return {
                        (factory(name) if name == key else name): val
                        for name, val in values.items()
                    }

                backend = RecordingFake(name='cuda', proof_override=make_proof)
                with self.subTest(target_key=target_key, key_kind=key_label), \
                        patch.object(kernels, '_CuPyBackend',
                                     side_effect=AssertionError('default backend reached')):
                    with self.assertRaisesRegex(kernels.KernelError, '^dispatch_unverified$'):
                        kernels.score(weights, inputs, 'cuda-64', backend=backend)
                self.assertEqual(backend.memory_queries, 1)
                self.assertEqual(len(backend.calls), 1)

    def test_plain_str_proof_keys_accepted_in_all_orders(self):
        weights = [[2, -1], [0, 3]]
        inputs = [[3, 5]]
        expected = [[1, 15]]

        for order in permutations(self.EXPECTED_KEYS):
            def make_proof(block_size, key_order=order):
                values = {
                    'dispatches': 1,
                    'synchronized': True,
                    'block_size': block_size,
                }
                return {name: values[name] for name in key_order}

            backend = RecordingFake(name='cuda', proof_override=make_proof)
            with self.subTest(order=order), \
                    patch.object(kernels, '_CuPyBackend',
                                 side_effect=AssertionError('default backend reached')):
                result, details = kernels.score(weights, inputs, 'cuda-64', backend=backend)
            self.assertEqual(result, expected)
            self.assertEqual(details['backend'], 'cuda')
            self.assertEqual(details['variant'], 'cuda-64')
            self.assertEqual(details['block_size'], 64)
            self.assertEqual(details['dispatches'], 1)
            self.assertIs(details['synchronized'], True)
            self.assertIs(details['parity_verified'], True)

    def test_supported_variants_succeed_with_matching_fake_adapter(self):
        weights = [[2, -1, 0], [0, 0, 0], [-1, 1, 2]]
        inputs = [[3, 5, -2], [-7, 8, 3]]
        expected = [[1, 0, -2], [-22, 0, 21]]

        for variant, expected_backend, expected_block in [
            ('cuda-64', 'cuda', 64),
            ('cuda-128', 'cuda', 128),
            ('rocm-64', 'rocm', 64),
            ('rocm-128', 'rocm', 128),
        ]:
            backend = RecordingFake(name=expected_backend)
            with self.subTest(variant=variant), \
                    patch.object(kernels, '_CuPyBackend',
                                 side_effect=AssertionError('default backend reached')):
                result, details = kernels.score(weights, inputs, variant, backend=backend)
            self.assertEqual(result, expected)
            self.assertEqual(details['backend'], expected_backend)
            self.assertEqual(details['variant'], variant)
            self.assertEqual(details['block_size'], expected_block)
            self.assertEqual(details['dispatches'], 1)
            self.assertIs(details['synchronized'], True)
            self.assertIs(details['parity_verified'], True)
            self.assertEqual(len(backend.calls), 1)
            self.assertEqual(backend.calls[0][2], expected_block)


if __name__ == '__main__':
    unittest.main()
