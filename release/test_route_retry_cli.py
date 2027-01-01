"""Offline CLI tests carrying a synthetic retry selection through all stages."""
import copy
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import test_routes
from common import Hold, decode, encode, save, sha, utc
from routes import Gate, Proofs, Routes, STAGES

PRIVATE_MARKER = 'PRIVATE_RETRY_MARKER_7c42'
CHECK_AT = utc('2002-01-01T00:00:00Z')
ROUTES_CLI = Path(__file__).with_name('routes.py')


def build_survey(previous=None, attempt='attempt'):
    """Reuse test_routes.Checker survey setup without duplicating its test class."""
    helper = test_routes.Checker('test_retry_selection_rebinds_every_receipt')
    helper.setUp()
    helper.complete_survey(previous=previous, attempt=attempt)
    return (copy.deepcopy(helper.raw), copy.deepcopy(helper.bindings),
            copy.deepcopy(helper.s), copy.deepcopy(helper.catalog),
            copy.deepcopy(helper.data))


def derive_stage_keys(raw, bindings, *, previous):
    """Derive expected consumed receipt keys per stage from the fixture."""
    roles = bindings['roles']
    spec = raw['actionGates']['survey']
    pre = ({'task/' + task for task in spec['tasks']} |
           {'evidence/' + tag for tag in spec['preEvidence']})
    certify = pre | {'task/' + roles['certificate'], 'decision/certificate'}
    ready = certify | {'task/' + roles['readiness'], 'decision/readiness'}
    execute = ready | {'action/explicit-grant'}
    if previous is not None:
        execute.add('previous/reconciled')
    post = (execute | {'action/attempt', 'task/' + roles['execution'], 'decision/execution'} |
            {'post/survey/' + tag for tag in spec['postEvidence']})
    return {
        'pre': pre,
        'certify': certify,
        'ready': ready,
        'execute': execute,
        'post': post,
    }


def subset_receipts(receipts, keys):
    return {key: receipts[key] for key in keys}


class RetryRouteCliTests(unittest.TestCase):
    def run_cli(self, graph, adapter, catalog_path, pin, bundle_path, stage):
        command = [
            sys.executable, '-BEs', str(ROUTES_CLI),
            '--routes', str(graph),
            '--bindings', str(adapter),
            '--catalog', str(catalog_path),
            '--bundle', str(bundle_path),
            '--stage', stage,
            '--pin', pin,
        ]
        return subprocess.run(command, capture_output=True)

    def write_bundle(self, bundle_path, selection, receipts):
        bundle_path.write_bytes(encode(dict(selection=selection, receipts=receipts)) + b'\n')

    def gate_check(self, raw, bindings, selection, catalog, receipts, stage):
        proofs = Proofs(selection, catalog, receipts, CHECK_AT)
        return Gate(Routes(raw, bindings), selection, proofs).check(stage)

    def assert_cli_hold(self, result, expected_reason=None):
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(result.stdout, b'')
        self.assertTrue(result.stderr.startswith(b'HOLD: '), result.stderr)
        self.assertNotIn(b'Traceback', result.stderr)
        self.assertNotIn(PRIVATE_MARKER.encode(), result.stderr)
        if expected_reason is not None:
            self.assertIn(expected_reason.encode(), result.stderr)

    def assert_stage_matches(self, graph, adapter, catalog_path, pin, bundle_path,
                             raw, bindings, selection, catalog, receipts, stage, expected_keys):
        self.write_bundle(bundle_path, selection, receipts)
        result = self.run_cli(graph, adapter, catalog_path, pin, bundle_path, stage)
        self.assertEqual(result.returncode, 0, result.stderr)
        payload = decode(result.stdout)
        used = self.gate_check(raw, bindings, selection, catalog, receipts, stage)
        self.assertEqual(set(used), expected_keys)
        self.assertEqual(payload, dict(stage=stage, matched=len(expected_keys), authority='NONE'))
        self.assertEqual(payload['matched'], len(used))

    def test_retry_progresses_through_all_five_stages_with_single_pinned_catalog(self):
        previous = test_routes.h('previous')
        raw, bindings, selection, catalog, full_receipts = build_survey(
            previous=previous, attempt='retry-attempt')
        expected_by_stage = derive_stage_keys(raw, bindings, previous=previous)

        with tempfile.TemporaryDirectory(dir=os.environ['LAB_SCRATCH'], prefix='fixture-') as tmp:
            directory = Path(tmp)
            graph = directory / 'graph'
            adapter = directory / 'adapter'
            catalog_path = directory / 'catalog'
            bundle_path = directory / 'bundle'
            catalog['routes'] = save(graph, raw)
            catalog['bindings'] = save(adapter, bindings)
            pin = save(catalog_path, catalog)

            for stage in STAGES:
                with self.subTest(stage=stage):
                    expected = expected_by_stage[stage]
                    presented = subset_receipts(full_receipts, expected)
                    self.assert_stage_matches(
                        graph, adapter, catalog_path, pin, bundle_path,
                        raw, bindings, selection, catalog, presented, stage, expected)

    def test_missing_retry_and_execution_evidence_blocks_at_exact_stage(self):
        previous = test_routes.h('previous')
        raw, bindings, selection, catalog, full_receipts = build_survey(
            previous=previous, attempt='retry-attempt')
        expected_by_stage = derive_stage_keys(raw, bindings, previous=previous)
        cases = (
            ('previous/reconciled', 'execute'),
            ('action/explicit-grant', 'execute'),
            ('action/attempt', 'post'),
            ('post/survey/filed', 'post'),
        )

        with tempfile.TemporaryDirectory(dir=os.environ['LAB_SCRATCH'], prefix='fixture-') as tmp:
            directory = Path(tmp)
            graph = directory / 'graph'
            adapter = directory / 'adapter'
            catalog_path = directory / 'catalog'
            bundle_path = directory / 'bundle'
            catalog['routes'] = save(graph, raw)
            catalog['bindings'] = save(adapter, bindings)
            pin = save(catalog_path, catalog)

            for missing_key, block_stage in cases:
                with self.subTest(missing=missing_key, blocked_at=block_stage):
                    # Keep the single complete retry catalog pinned; omit only
                    # the target receipt from the presented bundle.
                    presented = {k: v for k, v in full_receipts.items() if k != missing_key}
                    block_index = STAGES.index(block_stage)

                    for stage in STAGES[:block_index]:
                        self.assert_stage_matches(
                            graph, adapter, catalog_path, pin, bundle_path,
                            raw, bindings, selection, catalog, presented,
                            stage, expected_by_stage[stage])

                    self.write_bundle(bundle_path, selection, presented)
                    for stage in STAGES[block_index:]:
                        result = self.run_cli(
                            graph, adapter, catalog_path, pin, bundle_path, stage)
                        self.assert_cli_hold(result, 'missing or unverified receipt')
                        with self.assertRaisesRegex(Hold, 'missing or unverified receipt'):
                            self.gate_check(raw, bindings, selection, catalog, presented, stage)

    def test_first_attempt_control_completes_without_reconciliation(self):
        raw, bindings, selection, catalog, full_receipts = build_survey(
            previous=None, attempt='first-attempt')
        self.assertNotIn('previous/reconciled', full_receipts)
        expected_by_stage = derive_stage_keys(raw, bindings, previous=None)

        with tempfile.TemporaryDirectory(dir=os.environ['LAB_SCRATCH'], prefix='fixture-') as tmp:
            directory = Path(tmp)
            graph = directory / 'graph'
            adapter = directory / 'adapter'
            catalog_path = directory / 'catalog'
            bundle_path = directory / 'bundle'
            catalog['routes'] = save(graph, raw)
            catalog['bindings'] = save(adapter, bindings)
            pin = save(catalog_path, catalog)

            for stage in STAGES:
                with self.subTest(stage=stage):
                    expected = expected_by_stage[stage]
                    self.assertNotIn('previous/reconciled', expected)
                    presented = subset_receipts(full_receipts, expected)
                    self.assert_stage_matches(
                        graph, adapter, catalog_path, pin, bundle_path,
                        raw, bindings, selection, catalog, presented, stage, expected)

    def test_retry_with_re_pinned_premature_grant_holds_at_execute(self):
        previous = test_routes.h('previous')
        raw, bindings, selection, catalog, receipts = build_survey(
            previous=previous, attempt='retry-premature-grant')
        expected_by_stage = derive_stage_keys(raw, bindings, previous=previous)

        # Issue grant evidence before previous/reconciled and re-pin it so
        # the catalog check succeeds and chronology is what rejects execute.
        premature = receipts['action/explicit-grant'] | dict(issued='2001-01-05T23:59:59Z')
        receipts['action/explicit-grant'] = premature
        catalog['receipts']['action/explicit-grant'] = sha(encode(premature))

        with tempfile.TemporaryDirectory(dir=os.environ['LAB_SCRATCH'], prefix='fixture-') as tmp:
            directory = Path(tmp)
            graph = directory / 'graph'
            adapter = directory / 'adapter'
            catalog_path = directory / 'catalog'
            bundle_path = directory / 'bundle'
            catalog['routes'] = save(graph, raw)
            catalog['bindings'] = save(adapter, bindings)
            pin = save(catalog_path, catalog)

            for stage in ('pre', 'certify', 'ready'):
                with self.subTest(stage=stage):
                    self.assert_stage_matches(
                        graph, adapter, catalog_path, pin, bundle_path,
                        raw, bindings, selection, catalog, receipts,
                        stage, expected_by_stage[stage])

            self.write_bundle(bundle_path, selection, receipts)
            for stage in ('execute', 'post'):
                with self.subTest(stage=stage):
                    result = self.run_cli(
                        graph, adapter, catalog_path, pin, bundle_path, stage)
                    self.assert_cli_hold(result, 'stale, premature or expired evidence')
                    with self.assertRaisesRegex(Hold, 'stale, premature or expired evidence'):
                        self.gate_check(raw, bindings, selection, catalog, receipts, stage)

    def test_nonzero_hold_does_not_leak_private_marker_from_tampered_receipt(self):
        previous = test_routes.h('previous')
        raw, bindings, selection, catalog, receipts = build_survey(
            previous=previous, attempt='retry-marker')
        tampered = copy.deepcopy(receipts)
        tampered['action/explicit-grant']['evidence'] = PRIVATE_MARKER

        with tempfile.TemporaryDirectory(dir=os.environ['LAB_SCRATCH'], prefix='fixture-') as tmp:
            directory = Path(tmp)
            graph = directory / 'graph'
            adapter = directory / 'adapter'
            catalog_path = directory / 'catalog'
            bundle_path = directory / 'bundle'
            catalog['routes'] = save(graph, raw)
            catalog['bindings'] = save(adapter, bindings)
            pin = save(catalog_path, catalog)
            self.write_bundle(bundle_path, selection, tampered)

            result = self.run_cli(graph, adapter, catalog_path, pin, bundle_path, 'execute')
            self.assert_cli_hold(result, 'missing or unverified receipt')


if __name__ == '__main__':
    unittest.main()
