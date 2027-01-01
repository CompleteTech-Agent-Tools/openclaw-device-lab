"""Review scope switching projects only the matching scope at the same journal tip."""

from dataclasses import replace
import json
import unittest

from measurement import Journal, Review
from .support import Synthetic, context, h


SCOPE_FIELDS = ('release_id', 'build_id', 'plan_id', 'plan_digest', 'registry_id')


def _scope_dict(ctx):
    return {k: ctx[k] for k in SCOPE_FIELDS}


def _snapshot_private_tree(root):
    files = {}
    for path in sorted(root.rglob('*')):
        if path.is_file():
            files[path.relative_to(root).as_posix()] = path.read_bytes()
    return files


def _review_for(tip, scope, confirmations):
    return Review(
        tip,
        scope['release_id'],
        scope['build_id'],
        scope['plan_id'],
        scope['plan_digest'],
        scope['registry_id'],
        confirmations,
        frozenset(),
    )


def _eligible_ordinals(view):
    return [row['ordinal'] for row in view['history'] if row['eligible']]


class ReviewScopeSwitchTests(Synthetic):
    def _build_scopes(self):
        base = _scope_dict(context())
        return {
            'base': base,
            'release': {**base, 'release_id': h('release-alt')},
            'build': {**base, 'build_id': h('build-alt')},
            'registry': {**base, 'registry_id': h('registry-alt')},
            'plan_id': {**base, 'plan_id': 'P98'},
            'plan_digest': {**base, 'plan_digest': h('plan-alt')},
        }

    def _append_attempt(self, flow, tag, scope, *, occupied_ns=2_000_000_000, peak_bytes=500):
        flow.complete(
            before={
                **scope,
                'request_id': f'private-req-{tag}',
                'session_id': f'private-sess-{tag}',
                'transaction_id': f'private-tx-{tag}',
            },
            result=flow.result(occupied_ns=occupied_ns, peak_bytes=peak_bytes),
        )

    def test_switching_review_scopes_at_same_tip_and_after_append(self):
        # Synthetic live-format records only, used solely to exercise the gate.
        flow = self.new('live')
        scopes = self._build_scopes()

        # Interleave completed attempts with identical performance inputs across scopes.
        # Ordinal 2 is faster and smaller than ordinal 1, but outside base scope.
        # Ordinal 7 is slower and dominated inside base scope.
        self._append_attempt(flow, 'base_fast', scopes['base'], occupied_ns=2_000_000_000, peak_bytes=500)
        self._append_attempt(flow, 'release_faster', scopes['release'], occupied_ns=1_000_000_000, peak_bytes=400)
        self._append_attempt(flow, 'build', scopes['build'])
        self._append_attempt(flow, 'registry', scopes['registry'])
        self._append_attempt(flow, 'plan_id', scopes['plan_id'])
        self._append_attempt(flow, 'plan_digest', scopes['plan_digest'])
        self._append_attempt(flow, 'base_slow', scopes['base'], occupied_ns=4_000_000_000, peak_bytes=600)

        tip = flow.j.verify()
        all_confirmations = frozenset(flow.confirmations)
        self.assertEqual(len(all_confirmations), 7)

        # Combination whose field values each appear in some row, matching no single row.
        no_match_scope = {
            **scopes['base'],
            'release_id': scopes['release']['release_id'],
            'build_id': scopes['build']['build_id'],
        }

        reviews = {
            name: _review_for(tip, scope, all_confirmations)
            for name, scope in {**scopes, 'no_match': no_match_scope}.items()
        }
        # Snapshots differ only in the scope fields; tip, confirmations and revoked match.
        for review in reviews.values():
            self.assertEqual(review.tip, tip)
            self.assertEqual(review.confirmations, all_confirmations)
            self.assertEqual(review.revoked, frozenset())

        expected = {
            'base': ([1, 7], [1]),
            'release': ([2], [2]),
            'build': ([3], [3]),
            'registry': ([4], [4]),
            'plan_id': ([5], [5]),
            'plan_digest': ([6], [6]),
            'no_match': ([], []),
        }

        before_files = _snapshot_private_tree(flow.path)
        sequence = [
            'base', 'release', 'no_match', 'build', 'base',
            'registry', 'plan_id', 'plan_digest', 'release', 'base',
        ]
        raw_by_scope = {}
        for name in sequence:
            raw = flow.j.project(reviews[name])
            view = json.loads(raw)
            self.assertEqual(view['realm'], 'live')
            self.assertEqual(len(view['history']), 7)
            self.assertEqual(_eligible_ordinals(view), expected[name][0], name)
            self.assertEqual(view['confirmed_frontier'], expected[name][1], name)
            self.assertTrue(all(r['reported_confirmation'] == 'confirmed' for r in view['history']))
            for private in (b'private-req-', b'private-sess-', b'private-tx-',
                            b'synthetic-private', b'synthetic-rationale'):
                self.assertNotIn(private, raw)
            if name in raw_by_scope:
                self.assertEqual(raw, raw_by_scope[name], name)
            else:
                raw_by_scope[name] = raw

        # Check exact rate/peak values for the base and faster out-of-scope rows.
        base_rows = json.loads(raw_by_scope['base'])['history']
        self.assertEqual(base_rows[0]['vu_per_min_ratio'], [210, 1])
        self.assertEqual(base_rows[0]['peak_bytes'], 500)
        self.assertTrue(base_rows[0]['eligible'])
        self.assertEqual(base_rows[1]['vu_per_min_ratio'], [420, 1])
        self.assertEqual(base_rows[1]['peak_bytes'], 400)
        self.assertFalse(base_rows[1]['eligible'])
        self.assertEqual(base_rows[6]['vu_per_min_ratio'], [105, 1])
        self.assertEqual(base_rows[6]['peak_bytes'], 600)
        self.assertTrue(base_rows[6]['eligible'])

        # Alternate snapshots after reopening the journal.
        reopened = Journal(flow.base, 'live')
        self.assertEqual(reopened.verify(), tip)
        for name in reversed(sequence):
            raw = reopened.project(reviews[name])
            self.assertEqual(raw, raw_by_scope[name], name)

        # Repeated projections leave private records untouched.
        self.assertEqual(_snapshot_private_tree(flow.path), before_files)
        self.assertEqual(reopened.verify(), tip)

        # Append a new faster attempt in base scope. Old reviews are now stale.
        self._append_attempt(flow, 'base_newest', scopes['base'], occupied_ns=1_000_000_000, peak_bytes=450)
        new_tip = flow.j.verify()
        self.assertNotEqual(new_tip, tip)

        for name, stale_review in reviews.items():
            stale_view = json.loads(reopened.project(stale_review))
            self.assertEqual(_eligible_ordinals(stale_view), [], name)
            self.assertEqual(stale_view['confirmed_frontier'], [], name)

        # Refreshed reviews at the new tip work and advance the base frontier to ordinal 8.
        refreshed_confirmations = frozenset(flow.confirmations)
        self.assertEqual(len(refreshed_confirmations), 8)
        refreshed_expected = {**expected, 'base': ([1, 7, 8], [8])}
        for name, old_review in reviews.items():
            fresh = replace(old_review, tip=new_tip, confirmations=refreshed_confirmations)
            view = json.loads(reopened.project(fresh))
            self.assertEqual(_eligible_ordinals(view), refreshed_expected[name][0], name)
            self.assertEqual(view['confirmed_frontier'], refreshed_expected[name][1], name)

    def test_fixture_records_remain_ineligible_under_matching_review_scope(self):
        flow = self.new('fixture')
        scopes = self._build_scopes()

        self._append_attempt(flow, 'base', scopes['base'], occupied_ns=2_000_000_000, peak_bytes=500)
        self._append_attempt(flow, 'release', scopes['release'], occupied_ns=1_000_000_000, peak_bytes=400)

        tip = flow.j.verify()
        confirmations = frozenset(flow.confirmations)
        before_files = _snapshot_private_tree(flow.path)

        reviews = {
            name: _review_for(tip, scopes[name], confirmations)
            for name in ('base', 'release')
        }
        reopened = Journal(flow.base, 'fixture')
        self.assertEqual(reopened.verify(), tip)

        for target in (flow.j, reopened):
            for name in ('base', 'release', 'base'):
                view = json.loads(target.project(reviews[name]))
                self.assertEqual(view['realm'], 'fixture')
                self.assertEqual(_eligible_ordinals(view), [])
                self.assertEqual(view['confirmed_frontier'], [])
                self.assertEqual([r['origin'] for r in view['history']], ['dry_run', 'dry_run'])
                self.assertTrue(all(r['reported_confirmation'] == 'confirmed'
                                    for r in view['history']))

        self.assertEqual(_snapshot_private_tree(flow.path), before_files)


if __name__ == '__main__':
    unittest.main()
