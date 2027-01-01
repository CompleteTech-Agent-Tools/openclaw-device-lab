"""Offline in-memory route tests for a conditionless retention alias."""
import unittest

from common import Hold, encode, sha, utc
from routes import Gate, Proofs, Routes, SIMPLE
from test_routes import fixture, h, scope

NOW = utc('2002-01-01T00:00:00Z')
UNTIL = '2099-01-01T00:00:00Z'

ALIAS = 'retention-alias'
BOTH_SCOPE = 'both-retention-requests'

PROMOTION_TAGS = (
    'actual-matching-source',
    'fresh-confirmation',
    'scientific-decision',
    'verified-promotion',
)
WINNER_TAGS = (
    'signed-winner',
    'verified-winner',
    'matching-readback',
)
BOOT_TAGS = (
    'class-controls',
    'actual-treatment',
    'independent-readback',
    'recovery-reserve',
    'operation-recheck',
    'fresh-grant',
    'fenced-lease',
    'boot-inverse',
)
OPERATION_TAGS = tuple(SIMPLE['operation'].split())


class RetentionAliasRoutes(unittest.TestCase):
    def setUp(self):
        self.raw, self.bindings = fixture()
        self.roles = self.bindings['roles']
        self.target = self.roles['retention']
        self.promotion = self.roles['promotion']
        self.operation = self.roles['operation']
        self.boot_task = self.raw['classAssignments'][self.bindings['bootClass']]
        rows = {row['id']: row for row in self.raw['dispatch']}
        self.raw['dispatch'].append(dict(id=ALIAS, requires=list(rows[self.target]['requires'])))
        self.raw['equivalentRequests'] = {ALIAS: self.target}
        self.raw['scopedGates'][BOTH_SCOPE] = scope([ALIAS, self.target], [])
        self.devices = [h('unit'), h('second-unit')]

    def select(self, kind, name, *, variant='base', devices=None, classes=('restart',),
               release=None, source='sample'):
        self.selection = dict(
            kind=kind,
            name=name,
            candidate=h('candidate'),
            release=h('active') if release is None else release,
            artifact=h('artifact'),
            attempt=h('attempt'),
            previous=None,
            variant=variant,
            classes=list(classes),
            devices=list(self.devices if devices is None else devices),
            source=source,
        )
        self.data = {}
        self.catalog = dict(
            routes=sha(encode(self.raw)),
            bindings=sha(encode(self.bindings)),
            selection=sha(encode(self.selection)),
            receipts={},
        )

    def add(self, key, issued='2001-01-01T00:00:00Z', *, verdict=None, **overrides):
        if verdict is None:
            verdict = 'ACCEPT' if key.startswith('task/') else 'PASS'
        proof = dict(
            key=key,
            binding=self.catalog['selection'],
            issuer='synthetic',
            reviewer='separate',
            evidence=h(key),
            review=h('review:' + key),
            verdict=verdict,
            issued=issued,
            expires=UNTIL,
        ) | overrides
        self.data[key] = proof
        self.catalog['receipts'][key] = sha(encode(proof))
        return proof

    def drop(self, key):
        del self.data[key]
        del self.catalog['receipts'][key]

    def build(self, *, kind='task', name=ALIAS, variant='base', devices=None,
              classes=('restart',), include_target_acceptance=False,
              include_boot=None, include_operation=None,
              winner_prefix=None, promotion_time='2001-01-02T00:00:00Z',
              boot_time='2001-01-05T00:00:00Z',
              winner_time='2001-01-06T00:00:00Z',
              alias_time='2001-01-07T00:00:00Z',
              target_time='2001-01-07T00:00:00Z'):
        selected_devices = list(self.devices if devices is None else devices)
        self.select(kind, name, variant=variant, devices=selected_devices, classes=classes)

        if include_boot is None:
            include_boot = variant == 'reboot'
        if include_operation is None:
            include_operation = include_boot

        # Ordinary promotion prerequisite and its per-device proofs.
        self.add('task/sample', '2001-01-01T00:00:00Z')
        for device in selected_devices:
            for tag in PROMOTION_TAGS:
                self.add(f'check/{self.promotion}/{device}/{tag}', '2001-01-01T00:00:00Z')
        self.add(f'task/{self.promotion}', promotion_time)

        # Boot class and its required operation prerequisite.
        if include_operation:
            for device in selected_devices:
                for tag in OPERATION_TAGS:
                    self.add(f'check/{self.operation}/{device}/{tag}', '2001-01-03T00:00:00Z')
            self.add(f'task/{self.operation}', '2001-01-03T00:00:00Z')
        if include_boot:
            for device in selected_devices:
                for tag in BOOT_TAGS:
                    self.add(f'check/{self.boot_task}/{device}/{tag}', '2001-01-04T00:00:00Z')
            self.add(f'task/{self.boot_task}', boot_time)

        # Retention winner checks live under the target unless deliberately misplaced.
        prefix = self.target if winner_prefix is None else winner_prefix
        for device in selected_devices:
            for tag in WINNER_TAGS:
                self.add(f'check/{prefix}/{device}/{tag}', winner_time)

        # Distinct acceptances for the alias and its target.
        self.add(f'task/{ALIAS}', alias_time)
        if include_target_acceptance:
            self.add(f'task/{self.target}', target_time)

    def expected_keys(self, *, variant, devices, include_target_acceptance=False):
        keys = {'task/sample', f'task/{self.promotion}', f'task/{ALIAS}'}
        for device in devices:
            keys.update(f'check/{self.promotion}/{device}/{tag}' for tag in PROMOTION_TAGS)
            keys.update(f'check/{self.target}/{device}/{tag}' for tag in WINNER_TAGS)
        if variant == 'reboot':
            keys.update({f'task/{self.operation}', f'task/{self.boot_task}'})
            for device in devices:
                keys.update(f'check/{self.operation}/{device}/{tag}' for tag in OPERATION_TAGS)
                keys.update(f'check/{self.boot_task}/{device}/{tag}' for tag in BOOT_TAGS)
        if include_target_acceptance:
            keys.add(f'task/{self.target}')
        return keys

    def check(self, stage='pre'):
        proofs = Proofs(self.selection, self.catalog, self.data, NOW)
        return Gate(Routes(self.raw, self.bindings), self.selection, proofs).check(stage)

    def held(self, reason='.', stage='pre'):
        with self.assertRaisesRegex(Hold, reason):
            self.check(stage)

    def test_alias_is_conditionless_and_shares_target_parents(self):
        self.assertNotIn(ALIAS, self.raw['conditions'])
        self.assertIn(self.target, self.raw['conditions'])
        rows = {row['id']: row['requires'] for row in self.raw['dispatch']}
        self.assertEqual(rows[ALIAS], rows[self.target])
        self.assertEqual(self.raw['equivalentRequests'][ALIAS], self.target)

    def test_exact_receipts_consumed_for_base_and_reboot_in_both_device_orders(self):
        for variant in ('base', 'reboot'):
            for order in (self.devices, list(reversed(self.devices))):
                with self.subTest(variant=variant, order=order):
                    self.build(variant=variant, devices=order, include_target_acceptance=True)
                    used = self.check()
                    expected = self.expected_keys(
                        variant=variant,
                        devices=order,
                        include_target_acceptance=False,
                    )
                    self.assertEqual(set(used), expected)
                    self.assertNotIn(f'task/{self.target}', used)
                    self.assertFalse(any(k.startswith(f'check/{ALIAS}/') for k in used))
                    if variant == 'base':
                        self.assertNotIn(f'task/{self.boot_task}', used)
                        self.assertFalse(any(k.startswith(f'check/{self.boot_task}/') for k in used))

    def test_alias_requires_target_winner_checks_and_its_own_acceptance(self):
        for variant in ('base', 'reboot'):
            for order in (self.devices, list(reversed(self.devices))):
                for device in order:
                    for tag in WINNER_TAGS:
                        with self.subTest(variant=variant, order=order, device=device, tag=tag):
                            self.build(variant=variant, devices=order)
                            self.drop(f'check/{self.target}/{device}/{tag}')
                            self.held('missing or unverified')

                with self.subTest(variant=variant, order=order, case='alias-prefix-rejected'):
                    self.build(variant=variant, devices=order, winner_prefix=ALIAS)
                    self.held('missing or unverified')

                with self.subTest(variant=variant, order=order, case='target-does-not-substitute'):
                    self.build(variant=variant, devices=order, include_target_acceptance=True)
                    self.drop(f'task/{ALIAS}')
                    self.held('missing or unverified')

    def test_reboot_requires_boot_class_and_inverse_evidence(self):
        for order in (self.devices, list(reversed(self.devices))):
            with self.subTest(order=order, case='boot-class-omitted'):
                self.build(variant='reboot', devices=order, classes=('speed',))
                self.held()

            with self.subTest(order=order, case='boot-task-missing'):
                self.build(variant='reboot', devices=order)
                self.drop(f'task/{self.boot_task}')
                self.held('missing or unverified')

            for device in order:
                with self.subTest(order=order, device=device, case='boot-inverse-missing'):
                    self.build(variant='reboot', devices=order)
                    self.drop(f'check/{self.boot_task}/{device}/boot-inverse')
                    self.held('missing or unverified')

    def test_chronology_and_equality_boundaries(self):
        # Reboot: moving readback before boot acceptance holds; equality passes.
        for order in (self.devices, list(reversed(self.devices))):
            moved_device = order[1]
            for readback_time, should_hold in (
                ('2001-01-04T23:59:59Z', True),
                ('2001-01-05T00:00:00Z', False),
                ('2001-01-05T00:00:01Z', False),
            ):
                with self.subTest(check='readback-vs-boot', order=order, when=readback_time):
                    self.build(
                        variant='reboot',
                        devices=order,
                        boot_time='2001-01-05T00:00:00Z',
                        winner_time='2001-01-05T00:00:00Z',
                        alias_time='2001-01-06T00:00:00Z',
                    )
                    key = f'check/{self.target}/{moved_device}/matching-readback'
                    self.add(key, readback_time)
                    self.assertEqual(self.catalog['receipts'][key], sha(encode(self.data[key])))
                    if should_hold:
                        self.held('premature')
                    else:
                        used = self.check()
                        self.assertEqual(used[key], utc(readback_time))

        # Both variants: moving alias acceptance before the later device check holds; equality passes.
        for variant in ('base', 'reboot'):
            for order in (self.devices, list(reversed(self.devices))):
                early_device, later_device = order
                later_key = f'check/{self.target}/{later_device}/matching-readback'
                alias_key = f'task/{ALIAS}'
                for alias_time, should_hold in (
                    ('2001-01-06T23:59:59Z', True),
                    ('2001-01-07T00:00:00Z', False),
                    ('2001-01-07T00:00:01Z', False),
                ):
                    with self.subTest(
                        check='alias-vs-later-device',
                        variant=variant,
                        order=order,
                        when=alias_time,
                    ):
                        self.build(
                            variant=variant,
                            devices=order,
                            promotion_time='2001-01-02T00:00:00Z',
                            boot_time='2001-01-05T00:00:00Z',
                            winner_time='2001-01-06T00:00:00Z',
                            alias_time=alias_time,
                        )
                        self.assertEqual(
                            self.data[f'check/{self.target}/{early_device}/matching-readback']['issued'],
                            '2001-01-06T00:00:00Z',
                        )
                        self.add(later_key, '2001-01-07T00:00:00Z')
                        self.assertEqual(self.catalog['receipts'][later_key], sha(encode(self.data[later_key])))
                        self.assertEqual(self.catalog['receipts'][alias_key], sha(encode(self.data[alias_key])))
                        if should_hold:
                            self.held('premature')
                        else:
                            used = self.check()
                            self.assertEqual(used[alias_key], utc(alias_time))
                            self.assertEqual(used[later_key], utc('2001-01-07T00:00:00Z'))

    def test_scope_with_both_names_requires_distinct_acceptances(self):
        for variant in ('base', 'reboot'):
            for order in (self.devices, list(reversed(self.devices))):
                with self.subTest(variant=variant, order=order, case='both-present'):
                    self.build(
                        kind='scope',
                        name=BOTH_SCOPE,
                        variant=variant,
                        devices=order,
                        include_target_acceptance=True,
                    )
                    used = self.check()
                    expected = self.expected_keys(
                        variant=variant,
                        devices=order,
                        include_target_acceptance=True,
                    )
                    self.assertEqual(set(used), expected)
                    self.assertNotEqual(self.data[f'task/{ALIAS}']['evidence'],
                                        self.data[f'task/{self.target}']['evidence'])
                    self.assertFalse(any(k.startswith(f'check/{ALIAS}/') for k in used))

                with self.subTest(variant=variant, order=order, case='missing-alias-acceptance'):
                    self.build(
                        kind='scope',
                        name=BOTH_SCOPE,
                        variant=variant,
                        devices=order,
                        include_target_acceptance=True,
                    )
                    self.drop(f'task/{ALIAS}')
                    self.held('missing or unverified')

                with self.subTest(variant=variant, order=order, case='missing-target-acceptance'):
                    self.build(
                        kind='scope',
                        name=BOTH_SCOPE,
                        variant=variant,
                        devices=order,
                        include_target_acceptance=True,
                    )
                    self.drop(f'task/{self.target}')
                    self.held('missing or unverified')


if __name__ == '__main__':
    unittest.main()
