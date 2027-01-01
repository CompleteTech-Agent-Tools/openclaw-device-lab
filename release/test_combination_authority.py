"""Offline combination-authority checks using synthetic catalogs and fixed UTC values."""
import copy
import unittest

from common import Hold, encode, sha, utc
from routes import Gate, Proofs, Routes, SIMPLE
import test_routes

h = test_routes.h
scope = test_routes.scope
WHEN = test_routes.WHEN
UNTIL = test_routes.UNTIL
AT = utc('2002-01-01T00:00:00Z')

T_OP_CHECK = WHEN
T_OP_TASK = '2001-01-02T00:00:00Z'
T_CLASS_CHECK = '2001-01-03T00:00:00Z'
T_CLASS_TASK = '2001-01-04T00:00:00Z'
T_COMBINE_CHECK = '2001-01-05T00:00:00Z'
T_COMBINE_TASK = '2001-01-06T00:00:00Z'

DEVICES = (h('device-a'), h('device-b'))
CLASSES = ('speed', 'restart')
AUTHORITY_TAGS = ('fresh-grant', 'fenced-lease')
CLASS_TAGS = ('class-controls actual-treatment independent-readback recovery-reserve '
              'operation-recheck fresh-grant fenced-lease')
COLD_TAGS = CLASS_TAGS + ' boot-inverse'
COMBINE_TAGS = 'actual-compatible-treatments sustained-proof fresh-grant fenced-lease'
TRANSFER_REASON = r'^authority cannot transfer$'


def check_key(task, device, tag):
    return 'check/' + task + '/' + device + '/' + tag


class CountingProofs(Proofs):
    """Proofs wrapper that records every Proofs.need() call across Gate.check()."""

    def __init__(self, selection, catalog, presented, at):
        super().__init__(selection, catalog, presented, at)
        self.calls = []

    def fresh(self):
        result = object.__new__(CountingProofs)
        base = super().fresh()
        result.__dict__.update(base.__dict__)
        result.calls = self.calls
        return result

    def need(self, key, *args, **kwargs):
        self.calls.append((key, bool(kwargs.get('authority', False))))
        return super().need(key, *args, **kwargs)


class CombinationHarness:
    """Composes test_routes.Checker without subclassing its TestCase methods."""

    def __init__(self, raw=None, bindings=None):
        self._checker = test_routes.Checker('setUp')
        self._checker.setUp()
        if raw is not None or bindings is not None:
            self._checker.raw = copy.deepcopy(raw if raw is not None else self._checker.raw)
            self._checker.bindings = copy.deepcopy(
                bindings if bindings is not None else self._checker.bindings
            )
            self._checker.roles = self._checker.bindings['roles']

    @property
    def raw(self):
        return self._checker.raw

    @property
    def bindings(self):
        return self._checker.bindings

    @property
    def roles(self):
        return self._checker.roles

    @property
    def selection(self):
        return self._checker.s

    @property
    def data(self):
        return self._checker.data

    @property
    def catalog(self):
        return self._checker.catalog

    def select(self, kind, name, **kwargs):
        self._checker.select(kind, name, **kwargs)

    def add(self, *keys, **overrides):
        self._checker.add(*keys, **overrides)

    def tasks(self, *tasks):
        self._checker.tasks(*tasks)

    def checks(self, task, tags):
        self._checker.checks(task, tags)

    def add_checks(self, task, device, tags, issued):
        self.add(*(check_key(task, device, tag) for tag in tags.split()), issued=issued)

    def repin_evidence(self, key, evidence):
        receipt = copy.deepcopy(self.data[key])
        receipt['evidence'] = evidence
        self.data[key] = receipt
        self.catalog['receipts'][key] = sha(encode(receipt))

    def build_combination(self, devices=DEVICES, classes=CLASSES, *,
                          kind='task', name=None, attempt=None, extras=False):
        op = self.roles['operation']
        combine = self.roles['combine']
        kwargs = dict(classes=list(classes), devices=list(devices), release=h('active'))
        if attempt is not None:
            kwargs['attempt'] = attempt
        self.select(kind, name or combine, **kwargs)

        expected = {}
        authority = set()

        # Operation prerequisite: checks at T_OP_CHECK (WHEN), task at T_OP_TASK.
        for d in devices:
            self.checks(op + '/' + d, SIMPLE['operation'])
            for tag in SIMPLE['operation'].split():
                key = check_key(op, d, tag)
                expected[key] = utc(T_OP_CHECK)
                if tag in AUTHORITY_TAGS:
                    authority.add(key)
        self.add('task/' + op, issued=T_OP_TASK)
        expected['task/' + op] = utc(T_OP_TASK)

        # Individual class checks at T_CLASS_CHECK, class tasks at T_CLASS_TASK.
        for task, tags in (('hot', CLASS_TAGS), ('cold', COLD_TAGS)):
            for d in devices:
                self.add_checks(task, d, tags, issued=T_CLASS_CHECK)
                for tag in tags.split():
                    key = check_key(task, d, tag)
                    expected[key] = utc(T_CLASS_CHECK)
                    if tag in AUTHORITY_TAGS:
                        authority.add(key)
            self.add('task/' + task, issued=T_CLASS_TASK)
            expected['task/' + task] = utc(T_CLASS_TASK)

        # Combination checks at T_COMBINE_CHECK, combination task at T_COMBINE_TASK.
        for d in devices:
            self.add_checks(combine, d, COMBINE_TAGS, issued=T_COMBINE_CHECK)
            for tag in COMBINE_TAGS.split():
                key = check_key(combine, d, tag)
                expected[key] = utc(T_COMBINE_CHECK)
                if tag in AUTHORITY_TAGS:
                    authority.add(key)
        self.add('task/' + combine, issued=T_COMBINE_TASK)
        expected['task/' + combine] = utc(T_COMBINE_TASK)

        if extras:
            # Pinned receipts outside the selected combination closure.
            self.tasks('worker')
            for d in devices:
                self.checks('hot/' + d, 'boot-inverse')

        return expected, authority

    def proofs(self, proofs_cls=Proofs):
        return proofs_cls(self.selection, self.catalog, self.data, AT)

    def evaluate(self, routes=None, stage='pre', proofs_cls=Proofs):
        active_routes = routes if routes is not None else Routes(self.raw, self.bindings)
        proofs = self.proofs(proofs_cls)
        gate = Gate(active_routes, self.selection, proofs)
        used = gate.check(stage)
        return used, proofs, gate


class CombinationAuthorityTests(unittest.TestCase):
    def assert_valid_closure(self, harness, used, proofs, expected, authority):
        self.assertEqual(used, expected)
        self.assertEqual(len(proofs.authority), len(authority))
        self.assertEqual(set(proofs.authority.values()), authority)
        self.assertEqual(
            proofs.authority,
            {harness.data[key]['evidence']: key for key in authority},
        )

    def assert_transfer_held(self, harness, target_key, donor_key, routes=None):
        harness.repin_evidence(target_key, harness.data[donor_key]['evidence'])
        with self.assertRaisesRegex(Hold, TRANSFER_REASON):
            harness.evaluate(routes=routes)

    def test_passing_combination_closure_boot_inverse_and_authority_tracking(self):
        harness = CombinationHarness()
        expected, authority = harness.build_combination(extras=True)
        used, proofs, _ = harness.evaluate()

        self.assertEqual(len(expected), 50)
        self.assertEqual(len(authority), 16)
        self.assert_valid_closure(harness, used, proofs, expected, authority)

        # Unselected pinned receipts remain excluded from closure and authority.
        excluded = ['task/worker', *(check_key('hot', d, 'boot-inverse') for d in DEVICES)]
        for key in excluded:
            self.assertIn(key, harness.catalog['receipts'])
            self.assertNotIn(key, used)
            self.assertNotIn(key, proofs.authority.values())

        # boot-inverse is mandatory for the boot class ('cold') on both devices.
        for device in DEVICES:
            with self.subTest(missing_boot_inverse=device):
                omit = CombinationHarness()
                omit.build_combination()
                key = check_key('cold', device, 'boot-inverse')
                del omit.data[key]
                del omit.catalog['receipts'][key]
                with self.assertRaisesRegex(Hold, r'^missing or unverified receipt$'):
                    omit.evaluate()

    def test_authority_transfer_between_combination_receipts_holds(self):
        combine = CombinationHarness().roles['combine']
        for target_d in DEVICES:
            for donor_d in DEVICES:
                for target_tag in AUTHORITY_TAGS:
                    for donor_tag in AUTHORITY_TAGS:
                        if target_d == donor_d and target_tag == donor_tag:
                            continue
                        with self.subTest(target=(target_d, target_tag),
                                          donor=(donor_d, donor_tag)):
                            harness = CombinationHarness()
                            harness.build_combination()
                            self.assert_transfer_held(
                                harness,
                                check_key(combine, target_d, target_tag),
                                check_key(combine, donor_d, donor_tag),
                            )

    def test_authority_transfer_from_constituent_class_receipts_holds(self):
        combine = CombinationHarness().roles['combine']
        for donor_class in ('hot', 'cold'):
            for target_d in DEVICES:
                for donor_d in DEVICES:
                    for target_tag in AUTHORITY_TAGS:
                        for donor_tag in AUTHORITY_TAGS:
                            with self.subTest(donor_class=donor_class,
                                              target=(target_d, target_tag),
                                              donor=(donor_d, donor_tag)):
                                harness = CombinationHarness()
                                harness.build_combination()
                                self.assert_transfer_held(
                                    harness,
                                    check_key(combine, target_d, target_tag),
                                    check_key(donor_class, donor_d, donor_tag),
                                )

    def test_authority_transfer_from_operation_prerequisites_holds(self):
        roles = CombinationHarness().roles
        combine, op = roles['combine'], roles['operation']
        for target_d in DEVICES:
            for donor_d in DEVICES:
                for target_tag in AUTHORITY_TAGS:
                    for donor_tag in AUTHORITY_TAGS:
                        with self.subTest(target=(target_d, target_tag),
                                          donor=(donor_d, donor_tag)):
                            harness = CombinationHarness()
                            harness.build_combination()
                            self.assert_transfer_held(
                                harness,
                                check_key(combine, target_d, target_tag),
                                check_key(op, donor_d, donor_tag),
                            )

    def test_traversal_independence_across_device_and_class_orderings(self):
        orderings = [
            (devices, classes)
            for devices in (DEVICES, tuple(reversed(DEVICES)))
            for classes in (CLASSES, tuple(reversed(CLASSES)))
        ]
        selection_digests = []
        reference_closure = None
        reference_authority = None

        for devices, classes in orderings:
            with self.subTest(passing_order=(devices, classes)):
                harness = CombinationHarness()
                expected, authority = harness.build_combination(devices=devices, classes=classes)
                selection_digests.append(harness.catalog['selection'])
                used, proofs, _ = harness.evaluate()
                self.assert_valid_closure(harness, used, proofs, expected, authority)
                if reference_closure is None:
                    reference_closure = used
                    reference_authority = set(proofs.authority.values())
                else:
                    self.assertEqual(used, reference_closure)
                    self.assertEqual(set(proofs.authority.values()), reference_authority)

        self.assertEqual(len(set(selection_digests)), 4)

        roles = CombinationHarness().roles
        combine, op = roles['combine'], roles['operation']
        d0, d1 = DEVICES
        cases = (
            # Combination vs other-device combination (same-role and cross-role) + same-device cross-role.
            ('combine-other-same', check_key(combine, d0, 'fresh-grant'), check_key(combine, d1, 'fresh-grant')),
            ('combine-other-cross', check_key(combine, d0, 'fresh-grant'), check_key(combine, d1, 'fenced-lease')),
            ('combine-same-cross', check_key(combine, d1, 'fenced-lease'), check_key(combine, d1, 'fresh-grant')),
            # Combination vs constituent classes ('hot' and 'cold'), same/cross-role and same/cross-device.
            ('hot-same-device-same-role', check_key(combine, d0, 'fresh-grant'), check_key('hot', d0, 'fresh-grant')),
            ('hot-cross-device-cross-role', check_key(combine, d1, 'fenced-lease'), check_key('hot', d0, 'fresh-grant')),
            ('cold-same-device-cross-role', check_key(combine, d1, 'fresh-grant'), check_key('cold', d1, 'fenced-lease')),
            ('cold-cross-device-same-role', check_key(combine, d0, 'fenced-lease'), check_key('cold', d1, 'fenced-lease')),
            # Combination vs operation prerequisite, same/cross-role and same/cross-device.
            ('op-same-device-same-role', check_key(combine, d0, 'fresh-grant'), check_key(op, d0, 'fresh-grant')),
            ('op-cross-device-cross-role', check_key(combine, d1, 'fenced-lease'), check_key(op, d0, 'fresh-grant')),
        )

        for devices, classes in orderings:
            for label, target_key, donor_key in cases:
                with self.subTest(order=(devices, classes), case=label):
                    harness = CombinationHarness()
                    harness.build_combination(devices=devices, classes=classes)
                    self.assert_transfer_held(harness, target_key, donor_key)

    def test_distinct_authority_and_shared_ordinary_evidence_controls(self):
        # Distinct authority receipts pass with exact 50-key closure and 16 authority keys.
        distinct = CombinationHarness()
        expected, authority = distinct.build_combination()
        self.assertEqual(len({distinct.data[k]['evidence'] for k in authority}), 16)
        used, proofs, _ = distinct.evaluate()
        self.assert_valid_closure(distinct, used, proofs, expected, authority)

        roles = distinct.roles
        combine, op = roles['combine'], roles['operation']
        orderings = [
            (devices, classes)
            for devices in (DEVICES, tuple(reversed(DEVICES)))
            for classes in (CLASSES, tuple(reversed(CLASSES)))
        ]
        shared_ordinary = h('shared-ordinary-evidence')

        for devices, classes in orderings:
            with self.subTest(mode='ordinary-with-ordinary', order=(devices, classes)):
                harness = CombinationHarness()
                expected, authority = harness.build_combination(devices=devices, classes=classes)
                ordinary_keys = [
                    'task/' + op,
                    'task/hot',
                    'task/cold',
                    'task/' + combine,
                ]
                for d in devices:
                    ordinary_keys.extend([
                        check_key(op, d, 'named-operation'),
                        check_key(op, d, 'independent-recheck'),
                        check_key('hot', d, 'actual-treatment'),
                        check_key('cold', d, 'actual-treatment'),
                        check_key('cold', d, 'boot-inverse'),
                        check_key(combine, d, 'actual-compatible-treatments'),
                        check_key(combine, d, 'sustained-proof'),
                    ])
                for key in ordinary_keys:
                    harness.repin_evidence(key, shared_ordinary)
                used, proofs, _ = harness.evaluate()
                self.assert_valid_closure(harness, used, proofs, expected, authority)

            with self.subTest(mode='ordinary-with-authority', order=(devices, classes)):
                harness = CombinationHarness()
                expected, authority = harness.build_combination(devices=devices, classes=classes)
                d0, d1 = devices
                pairs = (
                    (check_key(combine, d0, 'actual-compatible-treatments'),
                     check_key(combine, d0, 'fresh-grant')),
                    (check_key(combine, d1, 'sustained-proof'),
                     check_key(combine, d0, 'fenced-lease')),
                    (check_key('cold', d0, 'boot-inverse'),
                     check_key('cold', d0, 'fenced-lease')),
                    (check_key('cold', d1, 'boot-inverse'),
                     check_key('cold', d1, 'fenced-lease')),
                    (check_key(op, d0, 'independent-recheck'),
                     check_key(op, d0, 'fresh-grant')),
                    (check_key(op, d1, 'independent-recheck'),
                     check_key(op, d1, 'fresh-grant')),
                    ('task/' + combine, check_key(combine, d1, 'fenced-lease')),
                )
                for ordinary_key, authority_key in pairs:
                    harness.repin_evidence(ordinary_key, harness.data[authority_key]['evidence'])
                used, proofs, _ = harness.evaluate()
                self.assert_valid_closure(harness, used, proofs, expected, authority)

    def test_repeated_dependency_on_same_authority_receipts(self):
        # Natural diamond in the unmodified fixture: both hot and cold depend on operation.
        base = CombinationHarness()
        op, combine = base.roles['operation'], base.roles['combine']
        base_routes = Routes(base.raw, base.bindings)
        self.assertEqual(base_routes.graph['hot'], [op])
        self.assertEqual(base_routes.graph['cold'], [op])
        expected, authority = base.build_combination()
        used, proofs, _ = base.evaluate(routes=base_routes, proofs_cls=CountingProofs)
        self.assert_valid_closure(base, used, proofs, expected, authority)

        # Local copy with a conditionless alias of combine so one Gate.check('pre')
        # invokes Proofs.need() twice on every combination grant and lease key.
        raw, bindings = test_routes.fixture()
        raw['dispatch'].append(dict(id='combine-alias', requires=[]))
        raw['equivalentRequests']['combine-alias'] = combine
        raw['scopedGates']['repeat-combine'] = scope([combine, 'combine-alias'], [])
        repeated_routes = Routes(raw, bindings)

        harness = CombinationHarness(raw, bindings)
        expected, authority = harness.build_combination(kind='scope', name='repeat-combine')
        harness.add('task/combine-alias', issued=T_COMBINE_TASK)
        expected['task/combine-alias'] = utc(T_COMBINE_TASK)

        used, proofs, _ = harness.evaluate(routes=repeated_routes, proofs_cls=CountingProofs)
        self.assertEqual(len(used), 51)
        self.assert_valid_closure(harness, used, proofs, expected, authority)

        for d in DEVICES:
            for tag in AUTHORITY_TAGS:
                key = check_key(combine, d, tag)
                self.assertEqual(proofs.calls.count((key, True)), 2)

        # Cross-role authority reuse inside the repeated-dependency scope still holds.
        for target_d, donor_d in ((DEVICES[0], DEVICES[0]), (DEVICES[1], DEVICES[0])):
            with self.subTest(repeated_cross_role=(target_d, donor_d)):
                bad = CombinationHarness(raw, bindings)
                bad.build_combination(kind='scope', name='repeat-combine')
                bad.add('task/combine-alias', issued=T_COMBINE_TASK)
                self.assert_transfer_held(
                    bad,
                    check_key(combine, target_d, 'fenced-lease'),
                    check_key(combine, donor_d, 'fresh-grant'),
                    routes=repeated_routes,
                )

    def test_failed_evaluation_does_not_poison_later_independent_checks(self):
        raw, bindings = test_routes.fixture()
        shared_routes = Routes(raw, bindings)
        roles = bindings['roles']
        combine, op = roles['combine'], roles['operation']
        d0, d1 = DEVICES

        failure_cases = (
            ('hot-class-donor', check_key(combine, d0, 'fresh-grant'), check_key('hot', d0, 'fresh-grant')),
            ('cold-class-donor', check_key(combine, d1, 'fenced-lease'), check_key('cold', d0, 'fresh-grant')),
            ('other-combine-donor', check_key(combine, d1, 'fenced-lease'), check_key(combine, d0, 'fresh-grant')),
            ('operation-donor', check_key(combine, d1, 'fresh-grant'), check_key(op, d0, 'fenced-lease')),
        )

        for label, target_key, donor_key in failure_cases:
            with self.subTest(case=label):
                failed = CombinationHarness(raw, bindings)
                expected, authority = failed.build_combination()
                failed_evidence = failed.data[donor_key]['evidence']
                failed.repin_evidence(target_key, failed_evidence)

                failed_proofs = failed.proofs()
                failed_gate = Gate(shared_routes, failed.selection, failed_proofs)
                with self.assertRaisesRegex(Hold, TRANSFER_REASON):
                    failed_gate.check('pre')

                self.assertEqual(failed_gate.active, set())
                self.assertEqual(failed_gate.scopes_active, set())
                self.assertNotIn(combine, failed_gate.done)
                self.assertNotIn('task/' + combine, failed_proofs.used)

                # Re-running the same failed Gate still holds and stays unwound.
                with self.assertRaisesRegex(Hold, TRANSFER_REASON):
                    failed_gate.check('pre')
                self.assertEqual(failed_gate.active, set())
                self.assertEqual(failed_gate.scopes_active, set())
                self.assertNotIn(combine, failed_gate.done)
                self.assertNotIn('task/' + combine, failed_proofs.used)

                # Independent check 1: repair the offending receipt while the donor keeps
                # the same evidence digest that appeared in the failed check.
                failed.repin_evidence(target_key, h('repaired:' + label))
                self.assertEqual(failed.data[donor_key]['evidence'], failed_evidence)
                used, repaired_proofs, _ = failed.evaluate(routes=shared_routes)
                self.assert_valid_closure(failed, used, repaired_proofs, expected, authority)

                # Independent check 2: fresh selection with reversed devices/classes where
                # a valid combination authority receipt uses the exact failed evidence digest.
                fresh = CombinationHarness(raw, bindings)
                fresh_expected, fresh_authority = fresh.build_combination(
                    devices=tuple(reversed(DEVICES)),
                    classes=tuple(reversed(CLASSES)),
                    attempt=h('later-attempt:' + label),
                )
                self.assertNotEqual(fresh.catalog['selection'], failed.catalog['selection'])
                fresh.repin_evidence(donor_key, h('fresh-donor:' + label))
                fresh.repin_evidence(target_key, failed_evidence)
                fresh_used, fresh_proofs, _ = fresh.evaluate(routes=shared_routes)
                self.assert_valid_closure(fresh, fresh_used, fresh_proofs,
                                          fresh_expected, fresh_authority)
                self.assertEqual(fresh_proofs.authority[failed_evidence], target_key)


if __name__ == '__main__':
    unittest.main()
