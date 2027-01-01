"""Fictional offline tests for promotion source selection and isolation."""
import copy
import unittest

from common import Hold, encode, sha, utc
from routes import Gate, Proofs, Routes, SIMPLE
from test_routes import UNTIL, WHEN, fixture, h

PROMOTION_TAGS = (
    'actual-matching-source fresh-confirmation scientific-decision verified-promotion'
).split()
RETENTION_TAGS = 'signed-winner verified-winner matching-readback'.split()
TREATMENT_TAGS = (
    'class-controls actual-treatment independent-readback recovery-reserve '
    'operation-recheck fresh-grant fenced-lease'
).split()
OPERATION_TAGS = SIMPLE['operation'].split()
DEVICES = [h('unit-a'), h('unit-b')]


def promotion_fixture():
    raw, bindings = fixture()
    roles = bindings['roles']
    rows = {row['id']: row for row in raw['dispatch']}
    # Keep 'sample' as an ordinary conditionless source. Give the two
    # conditional treatment sources a common parent ('source-parent', plus
    # roles['operation']) and separate prerequisites.
    shared_op = roles['operation']
    hot_requires = [shared_op, 'source-parent', 'hot-prereq']
    cold_requires = [shared_op, 'source-parent', 'cold-prereq']
    raw['dispatch'].extend([
        dict(id='source-parent', requires=[]),
        dict(id='hot-prereq', requires=[]),
        dict(id='cold-prereq', requires=[]),
        dict(id='hot-alias', requires=list(hot_requires)),
    ])
    rows['hot']['requires'] = hot_requires
    rows['cold']['requires'] = cold_requires
    raw['conditions'][roles['promotion']]['sourceAny'] = [
        'sample', 'hot', 'cold', 'hot-alias',
    ]
    raw['equivalentRequests']['hot-alias'] = 'hot'
    return raw, bindings


class PromotionSourceTests(unittest.TestCase):
    def setUp(self):
        self.raw, self.bindings = promotion_fixture()
        self.roles = self.bindings['roles']
        self.promotion = self.roles['promotion']
        self.retention = self.roles['retention']
        self.operation = self.roles['operation']
        self.routes = Routes(self.raw, self.bindings)
        self.select(self.promotion, source='sample', classes=['restart'])

    def select(self, target, source, classes, devices=None, attempt='attempt'):
        self.s = dict(
            kind='task',
            name=target,
            candidate=h('candidate'),
            release=h('active'),
            artifact=h('artifact'),
            attempt=h(attempt),
            previous=None,
            variant='base',
            classes=list(classes),
            devices=list(devices if devices is not None else DEVICES),
            source=source,
        )
        self.data = {}
        self.catalog = dict(
            routes=sha(encode(self.raw)),
            bindings=sha(encode(self.bindings)),
            selection=sha(encode(self.s)),
            receipts={},
        )

    def add(self, *keys, **overrides):
        for key in keys:
            receipt = dict(
                key=key,
                binding=self.catalog['selection'],
                issuer='synthetic',
                reviewer='separate',
                evidence=h(key),
                review=h('review:' + key),
                verdict='ACCEPT' if key.startswith('task/') else 'PASS',
                issued=WHEN,
                expires=UNTIL,
            ) | overrides
            self.data[key] = receipt
            self.catalog['receipts'][key] = sha(encode(receipt))

    def tasks(self, *tasks, **overrides):
        self.add(*('task/' + t for t in tasks), **overrides)

    def device_checks(self, task, tags, devices=None, **overrides):
        for device in (devices if devices is not None else DEVICES):
            self.add(*('check/' + task + '/' + device + '/' + tag for tag in tags),
                     **overrides)

    def populate_all(self, devices=None):
        devs = devices if devices is not None else DEVICES
        self.tasks(
            'sample', 'source-parent', 'hot-prereq', 'cold-prereq',
            'hot', 'hot-alias', 'cold', self.operation,
            self.promotion, self.retention,
        )
        self.device_checks(self.operation, OPERATION_TAGS, devs)
        self.device_checks('hot', TREATMENT_TAGS, devs)
        self.device_checks('cold', TREATMENT_TAGS + ['boot-inverse'], devs)
        self.device_checks(self.promotion, PROMOTION_TAGS, devs)
        self.device_checks(self.retention, RETENTION_TAGS, devs)

    def make_gate(self, routes=None):
        proofs = Proofs(self.s, self.catalog, self.data, utc('2002-01-01T00:00:00Z'))
        return Gate(routes or self.routes, self.s, proofs)

    def check(self):
        return self.make_gate().check('pre')

    def held(self, reason):
        with self.assertRaisesRegex(Hold, reason):
            self.check()

    def expected_keys(self, target, source, devices=None):
        devs = devices if devices is not None else DEVICES
        keys = {'task/' + source, 'task/' + self.promotion}
        keys |= {'check/' + self.promotion + '/' + d + '/' + tag
                 for d in devs for tag in PROMOTION_TAGS}
        if target == self.retention:
            keys.add('task/' + self.retention)
            keys |= {'check/' + self.retention + '/' + d + '/' + tag
                     for d in devs for tag in RETENTION_TAGS}
        if source in ('hot', 'hot-alias', 'cold'):
            condition_task = 'hot' if source == 'hot-alias' else source
            prereq = 'hot-prereq' if condition_task == 'hot' else 'cold-prereq'
            tags = TREATMENT_TAGS + (['boot-inverse'] if condition_task == 'cold' else [])
            keys |= {'task/' + self.operation, 'task/source-parent', 'task/' + prereq}
            keys |= {'check/' + self.operation + '/' + d + '/' + tag
                     for d in devs for tag in OPERATION_TAGS}
            keys |= {'check/' + condition_task + '/' + d + '/' + tag
                     for d in devs for tag in tags}
        return keys

    def test_promotion_and_retention_follow_exact_selected_source(self):
        cases = (
            ('sample', ['restart']),
            ('hot', ['speed']),
            ('cold', ['restart']),
        )
        for target in (self.promotion, self.retention):
            for source, classes in cases:
                with self.subTest(target=target, source=source):
                    self.select(target, source=source, classes=classes,
                                attempt=f'{target}:{source}')
                    self.populate_all()
                    used = self.check()
                    expected = self.expected_keys(target, source)
                    self.assertEqual(set(used), expected)
                    unselected = {'sample', 'hot', 'cold', 'hot-alias'} - {source}
                    for other in unselected:
                        self.assertNotIn('task/' + other, used)
                    if source == 'sample':
                        for key in ('task/source-parent', 'task/hot-prereq', 'task/cold-prereq',
                                    'task/' + self.operation):
                            self.assertNotIn(key, used)
                    elif source == 'hot':
                        self.assertNotIn('task/cold-prereq', used)
                    else:
                        self.assertNotIn('task/hot-prereq', used)

    def test_other_allowed_source_cannot_satisfy_missing_selected_branch(self):
        cases = (
            ('sample', ['restart'], 'task/sample'),
            ('hot', ['speed'], 'task/hot'),
            ('hot', ['speed'], 'task/hot-prereq'),
            ('hot', ['speed'], 'task/source-parent'),
            ('hot', ['speed'], 'check/hot/' + DEVICES[1] + '/fenced-lease'),
            ('cold', ['restart'], 'task/cold'),
            ('cold', ['restart'], 'task/cold-prereq'),
            ('cold', ['restart'], 'task/source-parent'),
            ('cold', ['restart'], 'check/cold/' + DEVICES[1] + '/boot-inverse'),
        )
        for target in (self.promotion, self.retention):
            for source, classes, missing in cases:
                with self.subTest(target=target, source=source, missing=missing):
                    self.select(target, source=source, classes=classes,
                                attempt=f'{target}:{source}:{missing}')
                    self.populate_all()
                    del self.data[missing]
                    del self.catalog['receipts'][missing]
                    self.held('missing or unverified receipt')

        # Build an independently bound selection for 'sample' and copy its
        # passing 'task/hot' receipt into a 'hot' selection without rebinding.
        self.select(self.promotion, source='sample', classes=['restart'],
                    attempt='binding-sample')
        self.populate_all()
        foreign_hot = copy.deepcopy(self.data['task/hot'])

        self.select(self.promotion, source='hot', classes=['speed'],
                    attempt='binding-hot')
        self.populate_all()
        self.data['task/hot'] = foreign_hot
        self.catalog['receipts']['task/hot'] = sha(encode(foreign_hot))
        self.assertNotEqual(foreign_hot['binding'], self.catalog['selection'])
        self.held('wrong branch')

    def test_unselected_failing_sibling_does_not_block_selected_source(self):
        cases = (
            ('sample', ['restart'],
             ('task/hot', 'task/cold', 'task/hot-prereq', 'task/cold-prereq',
              'check/cold/' + DEVICES[0] + '/boot-inverse')),
            ('hot', ['speed'],
             ('task/sample', 'task/cold', 'task/cold-prereq',
              'check/cold/' + DEVICES[1] + '/fenced-lease')),
            ('cold', ['restart'],
             ('task/sample', 'task/hot', 'task/hot-prereq', 'task/hot-alias',
              'check/hot/' + DEVICES[0] + '/actual-treatment')),
        )
        for target in (self.promotion, self.retention):
            for source, classes, failing in cases:
                with self.subTest(target=target, source=source):
                    self.select(target, source=source, classes=classes,
                                attempt=f'sibling:{target}:{source}')
                    self.populate_all()
                    for key in failing:
                        verdict = 'REJECT' if key.startswith('task/') else 'FAIL'
                        self.add(key, verdict=verdict)
                    used = self.check()
                    self.assertEqual(set(used), self.expected_keys(target, source))
                    for key in failing:
                        self.assertNotIn(key, used)

    def test_class_outside_advertised_selection_holds(self):
        cases = (
            ('cold', ['speed']),
            ('hot', ['restart']),
            ('hot-alias', ['restart']),
        )
        for target in (self.promotion, self.retention):
            for source, classes in cases:
                with self.subTest(target=target, source=source, classes=classes):
                    self.select(target, source=source, classes=classes,
                                attempt=f'class:{target}:{source}')
                    self.populate_all()
                    self.held('class outside selected claims')

    def test_equivalent_request_inherits_target_conditions_and_retains_own_acceptance(self):
        for target in (self.promotion, self.retention):
            with self.subTest(target=target):
                self.select(target, source='hot-alias', classes=['speed'],
                            attempt=f'alias:{target}')
                self.populate_all()
                # Reject the aliased target's own task receipt; only hot-alias
                # acceptance is required, while 'hot' conditions remain required.
                self.add('task/hot', verdict='REJECT')
                used = self.check()
                expected = self.expected_keys(target, 'hot-alias')
                self.assertEqual(set(used), expected)
                self.assertIn('task/hot-alias', used)
                self.assertNotIn('task/hot', used)
                for device in DEVICES:
                    self.assertIn('check/hot/' + device + '/actual-treatment', used)
                    self.assertNotIn('check/hot-alias/' + device + '/actual-treatment', used)

                # Acceptance on 'hot' cannot replace missing or rejected
                # acceptance on 'hot-alias'.
                self.add('task/hot', verdict='ACCEPT')
                self.add('task/hot-alias', verdict='REJECT')
                self.held('wrong branch or non-passing decision')
                del self.data['task/hot-alias']
                del self.catalog['receipts']['task/hot-alias']
                self.held('missing or unverified receipt')

                # Restore alias acceptance and confirm an inherited per-device
                # check is still enforced.
                self.tasks('hot-alias')
                missing_check = 'check/hot/' + DEVICES[1] + '/fenced-lease'
                saved = (self.data.pop(missing_check),
                         self.catalog['receipts'].pop(missing_check))
                self.held('missing or unverified receipt')
                self.data[missing_check], self.catalog['receipts'][missing_check] = saved
                self.assertEqual(set(self.check()), expected)

    def test_held_evaluation_followed_by_clean_evaluation_is_isolated(self):
        for target in (self.promotion, self.retention):
            with self.subTest(target=target):
                self.select(target, source='hot', classes=['speed'],
                            attempt=f'isolate:{target}')
                self.populate_all()
                del self.data['task/hot-prereq']
                del self.catalog['receipts']['task/hot-prereq']
                gate = self.make_gate()
                with self.assertRaisesRegex(Hold, 'missing or unverified receipt'):
                    gate.check('pre')
                self.assertEqual(gate.active, set())

                # Supply the missing prerequisite on a fresh Proof snapshot
                # (and also verify a new Gate sharing the same Routes instance).
                self.tasks('hot-prereq')
                clean_used = self.make_gate(self.routes).check('pre')
                self.assertEqual(set(clean_used), self.expected_keys(target, 'hot'))

                # A held evaluation for one selection must not leak state into
                # a clean evaluation for a different selection on the same Routes.
                self.select(target, source='cold', classes=['speed'],
                            attempt=f'isolate-held:{target}')
                self.populate_all()
                with self.assertRaisesRegex(Hold, 'class outside selected claims'):
                    self.make_gate(self.routes).check('pre')

                self.select(target, source='sample', classes=['restart'],
                            attempt=f'isolate-clean:{target}')
                self.populate_all()
                sample_used = self.make_gate(self.routes).check('pre')
                self.assertEqual(set(sample_used), self.expected_keys(target, 'sample'))
