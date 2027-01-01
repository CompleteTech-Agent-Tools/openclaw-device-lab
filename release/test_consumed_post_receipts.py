"""Timing and key checks for post receipts produced by one action and consumed by another."""
import unittest

from common import Hold, encode, sha, utc
from routes import Gate, Proofs, Routes
from test_routes import UNTIL, action, fixture, h, scope

T_TASKS = '2001-01-01T00:00:00Z'
T_EARLY = '2001-01-02T00:00:00Z'
T_BEFORE = '2001-01-04T23:59:59Z'
T_LATE = '2001-01-05T00:00:00Z'
T_CERT = '2001-01-06T00:00:00Z'
T_READY = '2001-01-07T00:00:00Z'
T_READY_DECISION = '2001-01-08T00:00:00Z'
T_GRANT = '2001-01-09T00:00:00Z'
T_ATTEMPT = '2001-01-10T00:00:00Z'
T_POST = '2001-01-11T00:00:00Z'
T_EXEC = '2001-01-12T00:00:00Z'
T_EXEC_DECISION = '2001-01-13T00:00:00Z'
AT = utc('2002-01-01T00:00:00Z')


class ConsumedPostReceiptTiming(unittest.TestCase):
    def setUp(self):
        self.raw, self.bindings = fixture()
        self.roles = self.bindings['roles']
        self.raw['scopedGates']['parent-gate'] = scope(['worker'], ['visible'])
        self.raw['scopedGates']['child-gate'] = scope(['sample'], [], ['parent-gate'])
        self.raw['actionGates']['consumer'] = action(['ballot'], ['filed'], ['published'])
        self.raw['actionGates']['consumer']['scopes'] = ['child-gate']
        self.s = dict(
            kind='action',
            name='consumer',
            candidate=h('candidate'),
            release=None,
            artifact=h('artifact'),
            attempt=h('attempt'),
            previous=None,
            variant='base',
            classes=[],
            devices=[],
            source=None,
        )
        self.data = {}
        self.catalog = {}
        self.repin()

    def repin(self):
        self.catalog = dict(
            routes=sha(encode(self.raw)),
            bindings=sha(encode(self.bindings)),
            selection=sha(encode(self.s)),
            receipts={key: sha(encode(proof)) for key, proof in self.data.items()},
        )

    def add(self, key, issued=T_TASKS, verdict=None, **overrides):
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

    def seed_pre(self, upload_issued=T_EARLY, survey_issued=T_EARLY):
        self.add('task/worker', issued=T_TASKS)
        self.add('task/sample', issued=T_TASKS)
        self.add('task/ballot', issued=T_TASKS)
        self.add('post/upload/visible', issued=upload_issued)
        self.add('post/survey/filed', issued=survey_issued)

    def check(self, stage='pre'):
        proofs = Proofs(self.s, self.catalog, self.data, AT)
        return Gate(Routes(self.raw, self.bindings), self.s, proofs).check(stage)

    def held(self, stage='pre', reason='.'):
        with self.assertRaisesRegex(Hold, reason):
            self.check(stage)

    def test_latest_consumed_receipt_bounds_certificate_for_each_producer(self):
        cases = (
            ('parent-scope', T_LATE, T_EARLY),
            ('pre-evidence', T_EARLY, T_LATE),
        )
        expected_pre = {
            'task/worker',
            'task/sample',
            'task/ballot',
            'post/upload/visible',
            'post/survey/filed',
        }
        expected_cert = expected_pre | {
            'task/' + self.roles['certificate'],
            'decision/certificate',
        }
        expected_ready = expected_cert | {
            'task/' + self.roles['readiness'],
            'decision/readiness',
        }
        expected_execute = expected_ready | {
            'action/explicit-grant',
        }
        expected_post = expected_execute | {
            'action/attempt',
            'post/consumer/published',
            'task/' + self.roles['execution'],
            'decision/execution',
        }

        for label, upload_issued, survey_issued in cases:
            with self.subTest(producer=label):
                self.data.clear()
                self.seed_pre(upload_issued=upload_issued, survey_issued=survey_issued)
                self.repin()

                # Pre matches required evidence and never requires the action's own future post.
                used_pre = self.check('pre')
                self.assertEqual(set(used_pre), expected_pre)
                self.assertNotIn('post/consumer/published', self.data)
                self.assertNotIn('post/consumer/published', used_pre)

                # Certificate acceptance strictly before the latest consumed receipt holds.
                self.add('task/' + self.roles['certificate'], issued=T_BEFORE)
                self.add('decision/certificate', issued=T_CERT)
                self.repin()
                self.held('certify', 'stale, premature or expired')

                # Equality with the latest consumed receipt passes certify.
                self.add('task/' + self.roles['certificate'], issued=T_LATE)
                self.add('decision/certificate', issued=T_LATE)
                self.repin()
                used_cert = self.check('certify')
                self.assertEqual(set(used_cert), expected_cert)
                self.assertNotIn('post/consumer/published', used_cert)

                # Readiness still requires its own proofs and respects chronology.
                self.held('ready', 'missing or unverified')
                self.add('task/' + self.roles['readiness'], issued=T_BEFORE)
                self.add('decision/readiness', issued=T_READY_DECISION)
                self.repin()
                self.held('ready', 'stale, premature or expired')

                self.add('task/' + self.roles['readiness'], issued=T_READY)
                self.add('decision/readiness', issued=T_READY_DECISION)
                self.repin()
                used_ready = self.check('ready')
                self.assertEqual(set(used_ready), expected_ready)
                self.assertNotIn('post/consumer/published', used_ready)

                # Execute still requires its own explicit grant after readiness.
                self.held('execute', 'missing or unverified')
                self.add('action/explicit-grant', issued=T_READY)
                self.repin()
                self.held('execute', 'stale, premature or expired')

                self.add('action/explicit-grant', issued=T_GRANT)
                self.repin()
                used_execute = self.check('execute')
                self.assertEqual(set(used_execute), expected_execute)
                self.assertNotIn('post/consumer/published', used_execute)

                # Post requires attempt, the action's own post receipt, and execution proofs.
                self.held('post', 'missing or unverified')
                self.add('action/attempt', issued=T_ATTEMPT)
                self.add('post/consumer/published', issued=T_POST)
                self.add('task/' + self.roles['execution'], issued=T_EXEC)
                self.add('decision/execution', issued=T_EXEC_DECISION)
                self.repin()
                used_post = self.check('post')
                self.assertEqual(set(used_post), expected_post)

    def test_same_consumed_receipt_through_two_paths_has_exact_keys_and_timing(self):
        self.raw['actionGates']['consumer']['preEvidence'].append('visible')
        self.seed_pre(upload_issued=T_LATE, survey_issued=T_EARLY)
        self.repin()

        expected_pre = {
            'task/worker',
            'task/sample',
            'task/ballot',
            'post/upload/visible',
            'post/survey/filed',
        }
        used_pre = self.check('pre')
        self.assertEqual(set(used_pre), expected_pre)
        self.assertEqual(used_pre['post/upload/visible'], utc(T_LATE))
        self.assertNotIn('post/consumer/published', used_pre)

        self.add('task/' + self.roles['certificate'], issued=T_BEFORE)
        self.add('decision/certificate', issued=T_CERT)
        self.repin()
        self.held('certify', 'stale, premature or expired')

        self.add('task/' + self.roles['certificate'], issued=T_LATE)
        self.add('decision/certificate', issued=T_LATE)
        self.repin()
        used_cert = self.check('certify')
        self.assertEqual(
            set(used_cert),
            expected_pre | {'task/' + self.roles['certificate'], 'decision/certificate'},
        )

    def test_plain_evidence_and_different_producer_cannot_substitute(self):
        substitutions = (
            ('post/upload/visible', 'evidence/visible'),
            ('post/upload/visible', 'post/survey/visible'),
            ('post/survey/filed', 'evidence/filed'),
            ('post/survey/filed', 'post/upload/filed'),
        )
        for required_key, substitute_key in substitutions:
            with self.subTest(required=required_key, substitute=substitute_key):
                self.data.clear()
                self.seed_pre()
                del self.data[required_key]
                self.add(substitute_key, issued=T_EARLY)
                self.repin()
                self.held('pre', 'missing or unverified')


if __name__ == '__main__':
    unittest.main()
