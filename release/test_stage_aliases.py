"""Tests for plain equivalentRequests targeting named stage roles."""
import unittest

from common import Hold, utc
from routes import Gate, Proofs, Routes
import test_routes

STAGE_ROLES = ('certificate', 'readiness', 'execution')


class StageAliasTests(unittest.TestCase):
    def new_case(self):
        case = test_routes.Checker('setUp')
        case.setUp()
        return case

    def add_stage_alias(self, case, stage_role, alias):
        target = case.roles[stage_role]
        rows = {row['id']: row for row in case.raw['dispatch']}
        case.raw['dispatch'].append(dict(id=alias, requires=list(rows[target]['requires'])))
        case.raw['equivalentRequests'][alias] = target
        return alias, target

    def seed_stage_receipts(self, case, alias):
        """Provide every stage acceptance and decision receipt in time order."""
        case.add('task/' + case.roles['certificate'], issued='2001-01-02T00:00:00Z')
        case.add('decision/certificate', issued='2001-01-03T00:00:00Z')
        case.add('task/' + case.roles['readiness'], issued='2001-01-04T00:00:00Z')
        case.add('decision/readiness', issued='2001-01-05T00:00:00Z')
        case.add('task/' + case.roles['execution'], issued='2001-01-06T00:00:00Z')
        case.add('decision/execution', issued='2001-01-07T00:00:00Z')
        case.add('task/' + alias, issued='2001-01-08T00:00:00Z')

    def make_gate(self, case):
        proofs = Proofs(case.s, case.catalog, case.data, utc('2002-01-01T00:00:00Z'))
        return Gate(Routes(case.raw, case.bindings), case.s, proofs)

    def assert_alias_held_without_cache(self, gate, alias, target, stage='pre',
                                        extra_tasks=(), scopes=()):
        for _ in range(2):
            with self.assertRaisesRegex(Hold, 'use the named stage'):
                gate.check(stage)
            self.assertNotIn(alias, gate.done)
            self.assertNotIn(target, gate.done)
            self.assertNotIn(alias, gate.active)
            self.assertNotIn('task/' + alias, gate.p.used)
            for task in extra_tasks:
                self.assertNotIn(task, gate.done)
                self.assertNotIn('task/' + task, gate.p.used)
            for scope_name in scopes:
                self.assertNotIn(scope_name, gate.scopes_done)

    def test_plain_alias_to_stage_constructs_with_matching_parents(self):
        for role in STAGE_ROLES:
            with self.subTest(role=role):
                case = self.new_case()
                alias, target = self.add_stage_alias(case, role, 'plain-' + role)
                routes = Routes(case.raw, case.bindings)
                self.assertEqual(routes.alias[alias], target)
                self.assertEqual(routes.graph[alias], routes.graph[target])
                self.assertNotIn(alias, routes.conditions)

    def test_direct_stage_alias_holds_even_with_all_decision_receipts(self):
        for role in STAGE_ROLES:
            with self.subTest(role=role):
                case = self.new_case()
                alias, target = self.add_stage_alias(case, role, 'plain-' + role)
                case.select('task', alias)
                self.seed_stage_receipts(case, alias)
                gate = self.make_gate(case)
                self.assert_alias_held_without_cache(gate, alias, target)

    def test_scoped_task_ancestor_reaching_stage_alias_holds(self):
        for role in STAGE_ROLES:
            with self.subTest(role=role):
                case = self.new_case()
                alias, target = self.add_stage_alias(case, role, 'plain-' + role)
                consumer = 'consumer-' + role
                case.raw['dispatch'].append(dict(id=consumer, requires=[alias]))
                case.raw['scopedGates']['via-ancestor'] = test_routes.scope([consumer], [])
                case.select('scope', 'via-ancestor')
                self.seed_stage_receipts(case, alias)
                case.add('task/' + consumer, issued='2001-01-09T00:00:00Z')
                gate = self.make_gate(case)
                self.assert_alias_held_without_cache(
                    gate, alias, target, extra_tasks=(consumer,), scopes=('via-ancestor',))

    def test_milestone_reaching_stage_alias_holds(self):
        for role in STAGE_ROLES:
            for stage in ('pre', 'certify'):
                with self.subTest(role=role, stage=stage):
                    case = self.new_case()
                    alias, target = self.add_stage_alias(case, role, 'plain-' + role)
                    case.raw['milestones']['via-alias'] = dict(
                        gate='portable-only', requiredForCertificate=[alias])
                    case.select('milestone', 'via-alias')
                    case.portable()
                    self.seed_stage_receipts(case, alias)
                    gate = self.make_gate(case)
                    self.assert_alias_held_without_cache(gate, alias, target, stage=stage)

    def test_action_prerequisite_reaching_stage_alias_holds(self):
        for role in STAGE_ROLES:
            with self.subTest(role=role):
                case = self.new_case()
                alias, target = self.add_stage_alias(case, role, 'plain-' + role)
                case.raw['actionGates']['via-alias'] = test_routes.action(
                    [alias], ['eligible'], [])
                case.select('action', 'via-alias')
                case.add('evidence/eligible', issued='2001-01-01T00:00:00Z')
                self.seed_stage_receipts(case, alias)
                gate = self.make_gate(case)
                self.assert_alias_held_without_cache(gate, alias, target)

    def test_unused_stage_alias_leaves_unrelated_action_usable(self):
        for role in STAGE_ROLES:
            with self.subTest(role=role):
                case = self.new_case()
                alias = 'plain-' + role
                self.add_stage_alias(case, role, alias)
                case.complete_survey()
                case.add('task/' + alias, issued='2001-01-08T00:00:00Z')
                executed = case.check('execute')
                self.assertNotIn('task/' + alias, executed)
                self.assertIn('action/explicit-grant', executed)
                used = case.check('post')
                expected = {
                    'task/ballot',
                    'evidence/eligible',
                    'task/' + case.roles['certificate'],
                    'decision/certificate',
                    'task/' + case.roles['readiness'],
                    'decision/readiness',
                    'action/explicit-grant',
                    'action/attempt',
                    'post/survey/filed',
                    'task/' + case.roles['execution'],
                    'decision/execution',
                }
                self.assertEqual(set(used), expected)
                self.assertNotIn('task/' + alias, used)

    def test_all_unused_stage_aliases_together_leave_survey_usable(self):
        case = self.new_case()
        aliases = [self.add_stage_alias(case, role, 'plain-' + role)[0] for role in STAGE_ROLES]
        case.complete_survey()
        for alias in aliases:
            case.add('task/' + alias, issued='2001-01-08T00:00:00Z')
        used = case.check('post')
        for alias in aliases:
            self.assertNotIn('task/' + alias, used)
        for role in STAGE_ROLES:
            self.assertIn('task/' + case.roles[role], used)
            self.assertIn('decision/' + role, used)


if __name__ == '__main__':
    unittest.main()
