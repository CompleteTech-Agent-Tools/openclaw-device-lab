"""Table-driven origin, realm, outcome, and pin tests for measurement.inference.

All packets, captures, clocks, machines and out-of-band pins are synthetic.
"""
from copy import deepcopy
from itertools import product
import unittest

from measurement import Invalid, digest
from measurement.inference import MEASURED, VERDICT, MeasurementPins, verify
from measurement.schema import ORIGINS
from measurement.tests.test_inference import fixture


REALMS = ('fixture', 'live')
VALUE_ORIGINS = tuple(origin for origin in ORIGINS if origin != 'unknown')
OUTCOMES = ('completed', 'reported')
SUPPORTED_CONTROLS = (
    ('fixture', 'dry_run', 'completed'),
    ('live', 'measured_here', 'completed'),
    ('live', 'measured_elsewhere', 'reported'),
)
UNEVALUATED_SUPPORT = {'status': 'not_evaluated', 'backend': None, 'reasons': []}
UNCHANGED_AUTHORITY = {
    'action': 'none',
    'device_authority': 'none',
    'restoration': 'not_verified',
    'confirmation': 'not_verified',
}


def _rebind(packet):
    """Recompute all downstream commitments so stale seals cannot explain a hold."""
    contract_sha = digest(packet['contract'])
    cap = packet['capability']
    cap['contract_sha256'] = contract_sha
    cap_sha = digest(cap)
    for run in (packet['baseline'], packet['candidate']['run']):
        run['contract_sha256'] = contract_sha
        run['capability_sha256'] = cap_sha
    packet['candidate']['baseline_sha256'] = digest(packet['baseline'])
    assert packet['capability']['contract_sha256'] == digest(packet['contract'])
    assert packet['baseline']['capability_sha256'] == digest(packet['capability'])
    assert packet['candidate']['run']['capability_sha256'] == digest(packet['capability'])
    assert packet['candidate']['baseline_sha256'] == digest(packet['baseline'])
    return packet


def _build_pair(realm, cap_origin, base_origin, cand_origin, base_outcome, cand_outcome):
    """Build a complete rebound synthetic inference pair with exact origins and outcomes."""
    packet = fixture()
    packet['realm'] = realm
    packet['capability']['origin'] = cap_origin
    packet['baseline']['origin'] = base_origin
    packet['baseline']['outcome'] = base_outcome
    packet['candidate']['run']['origin'] = cand_origin
    packet['candidate']['run']['outcome'] = cand_outcome
    return _rebind(packet)


def _simulated_pins(packet, origin):
    return MeasurementPins(origin, digest(packet['baseline']), digest(packet))


def _expected_origin_verdict(realm, cap_origin, base_origin, cand_origin,
                             base_outcome, cand_outcome, *, has_pins=False):
    """Derive expected (decision, reason, admissibility) from documented rules."""
    if not (cap_origin == base_origin == cand_origin):
        return ('hold', 'mixed_origins', 'inadmissible')
    origin = cap_origin
    if origin not in ('dry_run', *MEASURED):
        return ('hold', 'origin_not_benchmark', 'inadmissible')
    if (origin == 'dry_run') != (realm == 'fixture'):
        return ('hold', 'realm_origin_mismatch', 'inadmissible')
    expected_outcome = 'reported' if origin == 'measured_elsewhere' else 'completed'
    if base_outcome != expected_outcome or cand_outcome != expected_outcome:
        return ('hold', 'origin_outcome_mismatch', 'inadmissible')
    if realm == 'live' and not has_pins:
        return ('hold', 'independent_pins_missing', 'inadmissible')
    admissibility = 'fixture_only' if realm == 'fixture' else 'independently_pinned_measurement'
    return ('prefer_candidate', 'bounded_correct_work_gain', admissibility)


class OriginCombinationTests(unittest.TestCase):
    def _assert_verdict(self, verdict, *, expected_origins, decision, reason, admissibility):
        self.assertEqual(verdict['schema'], VERDICT)
        self.assertEqual(verdict['origins'], expected_origins)
        self.assertEqual(verdict['decision'], decision)
        self.assertEqual(verdict['reasons'], [reason])
        self.assertEqual(verdict['benchmark_admissibility'], admissibility)
        if decision == 'hold':
            self.assertIsNone(verdict['metrics'])
            self.assertEqual(verdict['support'], UNEVALUATED_SUPPORT)
        else:
            self.assertIsNotNone(verdict['metrics'])
        for field, value in UNCHANGED_AUTHORITY.items():
            self.assertEqual(verdict[field], value)

    def test_clean_controls_for_every_supported_combination(self):
        for realm, origin, outcome in SUPPORTED_CONTROLS:
            with self.subTest(realm=realm, origin=origin, outcome=outcome):
                packet = _build_pair(realm, origin, origin, origin, outcome, outcome)
                origins = {'capability': origin, 'baseline': origin, 'candidate': origin}

                absent = verify(packet, pins=None)
                exp_absent = _expected_origin_verdict(
                    realm, origin, origin, origin, outcome, outcome, has_pins=False)
                self._assert_verdict(
                    absent, expected_origins=origins,
                    decision=exp_absent[0], reason=exp_absent[1], admissibility=exp_absent[2])

                if realm == 'live':
                    pins = _simulated_pins(packet, origin)
                    pinned = verify(packet, pins=pins)
                    exp_pinned = _expected_origin_verdict(
                        realm, origin, origin, origin, outcome, outcome, has_pins=True)
                    self._assert_verdict(
                        pinned, expected_origins=origins,
                        decision=exp_pinned[0], reason=exp_pinned[1], admissibility=exp_pinned[2])
                else:
                    for pin_origin in MEASURED:
                        pins = _simulated_pins(packet, pin_origin)
                        with_pins = verify(packet, pins=pins)
                        self._assert_verdict(
                            with_pins, expected_origins=origins,
                            decision='prefer_candidate',
                            reason='bounded_correct_work_gain',
                            admissibility='fixture_only')

    def test_unanimous_origin_realm_and_outcome_table(self):
        for realm, origin, base_outcome, cand_outcome in product(
                REALMS, VALUE_ORIGINS, OUTCOMES, OUTCOMES):
            with self.subTest(realm=realm, origin=origin,
                              base_outcome=base_outcome, cand_outcome=cand_outcome):
                packet = _build_pair(realm, origin, origin, origin, base_outcome, cand_outcome)
                origins = {'capability': origin, 'baseline': origin, 'candidate': origin}

                # Without pins
                exp = _expected_origin_verdict(
                    realm, origin, origin, origin, base_outcome, cand_outcome, has_pins=False)
                verdict = verify(packet, pins=None)
                self._assert_verdict(
                    verdict, expected_origins=origins,
                    decision=exp[0], reason=exp[1], admissibility=exp[2])

                # With matching simulated MeasurementPins where applicable
                if realm == 'live':
                    pin_origins = (origin,) if origin in MEASURED else MEASURED
                    for pin_origin in pin_origins:
                        exp_pinned = _expected_origin_verdict(
                            realm, origin, origin, origin, base_outcome, cand_outcome, has_pins=True)
                        pinned = verify(packet, pins=_simulated_pins(packet, pin_origin))
                        self._assert_verdict(
                            pinned, expected_origins=origins,
                            decision=exp_pinned[0], reason=exp_pinned[1], admissibility=exp_pinned[2])

    def test_disagreement_in_each_origin_position(self):
        for realm, base_origin, outcome in SUPPORTED_CONTROLS:
            for position in ('capability', 'baseline', 'candidate'):
                candidates = ORIGINS if position == 'capability' else VALUE_ORIGINS
                for alt_origin in candidates:
                    if alt_origin == base_origin:
                        continue
                    with self.subTest(realm=realm, base_origin=base_origin,
                                      position=position, alt_origin=alt_origin):
                        selected = {
                            'capability': base_origin,
                            'baseline': base_origin,
                            'candidate': base_origin,
                        }
                        selected[position] = alt_origin
                        packet = _build_pair(
                            realm,
                            selected['capability'], selected['baseline'], selected['candidate'],
                            outcome, outcome)

                        self._assert_verdict(
                            verify(packet, pins=None),
                            expected_origins=selected,
                            decision='hold',
                            reason='mixed_origins',
                            admissibility='inadmissible')

                        if realm == 'live':
                            pins = _simulated_pins(packet, base_origin)
                            self._assert_verdict(
                                verify(packet, pins=pins),
                                expected_origins=selected,
                                decision='hold',
                                reason='mixed_origins',
                                admissibility='inadmissible')

    def test_mixed_origins_precedes_outcome_and_realm_holds(self):
        # Disagreement in one position combined with a swapped outcome and mismatched realm
        # must still report mixed_origins as the exact first reason.
        packet = _build_pair('live', 'estimated', 'dry_run', 'dry_run', 'reported', 'reported')
        origins = {'capability': 'estimated', 'baseline': 'dry_run', 'candidate': 'dry_run'}
        self._assert_verdict(
            verify(packet, pins=_simulated_pins(packet, 'measured_here')),
            expected_origins=origins,
            decision='hold',
            reason='mixed_origins',
            admissibility='inadmissible')

    def test_dry_run_in_live_realm_and_swapped_outcome_conventions(self):
        for base_outcome, cand_outcome in product(OUTCOMES, OUTCOMES):
            with self.subTest(realm='live', origin='dry_run',
                              base_outcome=base_outcome, cand_outcome=cand_outcome):
                packet = _build_pair('live', 'dry_run', 'dry_run', 'dry_run',
                                     base_outcome, cand_outcome)
                origins = {'capability': 'dry_run', 'baseline': 'dry_run', 'candidate': 'dry_run'}
                self._assert_verdict(
                    verify(packet, pins=None),
                    expected_origins=origins,
                    decision='hold',
                    reason='realm_origin_mismatch',
                    admissibility='inadmissible')
                for pin_origin in MEASURED:
                    self._assert_verdict(
                        verify(packet, pins=_simulated_pins(packet, pin_origin)),
                        expected_origins=origins,
                        decision='hold',
                        reason='realm_origin_mismatch',
                        admissibility='inadmissible')

        # Unanimous swapped local and external outcome conventions
        swapped = (
            ('fixture', 'dry_run', 'reported', 'reported'),
            ('live', 'measured_here', 'reported', 'reported'),
            ('live', 'measured_elsewhere', 'completed', 'completed'),
        )
        for realm, origin, base_outcome, cand_outcome in swapped:
            with self.subTest(realm=realm, origin=origin,
                              base_outcome=base_outcome, cand_outcome=cand_outcome):
                packet = _build_pair(realm, origin, origin, origin, base_outcome, cand_outcome)
                origins = {'capability': origin, 'baseline': origin, 'candidate': origin}
                self._assert_verdict(
                    verify(packet, pins=None),
                    expected_origins=origins,
                    decision='hold',
                    reason='origin_outcome_mismatch',
                    admissibility='inadmissible')
                if realm == 'live':
                    self._assert_verdict(
                        verify(packet, pins=_simulated_pins(packet, origin)),
                        expected_origins=origins,
                        decision='hold',
                        reason='origin_outcome_mismatch',
                        admissibility='inadmissible')

    def test_unknown_origin_structurally_invalid_results_raise(self):
        for lane in ('baseline', 'candidate'):
            # Non-null result with origin='unknown' and completed/reported outcome
            for outcome in OUTCOMES:
                with self.subTest(lane=lane, case='unknown_with_result', outcome=outcome):
                    packet = _build_pair('fixture', 'dry_run', 'dry_run', 'dry_run',
                                         'completed', 'completed')
                    run = packet['baseline'] if lane == 'baseline' else packet['candidate']['run']
                    run['origin'] = 'unknown'
                    run['outcome'] = outcome
                    _rebind(packet)
                    with self.assertRaisesRegex(Invalid, 'unexpected_result'):
                        verify(packet)

            # no_run / denied with non-null result (whether origin is unknown or not)
            for outcome in ('no_run', 'denied'):
                for origin in ('unknown', 'dry_run', 'measured_here'):
                    with self.subTest(lane=lane, case='non_null_no_run_denied',
                                      outcome=outcome, origin=origin):
                        packet = _build_pair('fixture', 'dry_run', 'dry_run', 'dry_run',
                                             'completed', 'completed')
                        run = packet['baseline'] if lane == 'baseline' else packet['candidate']['run']
                        run['origin'] = origin
                        run['outcome'] = outcome
                        _rebind(packet)
                        with self.assertRaisesRegex(Invalid, 'fabricated_measurement'):
                            verify(packet)

            # no_run / denied with null result but non-unknown origin
            for outcome in ('no_run', 'denied'):
                for origin in ('dry_run', 'measured_here', 'measured_elsewhere'):
                    with self.subTest(lane=lane, case='non_unknown_no_run_denied',
                                      outcome=outcome, origin=origin):
                        packet = _build_pair('fixture', 'dry_run', 'dry_run', 'dry_run',
                                             'completed', 'completed')
                        run = packet['baseline'] if lane == 'baseline' else packet['candidate']['run']
                        run['origin'] = origin
                        run['outcome'] = outcome
                        run['result'] = None
                        _rebind(packet)
                        with self.assertRaisesRegex(Invalid, 'fabricated_measurement'):
                            verify(packet)

            # failed / interrupted with non-null result
            for outcome in ('failed', 'interrupted'):
                with self.subTest(lane=lane, case='result_on_failed_interrupted', outcome=outcome):
                    packet = _build_pair('fixture', 'dry_run', 'dry_run', 'dry_run',
                                         'completed', 'completed')
                    run = packet['baseline'] if lane == 'baseline' else packet['candidate']['run']
                    run['outcome'] = outcome
                    _rebind(packet)
                    with self.assertRaisesRegex(Invalid, 'unexpected_result'):
                        verify(packet)

        # Unrecognized origin value in any position
        for position in ('capability', 'baseline', 'candidate'):
            with self.subTest(position=position, case='invalid_origin'):
                packet = _build_pair('fixture', 'dry_run', 'dry_run', 'dry_run',
                                     'completed', 'completed')
                if position == 'capability':
                    packet['capability']['origin'] = 'unrecognized'
                elif position == 'baseline':
                    packet['baseline']['origin'] = 'unrecognized'
                else:
                    packet['candidate']['run']['origin'] = 'unrecognized'
                _rebind(packet)
                with self.assertRaisesRegex(Invalid, 'invalid_origin'):
                    verify(packet)

    def test_unknown_origin_valid_evidence_holds_with_exact_reason(self):
        cases = (
            ('denied', 'denied'),
            ('no_run', 'no_run'),
            ('failed', 'failed'),
            ('interrupted', 'interrupted'),
            ('completed', 'missing_result'),
            ('reported', 'missing_result'),
        )
        for realm, base_origin, base_outcome in SUPPORTED_CONTROLS:
            for lane in ('baseline', 'candidate'):
                for outcome, suffix in cases:
                    with self.subTest(realm=realm, lane=lane, outcome=outcome):
                        packet = _build_pair(
                            realm, base_origin, base_origin, base_origin,
                            base_outcome, base_outcome)
                        run = packet['baseline'] if lane == 'baseline' else packet['candidate']['run']
                        run['origin'] = 'unknown'
                        run['outcome'] = outcome
                        run['result'] = None
                        _rebind(packet)

                        origins = {
                            'capability': base_origin,
                            'baseline': 'unknown' if lane == 'baseline' else base_origin,
                            'candidate': 'unknown' if lane == 'candidate' else base_origin,
                        }
                        self._assert_verdict(
                            verify(packet, pins=None),
                            expected_origins=origins,
                            decision='hold',
                            reason=f'{lane}_{suffix}',
                            admissibility='inadmissible')
                        if realm == 'live':
                            self._assert_verdict(
                                verify(packet, pins=_simulated_pins(packet, base_origin)),
                                expected_origins=origins,
                                decision='hold',
                                reason=f'{lane}_{suffix}',
                                admissibility='inadmissible')

        # All three origins unknown with null completed/reported results
        for outcome in OUTCOMES:
            with self.subTest(case='all_unknown', outcome=outcome):
                packet = _build_pair('live', 'unknown', 'unknown', 'unknown', outcome, outcome)
                packet['baseline']['result'] = None
                packet['candidate']['run']['result'] = None
                _rebind(packet)
                self._assert_verdict(
                    verify(packet, pins=None),
                    expected_origins={'capability': 'unknown', 'baseline': 'unknown',
                                      'candidate': 'unknown'},
                    decision='hold',
                    reason='baseline_missing_result',
                    admissibility='inadmissible')

    def test_rebind_prevents_stale_seal_explanations(self):
        # Verify that mutating capability without rebinding fails on context seal,
        # and that _rebind refreshes every downstream commitment.
        stale = fixture()
        stale['capability']['machine_sha256'] = digest('other machine')
        stale_verdict = verify(stale)
        self.assertEqual((stale_verdict['decision'], stale_verdict['reasons']),
                         ('hold', ['baseline_context_mismatch']))

        rebound = deepcopy(stale)
        _rebind(rebound)
        rebound_verdict = verify(rebound)
        self.assertEqual((rebound_verdict['decision'], rebound_verdict['reasons']),
                         ('prefer_candidate', ['bounded_correct_work_gain']))
        self.assertIsNotNone(rebound_verdict['metrics'])

        # With all origins set to estimated and seals refreshed, verify reports
        # origin_not_benchmark and never a stale-seal hold.
        estimated = _build_pair('live', 'estimated', 'estimated', 'estimated',
                                'completed', 'completed')
        estimated_verdict = verify(estimated)
        self.assertEqual((estimated_verdict['decision'], estimated_verdict['reasons']),
                         ('hold', ['origin_not_benchmark']))
        self.assertIsNone(estimated_verdict['metrics'])


if __name__ == '__main__':
    unittest.main()
