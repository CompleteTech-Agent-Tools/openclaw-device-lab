"""Raw presence checks distinguish absence from failures after open."""
import hashlib
import os
from unittest.mock import patch

from measurement import IntegrityError
from measurement.tests.support import Synthetic


class RawPresenceTests(Synthetic):
    def reference(self, flow, key):
        flow.begin()
        flow.send('decision', {'choice': 'report', 'reason': 'synthetic',
                               'inputs': [flow.last]})
        flow.send('after', {'outcome': 'reported', 'origin': 'source_verified',
                            'reason': None, 'basis': key, 'result': None})

    def fault_read(self, target, fail_at=1):
        """Patch reads of target's inode, leaving journal reads alone."""
        original = os.read
        identity = target.stat()
        reads = 0

        def read(fd, size):
            nonlocal reads
            st = os.fstat(fd)
            if (st.st_dev, st.st_ino) == (identity.st_dev, identity.st_ino):
                reads += 1
                if reads == fail_at:
                    raise FileNotFoundError('injected after open')
            return original(fd, size)

        return patch('measurement.journal.os.read', side_effect=read)

    def fault_fstat(self, target):
        """Fail descriptor validation after open, without affecting other files."""
        original = os.fstat
        identity = target.stat()

        def fstat(fd):
            st = original(fd)
            if (st.st_dev, st.st_ino) == (identity.st_dev, identity.st_ino):
                raise FileNotFoundError('injected after open')
            return st

        return patch('measurement.journal.os.fstat', side_effect=fstat)

    def fault_close(self, target):
        """Raise after the raw descriptor has actually been released."""
        original = os.close
        identity = target.stat()

        def close(fd):
            st = os.fstat(fd)
            matches = (st.st_dev, st.st_ino) == (identity.st_dev, identity.st_ino)
            original(fd)
            if matches:
                raise FileNotFoundError('injected after close')

        return patch('measurement.journal.os.close', side_effect=close)

    def test_absence_controls_first_storage_and_referenced_proof(self):
        flow = self.new(seed_proofs=False)
        content = b'synthetic-first-proof'
        key = hashlib.sha256(content).hexdigest()
        self.assertEqual(flow.j.put_raw(content), key)

        flow.begin()
        flow.send('decision', {'choice': 'report', 'reason': 'synthetic', 'inputs': [flow.last]})
        proof = flow.j.put_raw(b'synthetic-referenced-proof')
        flow.send('after', {'outcome': 'reported', 'origin': 'source_verified',
                            'reason': None, 'basis': proof, 'result': None})
        self.assertTrue(flow.j.verify())
        (flow.path / 'raw' / proof).unlink()
        view = flow.view()
        self.assertTrue(view['history'][0]['missing_raw'])
        with self.assertRaises(IntegrityError):
            flow.j.verify()

    def test_file_not_found_during_read_is_integrity_failure_and_retry_works(self):
        flow = self.new()
        content = b'x' * 150_000
        key = flow.j.put_raw(content)
        target = flow.path / 'raw' / key
        self.reference(flow, key)
        original_stat = target.stat()
        tip = flow.j.verify()
        projection = flow.j.project()
        with self.fault_read(target, fail_at=2):
            with self.assertRaises(IntegrityError):
                flow.j.project()
        with self.fault_read(target, fail_at=2):
            with self.assertRaises(IntegrityError):
                flow.j.verify()
        with self.fault_read(target, fail_at=2):
            with self.assertRaises(IntegrityError):
                flow.j.put_raw(content)
        self.assertEqual(flow.j.verify(), tip)
        self.assertEqual(flow.j.project(), projection)
        after_stat = target.stat()
        self.assertEqual((after_stat.st_dev, after_stat.st_ino),
                         (original_stat.st_dev, original_stat.st_ino))

    def test_file_not_found_during_descriptor_check_is_integrity_failure(self):
        flow = self.new()
        content = b'synthetic:descriptor-check-proof'
        key = flow.j.put_raw(content)
        target = flow.path / 'raw' / key
        self.reference(flow, key)
        original_stat = target.stat()
        tip = flow.j.verify()
        with self.fault_fstat(target):
            with self.assertRaises(IntegrityError):
                flow.j.project()
            with self.assertRaises(IntegrityError):
                flow.j.verify()
            with self.assertRaises(IntegrityError):
                flow.j.put_raw(content)
        self.assertEqual(flow.j.verify(), tip)
        after_stat = target.stat()
        self.assertEqual((after_stat.st_dev, after_stat.st_ino),
                         (original_stat.st_dev, original_stat.st_ino))

    def test_file_not_found_on_close_preserves_append_state_and_retry(self):
        flow = self.new()
        target_data = b'synthetic:close-proof'
        key = flow.j.put_raw(target_data)
        target = flow.path / 'raw' / key
        flow.begin()
        flow.send('decision', {'choice': 'report', 'reason': 'synthetic', 'inputs': [flow.last]})
        event = flow.event('after', {'outcome': 'reported', 'origin': 'source_verified',
                                     'reason': None, 'basis': key, 'result': None})
        prior_tip = flow.j.verify()
        prior_log = (flow.path / 'events.jsonl').read_bytes()
        prior_tip_file = (flow.path / 'tip.json').read_bytes()
        with self.fault_close(target):
            with self.assertRaises(IntegrityError):
                flow.j.append(event)
        self.assertEqual(flow.j.verify(), prior_tip)
        self.assertEqual((flow.path / 'events.jsonl').read_bytes(), prior_log)
        self.assertEqual((flow.path / 'tip.json').read_bytes(), prior_tip_file)
        self.assertEqual(flow.j.append(event), flow.j.verify())
