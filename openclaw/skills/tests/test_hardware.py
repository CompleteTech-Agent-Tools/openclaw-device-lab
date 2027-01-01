"""Offline hardware tests using only synthetic OS and filesystem sources."""
import copy
import io
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'device-lab' / 'scripts'))
import hardware
import core


class Fake:
    def __init__(self):
        self.files = {
            '/proc/meminfo': 'MemTotal: 8192 kB\nMemAvailable: 4096 kB\n',
            '/proc/self/cgroup': '0::/tenant/job\n',
            '/proc/self/mountinfo': '1 0 0:1 / /cg rw - cgroup2 cgroup rw\n',
            '/cg/tenant/job/memory.max': '3000000', '/cg/tenant/job/memory.current': '1000000',
            '/cg/tenant/memory.max': '2500000', '/cg/tenant/memory.current': '1500000',
            '/cg/memory.max': 'max', '/cg/memory.current': '2000000',
            '/cg/tenant/job/cpu.max': '250000 100000',
            '/cg/tenant/cpu.max': '150000 100000', '/cg/cpu.max': 'max 100000',
        }
        self.dirs = {'/sys/bus/pci/devices': [], '/sys/class/drm': []}
        self.os = 'linux'
        self.page_size_bytes = 4096
        self.reads = []
    def os_name(self): return self.os
    def architecture(self): return 'x86_64'
    def affinity(self): return [0, 1, 2, 3]
    def logical_count(self): return 8
    def physical_memory(self): return 999999
    def page_size(self):
        if isinstance(self.page_size_bytes, Exception):
            raise self.page_size_bytes
        return self.page_size_bytes
    def address_limit(self): return 6000000
    def read(self, path):
        self.reads.append(path)
        v = self.files[path]
        if isinstance(v, Exception): raise v
        return v
    def listdir(self, path):
        self.reads.append(path)
        v = self.dirs[path]
        if isinstance(v, Exception): raise v
        return v


class ScriptedCgroupSnapshots(Fake):
    """Return successive proc snapshots while keeping cgroup files synthetic."""
    def __init__(self, snapshots):
        super().__init__()
        self.snapshots = list(snapshots)
        self.snapshot_reads = {'/proc/self/cgroup': 0,
                               '/proc/self/mountinfo': 0}

    def read(self, path):
        if path in self.snapshot_reads:
            index = self.snapshot_reads[path]
            self.snapshot_reads[path] += 1
            snapshot_index = min(index, len(self.snapshots) - 1)
            snapshot = self.snapshots[snapshot_index]
            value = snapshot.get(path)
            if value is None:
                raise OSError('scripted snapshot unavailable')
            self.reads.append(path)
            if isinstance(value, Exception):
                raise value
            return value
        return super().read(path)


class ScriptedReads(Fake):
    """Return successive scripted values for selected paths."""
    def __init__(self, sequences):
        super().__init__()
        self.sequences = {path: list(values) for path, values in sequences.items()}
        self.path_counts = {}

    def read(self, path):
        if path in self.sequences:
            index = self.path_counts.get(path, 0)
            self.path_counts[path] = index + 1
            values = self.sequences[path]
            value = values[min(index, len(values) - 1)]
            self.reads.append(path)
            if isinstance(value, Exception):
                raise value
            return value
        return super().read(path)


class HardwareTests(unittest.TestCase):
    def test_wire_integer_boundaries_keep_observation_groups_safe(self):
        maximum = 2**63 - 1

        def round_trip(inventory):
            self.assertIsNone(hardware.validate_inventory(inventory))
            wire = core.canonical(inventory)
            self.assertEqual(core.canonical(json.loads(wire)), wire)
            self.assertEqual(core.digest(inventory), core.digest(json.loads(wire)))

        # Linux reports memory in KiB, so check the product, not merely the
        # decimal token. The largest exact representable conversion is safe.
        linux = Fake()
        largest_kib = maximum // 1024
        linux.files['/proc/meminfo'] = (
            f'MemTotal: {largest_kib} kB\nMemAvailable: 0 kB\n')
        inventory = hardware.probe(linux)
        self.assertEqual(inventory['memory']['total_bytes'], largest_kib * 1024)
        self.assertEqual(inventory['memory']['available_bytes'], 0)
        round_trip(inventory)

        # One KiB beyond the portable byte range makes only the meminfo group
        # unknown; independent cgroup and CPU observations remain available.
        linux.files['/proc/meminfo'] = (
            f'MemTotal: {largest_kib + 1} kB\nMemAvailable: 0 kB\n')
        inventory = hardware.probe(linux)
        self.assertIsNone(inventory['memory']['total_bytes'])
        self.assertIsNone(inventory['memory']['available_bytes'])
        self.assertEqual(inventory['cpu']['logical_count'], 8)
        self.assertEqual(inventory['memory']['visible_cgroup_limit_bytes'], 2500000)
        round_trip(inventory)

        # Portable physical-memory readings use the same emitted-byte bound.
        portable = Fake()
        portable.os = 'darwin'
        portable.physical_memory = lambda: maximum
        inventory = hardware.probe(portable)
        self.assertEqual(inventory['memory']['total_bytes'], maximum)
        round_trip(inventory)
        portable.physical_memory = lambda: maximum + 1
        inventory = hardware.probe(portable)
        self.assertIsNone(inventory['memory']['total_bytes'])
        round_trip(inventory)

        # Huge ASCII counters must not escape the group's unknown fallback.
        # Memory cgroup failure leaves the CPU quota and ordinary memory data.
        linux = Fake()
        huge = '9' * 5000
        linux.files['/cg/tenant/memory.max'] = huge
        inventory = hardware.probe(linux)
        self.assertEqual(inventory['memory']['cgroup_status'], 'unknown')
        self.assertIsNone(inventory['memory']['visible_cgroup_limit_bytes'])
        self.assertEqual(inventory['cpu']['visible_quota_cores'], [3, 2])
        round_trip(inventory)

        # Raw quota and period counters can exceed the wire range when their
        # exact reduced fraction is small. Reduction happens before emission.
        linux = Fake()
        linux.files['/cg/tenant/job/cpu.max'] = f'{maximum * 3} {maximum * 6}'
        linux.files['/cg/tenant/cpu.max'] = f'{maximum * 4} {maximum * 8}'
        inventory = hardware.probe(linux)
        self.assertEqual(inventory['cpu']['visible_quota_cores'], [1, 2])
        self.assertEqual(inventory['memory']['effective_available_bytes'], None)
        round_trip(inventory)

        # A reduced fraction whose emitted numerator/denominator crosses the
        # wire ceiling is unknown, while other groups remain usable.
        linux.files['/cg/tenant/job/cpu.max'] = f'{maximum + 1} 1'
        linux.files['/cg/tenant/cpu.max'] = 'max 100000'
        inventory = hardware.probe(linux)
        self.assertEqual(inventory['cpu']['cgroup_status'], 'unknown')
        self.assertIsNone(inventory['cpu']['visible_quota_cores'])
        self.assertEqual(inventory['memory']['total_bytes'], 8388608)
        round_trip(inventory)

    def test_validator_rejects_wire_integer_overflow_in_every_counter_group(self):
        base = hardware.probe(Fake())
        base['gpu']['pci'] = {
            'status': 'observed',
            'counts': {'nvidia': 1, 'amd': 0, 'intel': 0, 'other': 0}}
        oversized = [
            ('logical_count', lambda r: r['cpu'].__setitem__('logical_count', 2**63)),
            ('affinity_count', lambda r: r['cpu'].__setitem__('affinity_count', 2**63)),
            ('quota numerator', lambda r: r['cpu'].__setitem__('visible_quota_cores', [2**63, 1])),
            ('quota denominator', lambda r: r['cpu'].__setitem__('visible_quota_cores', [1, 2**63])),
            ('total bytes', lambda r: r['memory'].__setitem__('total_bytes', 2**63)),
            ('available bytes', lambda r: r['memory'].__setitem__('available_bytes', 2**63)),
            ('cgroup limit', lambda r: r['memory'].__setitem__('visible_cgroup_limit_bytes', 2**63)),
            ('cgroup headroom', lambda r: r['memory'].__setitem__('visible_cgroup_headroom_bytes', 2**63)),
            ('address limit', lambda r: r['memory'].__setitem__('address_limit_bytes', 2**63)),
            ('GPU count', lambda r: r['gpu']['pci']['counts'].__setitem__('nvidia', 2**63)),
        ]
        for label, mutate in oversized:
            with self.subTest(field=label):
                candidate = copy.deepcopy(base)
                mutate(candidate)
                # The generic canonical encoder admits wider derived integers;
                # replay's hardware schema must enforce its portable field cap.
                core.canonical(candidate)
                with self.assertRaises(ValueError):
                    hardware.validate_inventory(candidate)

    def test_v2_ancestors_and_limits(self):
        result = hardware.probe(Fake())
        self.assertEqual(result['cpu'], {'affinity_count': 4, 'quota_cores': None, 'visible_quota_cores': [3, 2], 'cgroup_status': 'visible_only', 'logical_count': 8, 'features': None})
        self.assertEqual(result['memory'], {'total_bytes': 8388608, 'available_bytes': 4194304,
            'visible_cgroup_limit_bytes': 2500000, 'visible_cgroup_headroom_bytes': 1000000,
            'effective_available_bytes': None, 'address_limit_bytes': 6000000, 'cgroup_status': 'visible_only'})
        self.assertEqual(result['gpu']['pci']['status'], 'unknown')

    def test_v1_mapped_root_and_unlimited(self):
        f = Fake()
        f.files['/proc/self/cgroup'] = '5:memory:/tenant/job\n4:cpu,cpuacct:/tenant/job\n'
        f.files['/proc/self/mountinfo'] = ('1 0 0:1 /tenant /mem rw - cgroup cgroup rw,memory\n'
                                           '2 0 0:2 /tenant /cpu rw - cgroup cgroup rw,cpu,cpuacct\n')
        f.files.update({'/mem/job/memory.limit_in_bytes': '4000000', '/mem/job/memory.usage_in_bytes': '1000000',
                        '/mem/memory.limit_in_bytes': '9223372036854771712', '/mem/memory.usage_in_bytes': '123',
                        '/cpu/job/cpu.cfs_quota_us': '-1', '/cpu/job/cpu.cfs_period_us': '100000',
                        '/cpu/cpu.cfs_quota_us': '50000', '/cpu/cpu.cfs_period_us': '100000'})
        result = hardware.probe(f)
        self.assertEqual(result['memory']['visible_cgroup_headroom_bytes'], 3000000)
        self.assertEqual(result['cpu']['visible_quota_cores'], [1, 2])
        self.assertEqual(result['memory']['cgroup_status'], 'visible_only')
        self.assertIsNone(result['memory']['effective_available_bytes'])
        self.assertIsNone(result['cpu']['quota_cores'])

    def test_v1_memory_sentinel_uses_source_page_size_and_preserves_finite_ancestors(self):
        def source_for(page_size, leaf_limit, parent_limit, *, unavailable=False):
            source = Fake()
            source.page_size_bytes = OSError('page size unavailable') if unavailable else page_size
            source.files['/proc/self/cgroup'] = '5:memory:/tenant/job\n'
            source.files['/proc/self/mountinfo'] = (
                '1 0 0:1 / /cg rw - cgroup cgroup rw,memory\n')
            leaf_current = leaf_limit if leaf_limit != ((1 << 63) - 1) // page_size * page_size else 100
            parent_current = parent_limit if parent_limit != ((1 << 63) - 1) // page_size * page_size else 200
            source.files.update({
                '/cg/tenant/job/memory.limit_in_bytes': str(leaf_limit),
                '/cg/tenant/job/memory.usage_in_bytes': str(leaf_current),
                '/cg/tenant/memory.limit_in_bytes': str(parent_limit),
                '/cg/tenant/memory.usage_in_bytes': str(parent_current),
                '/cg/memory.limit_in_bytes': str(parent_limit),
                '/cg/memory.usage_in_bytes': '300',
            })
            return source

        for page_size in (4096, 16384, 65536):
            sentinel = ((1 << 63) - 1) // page_size * page_size
            finite = sentinel - 2 * page_size
            for leaf, parent in ((sentinel, finite), (finite, sentinel)):
                with self.subTest(page_size=page_size, leaf_first=leaf == sentinel):
                    inventory = hardware.probe(source_for(page_size, leaf, parent))
                    memory = inventory['memory']
                    self.assertEqual(memory['visible_cgroup_limit_bytes'], finite)
                    # An exhausted finite ancestor remains visible even when
                    # another level is unlimited.
                    self.assertEqual(memory['visible_cgroup_headroom_bytes'], 0)
                    self.assertIsNone(memory['effective_available_bytes'])
                    self.assertEqual(memory['cgroup_status'], 'visible_only')
                    self.assertIsNone(hardware.validate_inventory(inventory))

            # A nearby page-aligned finite value must not be treated as the
            # unlimited sentinel, and a value just above it is finite too.
            for near in (sentinel - page_size, sentinel + 1):
                with self.subTest(page_size=page_size, nearby=near):
                    inventory = hardware.probe(source_for(page_size, near, near))
                    self.assertEqual(inventory['memory']['visible_cgroup_limit_bytes'], near)
                    self.assertEqual(inventory['memory']['visible_cgroup_headroom_bytes'], 0)
                    self.assertIsNone(inventory['memory']['effective_available_bytes'])
                    self.assertIsNone(hardware.validate_inventory(inventory))

        # Without page geometry, a LONG_MAX-like value is ambiguous and must
        # not escape as a huge finite budget.
        sentinel_64k = ((1 << 63) - 1) // 65536 * 65536
        unknown = hardware.probe(source_for(65536, sentinel_64k, sentinel_64k,
                                            unavailable=True))
        self.assertEqual(unknown['memory']['cgroup_status'], 'unknown')
        self.assertIsNone(unknown['memory']['visible_cgroup_limit_bytes'])
        self.assertIsNone(unknown['memory']['visible_cgroup_headroom_bytes'])
        self.assertIsNone(unknown['memory']['effective_available_bytes'])
        self.assertIsNone(hardware.validate_inventory(unknown))

    def test_v2_memory_limits_do_not_depend_on_page_size(self):
        source = Fake()
        source.page_size_bytes = OSError('v2 has no v1 sentinel')
        source.files['/cg/tenant/job/memory.max'] = '1234567'
        source.files['/cg/tenant/memory.max'] = '2345678'
        inventory = hardware.probe(source)
        self.assertEqual(inventory['memory']['visible_cgroup_limit_bytes'], 1234567)
        self.assertEqual(inventory['memory']['visible_cgroup_headroom_bytes'], 234567)
        self.assertIsNone(inventory['memory']['effective_available_bytes'])
        self.assertIsNone(hardware.validate_inventory(inventory))

    def test_cpu_fraction_minimum_is_exact_across_v1_and_v2_ancestors(self):
        def source_for(version, leaf, parent):
            f = Fake()
            if version == 2:
                f.files['/proc/self/cgroup'] = '0::/tenant/job\n'
                f.files['/proc/self/mountinfo'] = '1 0 0:1 / /cg rw - cgroup2 cgroup rw\n'
                f.files['/cg/tenant/job/cpu.max'] = leaf
                f.files['/cg/tenant/cpu.max'] = parent
            else:
                f.files['/proc/self/cgroup'] = (
                    '5:memory:/tenant/job\n4:cpu,cpuacct:/tenant/job\n')
                f.files['/proc/self/mountinfo'] = (
                    '1 0 0:1 /tenant /mem rw - cgroup cgroup rw,memory\n'
                    '2 0 0:2 / /cg rw - cgroup cgroup rw,cpu,cpuacct\n')
                leaf_quota, leaf_period = leaf.split()
                parent_quota, parent_period = parent.split()
                f.files.update({
                    '/cg/tenant/job/cpu.cfs_quota_us': leaf_quota,
                    '/cg/tenant/job/cpu.cfs_period_us': leaf_period,
                    '/cg/tenant/cpu.cfs_quota_us': parent_quota,
                    '/cg/tenant/cpu.cfs_period_us': parent_period,
                    '/cg/cpu.cfs_quota_us': parent_quota,
                    '/cg/cpu.cfs_period_us': parent_period,
                    '/mem/job/memory.limit_in_bytes': '3000000',
                    '/mem/job/memory.usage_in_bytes': '1000000',
                    '/mem/memory.limit_in_bytes': '2500000',
                    '/mem/memory.usage_in_bytes': '1500000',
                })
            return f

        # The parent has the smaller raw quota (2 < 3), but the exact minimum
        # comes from comparing each quota with its own period: 3/10 < 2/5.
        readings = {
            2: ('3 10', '2 5'),
            1: ('3 10', '2 5'),
        }
        for version, (leaf, parent) in readings.items():
            with self.subTest(version=version):
                inventory = hardware.probe(source_for(version, leaf, parent))
                self.assertEqual(inventory['cpu']['visible_quota_cores'], [3, 10])
                self.assertIsNone(inventory['cpu']['quota_cores'])
                self.assertEqual(inventory['cpu']['cgroup_status'], 'visible_only')
                self.assertIsNone(hardware.validate_inventory(inventory))

        # These distinct fractions round to the same binary float. Exact
        # comparison must retain the smaller 3333333333333333/10^16 value.
        close = {
            2: ('3333333333333333 10000000000000000', '1 3'),
            1: ('3333333333333333 10000000000000000', '1 3'),
        }
        self.assertEqual(float(3333333333333333 / 10000000000000000), float(1 / 3))
        for version, (leaf, parent) in close.items():
            with self.subTest(version=version, case='float collision'):
                inventory = hardware.probe(source_for(version, leaf, parent))
                self.assertEqual(inventory['cpu']['visible_quota_cores'],
                                 [3333333333333333, 10000000000000000])
                self.assertIsNone(hardware.validate_inventory(inventory))

        # Equivalent unreduced inputs normalize to the same exact minimum and
        # therefore retain stable inventory identity.
        v2_equivalent = hardware.probe(source_for(2, '2 6', '4 12'))
        v1_equivalent = hardware.probe(source_for(1, '2 6', '4 12'))
        self.assertEqual(v2_equivalent['cpu']['visible_quota_cores'], [1, 3])
        self.assertEqual(v1_equivalent['cpu']['visible_quota_cores'], [1, 3])
        self.assertIsNone(hardware.validate_inventory(v2_equivalent))
        self.assertIsNone(hardware.validate_inventory(v1_equivalent))
        equivalent_unreduced = hardware.probe(source_for(2, '1 3', '2 6'))
        self.assertEqual(hardware.identity(v2_equivalent), hardware.identity(v1_equivalent))
        self.assertEqual(hardware.identity(v2_equivalent), hardware.identity(equivalent_unreduced))

    def test_cpu_unlimited_markers_and_invalid_ancestors(self):
        def source_for(version, leaf_quota, leaf_period='100000', parent_quota=None,
                       parent_period='100000'):
            f = Fake()
            if version == 2:
                f.files['/proc/self/cgroup'] = '0::/tenant/job\n'
                f.files['/proc/self/mountinfo'] = '1 0 0:1 / /cg rw - cgroup2 cgroup rw\n'
                f.files['/cg/tenant/job/cpu.max'] = f'{leaf_quota} {leaf_period}'
                if parent_quota is not None:
                    f.files['/cg/tenant/cpu.max'] = f'{parent_quota} {parent_period}'
            else:
                f.files['/proc/self/cgroup'] = (
                    '5:memory:/tenant/job\n4:cpu,cpuacct:/tenant/job\n')
                f.files['/proc/self/mountinfo'] = (
                    '1 0 0:1 /tenant /mem rw - cgroup cgroup rw,memory\n'
                    '2 0 0:2 / /cg rw - cgroup cgroup rw,cpu,cpuacct\n')
                f.files.update({
                    '/cg/tenant/job/cpu.cfs_quota_us': str(leaf_quota),
                    '/cg/tenant/job/cpu.cfs_period_us': str(leaf_period),
                    '/cg/cpu.cfs_quota_us': str(
                        parent_quota if parent_quota is not None else '-1'),
                    '/cg/cpu.cfs_period_us': str(parent_period),
                    '/mem/job/memory.limit_in_bytes': '3000000',
                    '/mem/job/memory.usage_in_bytes': '1000000',
                    '/mem/memory.limit_in_bytes': '2500000',
                    '/mem/memory.usage_in_bytes': '1500000',
                })
                if parent_quota is not None:
                    f.files.update({
                        '/cg/tenant/cpu.cfs_quota_us': str(parent_quota),
                        '/cg/tenant/cpu.cfs_period_us': str(parent_period),
                    })
            return f

        for version, valid_unlimited, wrong_unlimited in ((2, 'max', '-1'), (1, '-1', 'max')):
            with self.subTest(version=version, case='unlimited'):
                inventory = hardware.probe(source_for(version, valid_unlimited,
                                                      parent_quota=valid_unlimited))
                self.assertIsNone(inventory['cpu']['visible_quota_cores'])
                self.assertIsNone(inventory['cpu']['quota_cores'])
                self.assertEqual(inventory['cpu']['cgroup_status'], 'visible_only')
                self.assertIsNone(hardware.validate_inventory(inventory))
            with self.subTest(version=version, case='wrong marker'):
                inventory = hardware.probe(source_for(version, wrong_unlimited,
                                                      parent_quota=valid_unlimited))
                self.assertEqual(inventory['cpu']['cgroup_status'], 'unknown')
                self.assertIsNone(inventory['cpu']['visible_quota_cores'])

        for version in (1, 2):
            with self.subTest(version=version, case='zero quota'):
                inventory = hardware.probe(source_for(version, '50000', parent_quota='0'))
                self.assertEqual(inventory['cpu']['cgroup_status'], 'unknown')
                self.assertIsNone(inventory['cpu']['visible_quota_cores'])
            with self.subTest(version=version, case='bad parent period'):
                inventory = hardware.probe(source_for(version, '50000', parent_quota='25000',
                                                      parent_period='0'))
                self.assertEqual(inventory['cpu']['cgroup_status'], 'unknown')
                self.assertIsNone(inventory['cpu']['visible_quota_cores'])
                self.assertEqual(inventory['memory']['visible_cgroup_limit_bytes'], 2500000)
                self.assertEqual(inventory['memory']['visible_cgroup_headroom_bytes'], 1000000)
                self.assertIsNone(inventory['memory']['effective_available_bytes'])
                self.assertIsNone(hardware.validate_inventory(inventory))

        # Unknown is distinct from a completely observed unlimited hierarchy;
        # CPU capacity stays unset while independent memory observations remain.
        unknown = hardware.probe(source_for(2, '50000', parent_quota='25000',
                                           parent_period='bad'))
        unlimited = hardware.probe(source_for(2, 'max', parent_quota='max'))
        self.assertEqual(unknown['cpu']['cgroup_status'], 'unknown')
        self.assertEqual(unlimited['cpu']['cgroup_status'], 'visible_only')
        for inventory in (unknown, unlimited):
            self.assertIsNone(inventory['cpu']['quota_cores'])
            self.assertEqual(inventory['memory']['visible_cgroup_limit_bytes'], 2500000)
            self.assertEqual(inventory['memory']['visible_cgroup_headroom_bytes'], 1000000)
            self.assertIsNone(inventory['memory']['effective_available_bytes'])
            self.assertIsNone(hardware.validate_inventory(inventory))

    def test_hierarchy_rejects_competing_and_prefix_only_mounts(self):
        cases = [
            ('two roots for one controller',
             '5:memory:/tenant/job\n4:cpu,cpuacct:/tenant/job\n',
             '1 0 0:1 /tenant /first rw - cgroup cgroup rw,memory\n'
             '2 0 0:2 /tenant /second rw - cgroup cgroup rw,memory\n'
             '3 0 0:3 /tenant /cpu rw - cgroup cgroup rw,cpu,cpuacct\n',
             ['/first/job/memory.limit_in_bytes', '/second/job/memory.limit_in_bytes']),
            ('hybrid candidates',
             '5:memory:/tenant/job\n0::/tenant/job\n4:cpu,cpuacct:/tenant/job\n',
             '1 0 0:1 /tenant /legacy rw - cgroup cgroup rw,memory\n'
             '2 0 0:2 / /unified rw - cgroup2 cgroup rw\n'
             '3 0 0:3 /tenant /cpu rw - cgroup cgroup rw,cpu,cpuacct\n',
             ['/legacy/job/memory.limit_in_bytes', '/unified/tenant/job/memory.max']),
            ('textual prefix only',
             '5:memory:/tenantish/job\n4:cpu,cpuacct:/tenant/job\n',
             '1 0 0:1 /tenant /prefix rw - cgroup cgroup rw,memory\n'
             '2 0 0:2 /tenant /cpu rw - cgroup cgroup rw,cpu,cpuacct\n',
             ['/prefix/ish/job/memory.limit_in_bytes']),
        ]
        for label, memberships, mountinfo, candidate_reads in cases:
            with self.subTest(label=label):
                f = Fake()
                f.files['/proc/self/cgroup'] = memberships
                f.files['/proc/self/mountinfo'] = mountinfo
                f.files.update({
                    '/first/job/memory.limit_in_bytes': '100',
                    '/first/job/memory.usage_in_bytes': '10',
                    '/second/job/memory.limit_in_bytes': '200',
                    '/second/job/memory.usage_in_bytes': '20',
                    '/legacy/job/memory.limit_in_bytes': '300',
                    '/legacy/job/memory.usage_in_bytes': '30',
                    '/unified/tenant/job/memory.max': '400',
                    '/unified/tenant/job/memory.current': '40',
                })
                result = hardware.probe(f)
                self.assertIsNone(hardware.validate_inventory(result))
                self.assertEqual(result['memory']['cgroup_status'], 'unknown')
                self.assertIsNone(result['memory']['visible_cgroup_limit_bytes'])
                self.assertIsNone(result['memory']['visible_cgroup_headroom_bytes'])
                self.assertIsNone(result['memory']['effective_available_bytes'])
                self.assertEqual(result['memory']['total_bytes'], 8388608)
                self.assertEqual(result['cpu']['logical_count'], 8)
                self.assertTrue(set(candidate_reads).isdisjoint(f.reads))

    def test_unique_v1_mapping_reads_visible_parent_and_leaf_only(self):
        f = Fake()
        f.files['/proc/self/cgroup'] = '5:memory:/tenant/job\n4:cpu,cpuacct:/tenant/job\n'
        f.files['/proc/self/mountinfo'] = (
            '1 0 0:1 /tenant /mem rw - cgroup cgroup rw,memory\n'
            '2 0 0:2 /tenant /cpu rw - cgroup cgroup rw,cpu,cpuacct\n')
        f.files.update({
            '/mem/job/memory.limit_in_bytes': '4000000',
            '/mem/job/memory.usage_in_bytes': '1000000',
            '/mem/memory.limit_in_bytes': '2500000',
            '/mem/memory.usage_in_bytes': '1500000',
        })
        result = hardware.probe(f)
        self.assertIsNone(hardware.validate_inventory(result))
        self.assertEqual(result['memory']['visible_cgroup_limit_bytes'], 2500000)
        self.assertEqual(result['memory']['visible_cgroup_headroom_bytes'], 1000000)
        self.assertIsNone(result['memory']['effective_available_bytes'])
        self.assertEqual(result['memory']['cgroup_status'], 'visible_only')
        self.assertTrue({'/mem/job/memory.limit_in_bytes', '/mem/job/memory.usage_in_bytes',
                         '/mem/memory.limit_in_bytes', '/mem/memory.usage_in_bytes'}.issubset(f.reads))
        self.assertFalse(any(path.startswith('/tenant') for path in f.reads))

    def test_cgroup_limits_are_discarded_if_mapping_changes_during_read(self):
        memberships = '5:memory:/tenant/job\n4:cpu,cpuacct:/tenant/job\n'
        original_mounts = (
            '1 0 0:1 /tenant /mem rw - cgroup cgroup rw,memory\n'
            '2 0 0:2 /tenant /cpu rw - cgroup cgroup rw,cpu,cpuacct\n')
        stable = {'/proc/self/cgroup': memberships,
                  '/proc/self/mountinfo': original_mounts}
        moved = {'/proc/self/cgroup':
                 '5:memory:/tenant/moved\n4:cpu,cpuacct:/tenant/job\n',
                 '/proc/self/mountinfo': original_mounts}
        replaced_root = {'/proc/self/cgroup': memberships,
                         '/proc/self/mountinfo': (
                             '1 0 0:1 /job /mem rw - cgroup cgroup rw,memory\n'
                             '2 0 0:2 /tenant /cpu rw - cgroup cgroup rw,cpu,cpuacct\n')}
        ambiguous = {'/proc/self/cgroup': memberships,
                     '/proc/self/mountinfo': original_mounts +
                     '3 0 0:3 /tenant /mem2 rw - cgroup cgroup rw,memory\n'}

        def source(second):
            # Memory consumes the changed second snapshot; CPU gets a later
            # stable view so the test can verify it remains independent.
            f = ScriptedCgroupSnapshots([stable, second, stable])
            f.files.update({
                '/mem/job/memory.limit_in_bytes': '3000000',
                '/mem/job/memory.usage_in_bytes': '1000000',
                '/mem/memory.limit_in_bytes': '2500000',
                '/mem/memory.usage_in_bytes': '1500000',
                '/cpu/job/cpu.cfs_quota_us': '200000',
                '/cpu/job/cpu.cfs_period_us': '100000',
                '/cpu/cpu.cfs_quota_us': '-1',
                '/cpu/cpu.cfs_period_us': '100000',
            })
            return f

        cases = [('moved leaf', moved), ('replaced mount root', replaced_root),
                 ('new ambiguity', ambiguous),
                 ('unreadable second snapshot', {
                     '/proc/self/cgroup': PermissionError(),
                     '/proc/self/mountinfo': original_mounts})]
        for label, second in cases:
            with self.subTest(case=label):
                inventory = hardware.probe(source(second))
                self.assertEqual(inventory['memory']['cgroup_status'], 'unknown')
                self.assertIsNone(inventory['memory']['visible_cgroup_limit_bytes'])
                self.assertIsNone(inventory['memory']['visible_cgroup_headroom_bytes'])
                self.assertIsNone(inventory['memory']['effective_available_bytes'])
                # CPU mapping and ordinary memory observations are independent.
                self.assertEqual(inventory['cpu']['visible_quota_cores'], [2, 1])
                self.assertEqual(inventory['cpu']['cgroup_status'], 'visible_only')
                self.assertEqual(inventory['memory']['total_bytes'], 8388608)
                self.assertEqual(inventory['memory']['available_bytes'], 4194304)
                self.assertIsNone(hardware.validate_inventory(inventory))

    def test_stable_v1_and_v2_mappings_keep_visible_limits_non_effective(self):
        v1_membership = '5:memory:/tenant/job\n4:cpu,cpuacct:/tenant/job\n'
        v1_mounts = (
            '1 0 0:1 /tenant /mem rw - cgroup cgroup rw,memory\n'
            '2 0 0:2 /tenant /cpu rw - cgroup cgroup rw,cpu,cpuacct\n')
        v1 = ScriptedCgroupSnapshots([
            {'/proc/self/cgroup': v1_membership, '/proc/self/mountinfo': v1_mounts},
            {'/proc/self/cgroup': v1_membership, '/proc/self/mountinfo': v1_mounts}])
        v1.files.update({
            '/mem/job/memory.limit_in_bytes': '3000000',
            '/mem/job/memory.usage_in_bytes': '1000000',
            '/mem/memory.limit_in_bytes': '2500000',
            '/mem/memory.usage_in_bytes': '1500000',
            '/cpu/job/cpu.cfs_quota_us': '200000',
            '/cpu/job/cpu.cfs_period_us': '100000',
            '/cpu/cpu.cfs_quota_us': '-1', '/cpu/cpu.cfs_period_us': '100000'})

        v2_membership = '0::/tenant/job\n'
        v2_mounts = '1 0 0:1 / /cg rw - cgroup2 cgroup rw\n'
        v2 = ScriptedCgroupSnapshots([
            {'/proc/self/cgroup': v2_membership, '/proc/self/mountinfo': v2_mounts},
            {'/proc/self/cgroup': v2_membership, '/proc/self/mountinfo': v2_mounts}])
        v2.files.update({
            '/cg/tenant/job/memory.max': '3000000',
            '/cg/tenant/job/memory.current': '1000000',
            '/cg/tenant/memory.max': '2500000',
            '/cg/tenant/memory.current': '1500000',
            '/cg/tenant/job/cpu.max': '200000 100000',
            '/cg/tenant/cpu.max': '150000 100000'})

        for version, f in ((1, v1), (2, v2)):
            with self.subTest(version=version):
                inventory = hardware.probe(f)
                self.assertEqual(inventory['memory']['visible_cgroup_limit_bytes'], 2500000)
                self.assertEqual(inventory['memory']['visible_cgroup_headroom_bytes'], 1000000)
                self.assertIsNone(inventory['memory']['effective_available_bytes'])
                self.assertEqual(inventory['memory']['cgroup_status'], 'visible_only')
                expected_cpu = [2, 1] if version == 1 else [3, 2]
                self.assertEqual(inventory['cpu']['visible_quota_cores'], expected_cpu)
                self.assertIsNone(inventory['cpu']['quota_cores'])
                self.assertEqual(inventory['cpu']['cgroup_status'], 'visible_only')
                self.assertIsNone(hardware.validate_inventory(inventory))

    def test_v1_membership_requires_positive_decimal_id_and_unambiguous_controllers(self):
        invalid_memberships = {
            'nonnumeric hierarchy id': 'bad:memory:/tenant/job\n',
            'signed hierarchy id': '+5:memory:/tenant/job\n',
            'zero hierarchy with controllers': '0:memory:/tenant/job\n',
            'empty controller token': '5:memory,:/tenant/job\n',
            'repeated controller token': '5:memory,memory:/tenant/job\n',
        }
        for label, membership in invalid_memberships.items():
            with self.subTest(case=label):
                f = Fake()
                f.files['/proc/self/cgroup'] = membership + '4:cpu,cpuacct:/tenant/job\n'
                f.files['/proc/self/mountinfo'] = (
                    '1 0 0:1 /tenant /legacy rw - cgroup cgroup rw,memory\n'
                    '2 0 0:2 /tenant /cpu rw - cgroup cgroup rw,cpu,cpuacct\n')
                f.files.update({
                    '/legacy/job/memory.limit_in_bytes': '3000000',
                    '/legacy/job/memory.usage_in_bytes': '1000000',
                    '/legacy/memory.limit_in_bytes': '2500000',
                    '/legacy/memory.usage_in_bytes': '1500000',
                    '/cpu/job/cpu.cfs_quota_us': '200000',
                    '/cpu/job/cpu.cfs_period_us': '100000',
                    '/cpu/cpu.cfs_quota_us': '-1',
                    '/cpu/cpu.cfs_period_us': '100000',
                })
                inventory = hardware.probe(f)
                self.assertEqual(inventory['memory']['cgroup_status'], 'unknown')
                self.assertIsNone(inventory['memory']['visible_cgroup_limit_bytes'])
                self.assertIsNone(inventory['memory']['visible_cgroup_headroom_bytes'])
                self.assertEqual(inventory['memory']['total_bytes'], 8388608)
                self.assertEqual(inventory['cpu']['logical_count'], 8)
                self.assertEqual(inventory['cpu']['visible_quota_cores'], [2, 1])
                self.assertFalse(any(path.startswith('/legacy/') and
                                     ('memory.limit_in_bytes' in path or
                                      'memory.usage_in_bytes' in path)
                                     for path in f.reads))
                self.assertIsNone(hardware.validate_inventory(inventory))

    def test_v1_positive_named_hierarchy_and_combined_controller_list(self):
        f = Fake()
        f.files['/proc/self/cgroup'] = (
            '12:memory:/tenant/job\n7:cpu,cpuacct:/tenant/job\n')
        f.files['/proc/self/mountinfo'] = (
            '1 0 0:1 /tenant /mem rw - cgroup cgroup rw,memory\n'
            '2 0 0:2 /tenant /cpu rw - cgroup cgroup rw,cpu,cpuacct\n')
        f.files.update({
            '/mem/job/memory.limit_in_bytes': '4000000',
            '/mem/job/memory.usage_in_bytes': '1000000',
            '/mem/memory.limit_in_bytes': '2500000',
            '/mem/memory.usage_in_bytes': '1500000',
            '/cpu/job/cpu.cfs_quota_us': '200000',
            '/cpu/job/cpu.cfs_period_us': '100000',
            '/cpu/cpu.cfs_quota_us': '-1',
            '/cpu/cpu.cfs_period_us': '100000',
        })
        inventory = hardware.probe(f)
        self.assertEqual(inventory['memory']['visible_cgroup_limit_bytes'], 2500000)
        self.assertEqual(inventory['cpu']['visible_quota_cores'], [2, 1])
        self.assertEqual(inventory['memory']['cgroup_status'], 'visible_only')
        self.assertEqual(inventory['cpu']['cgroup_status'], 'visible_only')
        self.assertIsNone(hardware.validate_inventory(inventory))

    def test_namespace_root_cannot_attest_effective_limits(self):
        f = Fake()
        f.files['/proc/self/cgroup'] = '0::/\n'
        f.files.update({'/cg/memory.max': '3000000', '/cg/cpu.max': '300000 100000'})
        data = hardware.probe(f)
        self.assertEqual(data['memory']['visible_cgroup_headroom_bytes'], 1000000)
        self.assertEqual(data['cpu']['visible_quota_cores'], [3, 1])
        self.assertIsNone(data['cpu']['quota_cores'])
        self.assertIsNone(data['memory']['effective_available_bytes'])

    def test_unlimited_and_escaped_mount(self):
        f = Fake()
        f.files['/proc/self/cgroup'] = '0::/tenant\n'
        f.files['/proc/self/mountinfo'] = r'1 0 0:1 / /cg\040space rw - cgroup2 cgroup rw' + '\n'
        f.files.update({'/cg space/tenant/memory.max': 'max', '/cg space/tenant/memory.current': '2',
                        '/cg space/memory.max': 'max', '/cg space/memory.current': '3',
                        '/cg space/tenant/cpu.max': 'max 100000', '/cg space/cpu.max': 'max 100000'})
        r = hardware.probe(f)
        self.assertEqual(r['memory']['cgroup_status'], 'visible_only')
        self.assertIsNone(r['memory']['visible_cgroup_limit_bytes'])
        self.assertIsNone(r['memory']['effective_available_bytes'])
        self.assertIsNone(r['cpu']['visible_quota_cores'])
        self.assertEqual(r['cpu']['cgroup_status'], 'visible_only')

    def _mount_source(self, unified, root, mount, member_root, location):
        f = Fake()
        membership = '0::' if unified else '5:cpu,memory:'
        filesystem = 'cgroup2 cgroup rw' if unified else 'cgroup cgroup rw,cpu,memory'
        f.files['/proc/self/cgroup'] = f'{membership}{member_root}/job\n'
        f.files['/proc/self/mountinfo'] = f'1 0 0:1 {root} {mount} rw - {filesystem}\n'
        for path, limit, used, quota in [(location, '2500000', '1500000', '150000'),
                                         (location + '/job', '4000000', '1000000', '200000')]:
            if unified:
                f.files[path + '/memory.max'] = limit
                f.files[path + '/memory.current'] = used
                f.files[path + '/cpu.max'] = quota + ' 100000'
            else:
                f.files[path + '/memory.limit_in_bytes'] = limit
                f.files[path + '/memory.usage_in_bytes'] = used
                f.files[path + '/cpu.cfs_quota_us'] = quota
                f.files[path + '/cpu.cfs_period_us'] = '100000'
        return f

    def test_invalid_mount_escapes_prevent_controller_reads(self):
        # Populate the tree a permissive octal decoder or literal fallback
        # would select, including valid limits at both the leaf and parent.
        cases = [(r'\057team', '/team'), (r'\141', 'a'), (r'\777', '\u01ff'),
                 (r'\08x', r'\08x'), (r'\04', r'\04'), ('\\', '\\')]
        for unified in (False, True):
            for escape, decoded in cases:
                for field in ('root', 'mount'):
                    with self.subTest(unified=unified, field=field, escape=escape):
                        if field == 'root':
                            f = self._mount_source(unified, '/tenant' + escape, '/limits',
                                                   '/tenant' + decoded, '/limits')
                        else:
                            f = self._mount_source(unified, '/tenant', '/limits' + escape,
                                                   '/tenant', '/limits' + decoded)
                        result = self._probe_synthetic_inventory(f)
                        self.assertFalse(any(p.startswith('/limits') for p in f.reads), f.reads)
                        self.assertEqual(result['cpu']['cgroup_status'], 'unknown')
                        self.assertIsNone(result['cpu']['visible_quota_cores'])
                        self.assertEqual(result['memory']['cgroup_status'], 'unknown')
                        self.assertIsNone(result['memory']['visible_cgroup_limit_bytes'])
                        self.assertIsNone(result['memory']['visible_cgroup_headroom_bytes'])
                        self.assertEqual(result['cpu']['logical_count'], 8)
                        self.assertEqual(result['memory']['available_bytes'], 4194304)

    def test_mount_escapes_decode_once_and_keep_visible_ancestor_limits(self):
        for unified in (False, True):
            with self.subTest(unified=unified):
                # Membership is literal. Only mountinfo uses path escapes.
                location = '/limits here\tline\n' + r'\040'
                f = self._mount_source(unified, r'/tenant\040name\134057',
                                       r'/limits\040here\011line\012\134040',
                                       r'/tenant name\057', location)
                result = self._probe_synthetic_inventory(f)
                self.assertEqual(result['cpu']['visible_quota_cores'], [3, 2])
                self.assertEqual(result['memory']['visible_cgroup_limit_bytes'], 2500000)
                self.assertEqual(result['memory']['visible_cgroup_headroom_bytes'], 1000000)
                self.assertEqual({p for p in f.reads if p.startswith('/limits')},
                                 {p for p in f.files if p.startswith(location + '/')})

    def test_invalid_v1_mount_does_not_discard_other_controller(self):
        f = self._mount_source(False, '/tenant', '/limits', '/tenant', '/limits')
        f.files['/proc/self/cgroup'] = '5:cpu:/tenant/job\n6:memory:/tenant/job\n'
        f.files['/proc/self/mountinfo'] = (
            '1 0 0:1 /tenant /limits rw - cgroup cgroup rw,cpu\n'
            '2 0 0:2 /tenant /lim\\151ts rw - cgroup cgroup rw,memory\n')
        result = self._probe_synthetic_inventory(f)
        self.assertEqual(result['cpu']['visible_quota_cores'], [3, 2])
        self.assertEqual(result['memory']['cgroup_status'], 'unknown')
        self.assertFalse(any('/memory.' in p for p in f.reads))

    def test_v2_root_and_undelegated_child(self):
        f = Fake()
        f.files.update({'/cg/cgroup.controllers': 'cpu memory',
                        '/cg/cpu.max': FileNotFoundError(), '/cg/memory.max': FileNotFoundError(),
                        '/cg/tenant/job/cpu.max': FileNotFoundError(),
                        '/cg/tenant/cgroup.subtree_control': 'memory'})
        r = hardware.probe(f)
        self.assertEqual(r['cpu']['cgroup_status'], 'visible_only')
        self.assertEqual(r['cpu']['visible_quota_cores'], [3, 2])
        self.assertEqual(r['memory']['cgroup_status'], 'visible_only')
        self.assertEqual(r['memory']['visible_cgroup_headroom_bytes'], 1000000)

    def test_v2_missing_requires_positive_evidence(self):
        for key, content in [('/cg/cgroup.controllers', 'memory'),
                             ('/cg/cgroup.controllers', PermissionError()),
                             ('/cg/tenant/cgroup.subtree_control', 'cpu memory'),
                             ('/cg/tenant/cgroup.subtree_control', PermissionError()),
                             ('/cg/tenant/cgroup.subtree_control', '???')]:
            f = Fake()
            f.files.update({'/cg/cgroup.controllers': 'cpu memory',
                            '/cg/tenant/cgroup.subtree_control': 'memory',
                            '/cg/tenant/job/cpu.max': FileNotFoundError()})
            f.files[key] = content
            self.assertEqual(hardware.probe(f)['cpu']['cgroup_status'], 'unknown')
        f = Fake(); f.files['/proc/self/mountinfo'] = '1 0 0:1 /tenant /cg rw - cgroup2 cgroup rw\n'
        f.files['/cg/cgroup.controllers'] = 'cpu memory'; f.files['/cg/cpu.max'] = FileNotFoundError()
        f.files['/cg/job/cpu.max'] = '100000 100000'
        self.assertEqual(hardware.probe(f)['cpu']['cgroup_status'], 'unknown')
        f = Fake(); f.files['/cg/memory.max'] = PermissionError()
        f.files['/cg/cgroup.controllers'] = 'cpu memory'
        self.assertEqual(hardware.probe(f)['memory']['cgroup_status'], 'unknown')
        f = Fake(); f.files['/cg/tenant/job/memory.current'] = FileNotFoundError()
        f.files['/cg/cgroup.controllers'] = 'cpu memory'
        self.assertEqual(hardware.probe(f)['memory']['cgroup_status'], 'unknown')

    def test_unknown_on_missing_malformed_or_inaccessible(self):
        for key, value in [('/cg/tenant/memory.max', 'bogus'), ('/cg/memory.current', PermissionError()),
                           ('/proc/self/mountinfo', 'bad'), ('/cg/tenant/cpu.max', '1 0')]:
            f = Fake(); f.files[key] = value
            result = hardware.probe(f)
            if 'cpu.max' in key:
                self.assertEqual(result['cpu']['cgroup_status'], 'unknown')
            else:
                self.assertEqual(result['memory']['cgroup_status'], 'unknown')
                self.assertIsNone(result['memory']['effective_available_bytes'])
        f = Fake(); f.files['/proc/meminfo'] = 'MemTotal: 10 kB\nMemAvailable: 11 kB\n'
        self.assertIsNone(hardware.probe(f)['memory']['total_bytes'])

    def test_meminfo_is_bounded_and_accepts_exact_read_ceiling(self):
        prefix = b'MemTotal: 8192 kB\nMemAvailable: 4096 kB\n'
        # Unknown keys are permitted, so pad a valid document to the precise
        # maximum without changing either required observation.
        padding = b'Other: ' + b'x' * (hardware._MAX_READ - len(prefix) - len(b'Other: \n')) + b'\n'
        raw = prefix + padding
        self.assertEqual(len(raw), hardware._MAX_READ)
        with patch('builtins.open', return_value=io.BytesIO(raw)):
            self.assertEqual(hardware._meminfo(hardware.Source()), (8388608, 4194304))
        with patch('builtins.open', return_value=io.BytesIO(raw + b'\n')):
            with self.assertRaises(ValueError):
                hardware._meminfo(hardware.Source())

    def test_meminfo_rejects_invalid_or_incomplete_required_observations(self):
        invalid = {
            'invalid ascii': b'MemTotal: 8192 kB\nMemAvailable: \xff kB\n',
            'duplicate total': b'MemTotal: 8192 kB\nMemTotal: 8192 kB\nMemAvailable: 4096 kB\n',
            'duplicate available': b'MemTotal: 8192 kB\nMemAvailable: 4096 kB\nMemAvailable: 2048 kB\n',
            'missing available': b'MemTotal: 8192 kB\n',
            'missing total': b'MemAvailable: 4096 kB\n',
            'wrong unit': b'MemTotal: 8192 MB\nMemAvailable: 4096 kB\n',
            'wrong available unit': b'MemTotal: 8192 kB\nMemAvailable: 4096 bytes\n',
            'malformed total': b'MemTotal: 8_192 kB\nMemAvailable: 4096 kB\n',
            'malformed available': b'MemTotal: 8192 kB\nMemAvailable: 4.096 kB\n',
            'zero total': b'MemTotal: 0 kB\nMemAvailable: 0 kB\n',
            'available exceeds total': b'MemTotal: 1 kB\nMemAvailable: 2 kB\n',
        }
        for label, raw in invalid.items():
            with self.subTest(case=label):
                with patch('builtins.open', return_value=io.BytesIO(raw)):
                    with self.assertRaises((KeyError, ValueError, UnicodeDecodeError)):
                        hardware._meminfo(hardware.Source())

    def test_meminfo_reordered_unknown_keys_and_zero_available(self):
        f = Fake()
        f.files['/proc/meminfo'] = (
            'UnrelatedCounter: 12 pages\n'
            'MemAvailable: 0 kB\n'
            'AnotherKey: anything at all\n'
            'MemTotal: 8192 kB\n')
        inventory = hardware.probe(f)
        self.assertEqual(inventory['memory']['total_bytes'], 8388608)
        self.assertEqual(inventory['memory']['available_bytes'], 0)
        self.assertEqual(inventory['memory']['visible_cgroup_limit_bytes'], 2500000)
        self.assertEqual(inventory['memory']['visible_cgroup_headroom_bytes'], 1000000)
        self.assertEqual(inventory['cpu']['logical_count'], 8)
        self.assertEqual(inventory['cpu']['visible_quota_cores'], [3, 2])
        self.assertIsNone(inventory['memory']['effective_available_bytes'])
        self.assertIsNone(hardware.validate_inventory(inventory))

    def test_meminfo_parse_error_discards_both_totals_but_keeps_other_facts(self):
        f = Fake()
        # The first required field parses, then a duplicate makes the source
        # invalid. Neither partial value may escape into the inventory.
        f.files['/proc/meminfo'] = (
            'MemTotal: 8192 kB\nMemTotal: 4096 kB\nMemAvailable: 1024 kB\n')
        inventory = hardware.probe(f)
        self.assertIsNone(inventory['memory']['total_bytes'])
        self.assertIsNone(inventory['memory']['available_bytes'])
        self.assertEqual(inventory['memory']['visible_cgroup_limit_bytes'], 2500000)
        self.assertEqual(inventory['memory']['visible_cgroup_headroom_bytes'], 1000000)
        self.assertEqual(inventory['memory']['cgroup_status'], 'visible_only')
        self.assertEqual(inventory['cpu']['logical_count'], 8)
        self.assertEqual(inventory['cpu']['visible_quota_cores'], [3, 2])
        self.assertIsNone(inventory['memory']['effective_available_bytes'])
        self.assertIsNone(hardware.validate_inventory(inventory))

    def test_memory_total_changes_identity_but_availability_does_not(self):
        baseline = hardware.probe(Fake())
        changed_availability = copy.deepcopy(baseline)
        changed_availability['memory']['available_bytes'] = 1234
        self.assertIsNone(hardware.validate_inventory(changed_availability))
        self.assertEqual(hardware.identity(baseline), hardware.identity(changed_availability))

        changed_total = copy.deepcopy(baseline)
        changed_total['memory']['total_bytes'] += 1024
        self.assertIsNone(hardware.validate_inventory(changed_total))
        self.assertNotEqual(hardware.identity(baseline), hardware.identity(changed_total))

    def test_no_linux_reads_on_other_os(self):
        f = Fake(); f.os = 'darwin'
        r = hardware.probe(f)
        self.assertFalse(r['platform']['supported']); self.assertEqual(f.reads, [])
        self.assertEqual(r['cpu']['logical_count'], 8); self.assertEqual(r['memory']['total_bytes'], 999999)
        self.assertEqual(r['gpu']['backend_status'], 'not_checked')

    def test_cpu_features_intersect_allowed_cpus_and_unknown_on_missing(self):
        f = Fake()
        f.files['/proc/cpuinfo'] = '\n\n'.join(
            'processor : %d\nflags : sse4_2 avx2 %s' % (n, 'avx512f' if n != 2 else '')
            for n in range(4))
        self.assertEqual(hardware.probe(f)['cpu']['features'], ['avx2', 'sse4_2'])
        f.files['/proc/cpuinfo'] = 'processor: 0\nflags: avx2\n'
        self.assertIsNone(hardware.probe(f)['cpu']['features'])
        f.files['/proc/cpuinfo'] = '\n\n'.join('processor: %d\nFeatures: neon asimd' % n for n in range(4))
        self.assertEqual(hardware.probe(f)['cpu']['features'], ['asimd', 'neon'])

    def test_cpu_feature_snapshot_rejects_changed_or_unavailable_affinity(self):
        class AffinitySource(Fake):
            def __init__(self, before, after, cpuinfo, arch='x86_64', fail_second=False):
                super().__init__()
                self.current = list(before)
                self.after = after
                self.calls = 0
                self.arch = arch
                self.fail_second = fail_second
                self.files['/proc/cpuinfo'] = cpuinfo

            def architecture(self): return self.arch

            def affinity(self):
                self.calls += 1
                if self.calls == 1:
                    return self.current
                if self.fail_second:
                    raise OSError('affinity unavailable')
                if self.after == 'invalid':
                    return [0, True]
                if isinstance(self.after, list):
                    # The same object is returned again after being mutated by
                    # the cpuinfo read. A saved reference would miss the change.
                    self.current[:] = self.after
                    return self.current
                return self.after

            def read(self, path):
                value = super().read(path)
                if path == '/proc/cpuinfo' and isinstance(self.after, list):
                    self.current[:] = self.after
                return value

        x86 = ('processor: 0\nflags: avx2 sse4_2\n\n'
               'processor: 1\nflags: avx2 sse4_2\n\n'
               'processor: 2\nflags: sse4_2\n\n'
               'processor: 3\nflags: sse4_2')
        arm = ('processor: 0\nFeatures: neon asimd\n\n'
               'processor: 1\nFeatures: neon asimd\n\n'
               'processor: 2\nFeatures: asimd\n\n'
               'processor: 3\nFeatures: asimd')

        for arch, cpuinfo, stale in (
                ('x86_64', x86, ['avx2', 'sse4_2']),
                ('aarch64', arm, ['asimd', 'neon'])):
            with self.subTest(arch=arch, case='same count substitution'):
                source = AffinitySource([0, 1], [2, 3], cpuinfo, arch)
                inventory = hardware.probe(source)
                self.assertIsNone(inventory['cpu']['affinity_count'])
                self.assertIsNone(inventory['cpu']['features'])
                self.assertIsNone(hardware.validate_inventory(inventory))
                self.assertEqual(inventory['memory']['total_bytes'], 8388608)
                self.assertEqual(inventory['cpu']['logical_count'], 8)

                stable_unknown = AffinitySource([0, 1], [0, 1], cpuinfo, arch)
                stable_unknown.files['/proc/cpuinfo'] = PermissionError()
                unknown = hardware.probe(stable_unknown)
                self.assertIsNone(unknown['cpu']['features'])
                self.assertEqual(unknown['cpu']['affinity_count'], 2)
                self.assertNotEqual(hardware.identity(inventory), hardware.identity(
                    hardware.probe(AffinitySource([0, 1], [0, 1], cpuinfo, arch))))
                self.assertEqual(stale, hardware.probe(
                    AffinitySource([0, 1], [0, 1], cpuinfo, arch))['cpu']['features'])

        # A shared mutable list must be copied on the first observation, before
        # cpuinfo can change it in place.
        mutated = AffinitySource([0, 1], [2, 3], x86)
        original_list = mutated.current
        mutated.affinity = lambda: original_list
        inventory = hardware.probe(mutated)
        self.assertIsNone(inventory['cpu']['affinity_count'])
        self.assertIsNone(inventory['cpu']['features'])
        self.assertIsNone(hardware.validate_inventory(inventory))

        for label, after, fail_second in (
                ('unavailable', [0, 1], True), ('invalid', 'invalid', False)):
            with self.subTest(case=label):
                source = AffinitySource([0, 1], after, x86, fail_second=fail_second)
                inventory = hardware.probe(source)
                self.assertIsNone(inventory['cpu']['affinity_count'])
                self.assertIsNone(inventory['cpu']['features'])
                self.assertIsNone(hardware.validate_inventory(inventory))
                self.assertEqual(inventory['memory']['available_bytes'], 4194304)

        # Membership is compared as a set: a harmless order change remains a
        # stable observation and keeps its feature intersection.
        reordered = AffinitySource([0, 1], [1, 0], x86)
        inventory = hardware.probe(reordered)
        self.assertEqual(inventory['cpu']['affinity_count'], 2)
        self.assertEqual(inventory['cpu']['features'], ['avx2', 'sse4_2'])
        self.assertIsNone(hardware.validate_inventory(inventory))

    def test_cpu_affinity_snapshots_enforce_wire_bounds(self):
        for affinity in ([hardware._MAX_INT + 1], [0, hardware._MAX_INT + 1]):
            with self.subTest(affinity=affinity):
                source = Fake()
                source.affinity = lambda affinity=affinity: affinity
                inventory = hardware.probe(source)
                self.assertIsNone(inventory['cpu']['affinity_count'])
                self.assertIsNone(inventory['cpu']['features'])
                self.assertIsNone(hardware.validate_inventory(inventory))

        source = Fake()
        observations = iter(([0], [hardware._MAX_INT + 1]))
        source.affinity = lambda: next(observations)
        inventory = hardware.probe(source)
        self.assertIsNone(inventory['cpu']['affinity_count'])
        self.assertIsNone(inventory['cpu']['features'])
        self.assertIsNone(hardware.validate_inventory(inventory))

    def test_cpu_features_require_unambiguous_complete_allowed_records(self):
        f = Fake()
        f.affinity = lambda: [2, 7]
        rows = {
            0: 'processor: 0\nflags: avx512f',
            2: 'processor: 2\nflags: sse4_2 avx2 outside_flag',
            5: 'processor: 5\nflags: neon',
            7: 'processor: 7\nflags: avx2 sse4_2',
        }
        f.files['/proc/cpuinfo'] = '\n\n'.join(rows[n] for n in (7, 0, 5, 2))
        inventory = hardware.probe(f)
        self.assertEqual(inventory['cpu']['affinity_count'], 2)
        self.assertEqual(inventory['cpu']['features'], ['avx2', 'sse4_2'])
        self.assertIsNone(hardware.validate_inventory(inventory))

        # Record order is immaterial to both the sorted intersection and its
        # stable inventory identity. Features on CPUs outside affinity do not
        # enter the intersection.
        reordered = Fake()
        reordered.affinity = lambda: [2, 7]
        reordered.files['/proc/cpuinfo'] = '\n\n'.join(rows[n] for n in (2, 5, 7, 0))
        reordered_inventory = hardware.probe(reordered)
        self.assertEqual(reordered_inventory['cpu']['features'], ['avx2', 'sse4_2'])
        self.assertIsNone(hardware.validate_inventory(reordered_inventory))
        self.assertEqual(hardware.identity(inventory), hardware.identity(reordered_inventory))

        # Fully observed records with no shared recognized feature establish
        # an empty intersection; this differs from unavailable evidence.
        f.files['/proc/cpuinfo'] = (
            'processor: 2\nflags: avx512f\n\n'
            'processor: 7\nflags: neon')
        empty_inventory = hardware.probe(f)
        self.assertEqual(empty_inventory['cpu']['features'], [])
        self.assertIsNone(hardware.validate_inventory(empty_inventory))
        f.files.pop('/proc/cpuinfo')
        unknown_inventory = hardware.probe(f)
        self.assertIsNone(unknown_inventory['cpu']['features'])
        self.assertIsNone(hardware.validate_inventory(unknown_inventory))

    def test_ambiguous_cpu_feature_evidence_is_discarded_without_losing_other_inventory(self):
        f = Fake()
        f.affinity = lambda: [2, 7]
        ambiguous_cpuinfo = [
            # A repeated processor identifier makes the mapping ambiguous.
            'processor: 2\nflags: avx2\n\nprocessor: 2\nflags: avx2\n\n'
            'processor: 7\nflags: avx2',
            # Repeated feature keys are not merged into evidence.
            'processor: 2\nflags: avx2\nflags: sse4_2\n\n'
            'processor: 7\nflags: avx2',
            'processor: 2\nFeatures: neon\nFeatures: asimd\n\n'
            'processor: 7\nFeatures: neon',
            # A record cannot claim both Linux spellings at once.
            'processor: 2\nflags: avx2\nFeatures: neon\n\n'
            'processor: 7\nflags: avx2',
            # Missing an allowed processor prevents a complete intersection.
            'processor: 2\nflags: avx2\n\nprocessor: 5\nflags: avx2',
            # Processor identifiers must be valid nonnegative integers.
            'processor: 2\nflags: avx2\n\nprocessor: nope\nflags: avx2\n\n'
            'processor: 7\nflags: avx2',
        ]

        for raw in ambiguous_cpuinfo:
            with self.subTest(cpuinfo=raw):
                f.files['/proc/cpuinfo'] = raw
                inventory = hardware.probe(f)
                self.assertIsNone(inventory['cpu']['features'])
                self.assertEqual(inventory['cpu']['affinity_count'], 2)
                self.assertEqual(inventory['memory']['total_bytes'], 8388608)
                self.assertEqual(inventory['memory']['available_bytes'], 4194304)
                self.assertEqual(inventory['memory']['visible_cgroup_limit_bytes'], 2500000)
                self.assertEqual(inventory['memory']['visible_cgroup_headroom_bytes'], 1000000)
                self.assertIsNone(inventory['memory']['effective_available_bytes'])
                self.assertIsNone(hardware.validate_inventory(inventory))

    def test_large_cpuinfo_uses_bounded_reader_and_requires_complete_records(self):
        class BoundedFake(Fake):
            def affinity(self): return list(range(64))
            def read(self, path):
                if path == '/proc/cpuinfo':
                    return hardware.Source.read(self, path)
                return super().read(path)

        def features(raw):
            with patch('builtins.open', return_value=io.BytesIO(raw)):
                return hardware.probe(BoundedFake())['cpu']['features']

        rows = [f'processor: {n}\nmodel name: {"x" * 1200}\n'
                f'flags: sse4_2 {"avx2" if n != 63 else ""}\n' for n in range(64)]
        raw = '\n'.join(rows).encode('ascii')
        self.assertGreater(len(raw), hardware._MAX_READ)
        self.assertEqual(features(raw), ['sse4_2'])
        self.assertIsNone(features(raw[:-1]))
        self.assertIsNone(features(raw.replace(b'processor: 63', b'processor: invalid')))
        with patch.object(hardware, '_MAX_CPUINFO_READ', len(raw)):
            self.assertEqual(features(raw), ['sse4_2'])
            self.assertIsNone(features(raw + b'\n'))
        with patch('builtins.open', return_value=io.BytesIO(b'x' * (hardware._MAX_READ + 1))):
            with self.assertRaises(ValueError):
                hardware.Source().read('/proc/meminfo')

    def test_gpu_vendor_counts_and_no_readiness(self):
        f = Fake()
        f.dirs['/sys/bus/pci/devices'] = ['one', 'two', 'three', 'nonvideo']
        for key, vendor in [('one', '0x10de'), ('two', '0x1002'), ('three', '0x8086'), ('nonvideo', '0xffff')]:
            root = '/sys/bus/pci/devices/' + key
            f.files[root + '/vendor'] = vendor
            f.files[root + '/class'] = '0x020000' if key == 'nonvideo' else '0x030000'
        f.dirs['/sys/class/drm'] = ['card0', 'card0-DP-1']
        f.files['/sys/class/drm/card0/device/vendor'] = '0x8086'
        r = hardware.probe(f)
        self.assertEqual(r['gpu']['pci']['counts'], {'nvidia': 1, 'amd': 1, 'intel': 1, 'other': 0})
        self.assertEqual(r['gpu']['drm']['counts']['intel'], 1)
        self.assertEqual(r['gpu']['backend_status'], 'not_checked')
        f.files['/sys/bus/pci/devices/two/vendor'] = PermissionError()
        self.assertEqual(hardware.probe(f)['gpu']['pci'], {'status': 'unknown', 'counts': None})

    def test_gpu_duplicate_entries_are_ambiguous_per_bus(self):
        def pci_device(f, name, vendor, cls='0x030000'):
            root = '/sys/bus/pci/devices/' + name
            f.files[root + '/class'] = cls
            f.files[root + '/vendor'] = vendor

        def drm_card(f, name, vendor):
            f.files['/sys/class/drm/' + name + '/device/vendor'] = vendor

        # A nonadjacent repeated PCI display name makes PCI unknown. The
        # independently observed DRM card remains available.
        f = Fake()
        f.dirs['/sys/bus/pci/devices'] = ['gpu0', 'audio0', 'gpu1', 'gpu0']
        pci_device(f, 'gpu0', '0x10de')
        pci_device(f, 'gpu1', '0x10de')
        pci_device(f, 'audio0', '0x8086', '0x040300')
        f.dirs['/sys/class/drm'] = ['card0', 'card0-DP-1']
        drm_card(f, 'card0', '0x8086')
        result = hardware.probe(f)
        self.assertIsNone(hardware.validate_inventory(result))
        self.assertEqual(result['gpu']['pci'], {'status': 'unknown', 'counts': None})
        self.assertEqual(result['gpu']['drm']['counts']['intel'], 1)
        self.assertEqual(result['gpu']['backend_status'], 'not_checked')

        # DRM connector names are ignored for duplicate detection. Two distinct
        # same vendor PCI functions each count once, while PCI and DRM remain
        # separate, overlapping observations of available hardware.
        f = Fake()
        f.dirs['/sys/bus/pci/devices'] = ['gpu0', 'network0', 'gpu1']
        pci_device(f, 'gpu0', '0x8086')
        pci_device(f, 'network0', '0x10de', '0x020000')
        pci_device(f, 'gpu1', '0x8086')
        f.dirs['/sys/class/drm'] = ['card0', 'card0-HDMI-A-1', 'card1']
        drm_card(f, 'card0', '0x8086')
        drm_card(f, 'card1', '0x8086')
        result = hardware.probe(f)
        self.assertIsNone(hardware.validate_inventory(result))
        self.assertEqual(result['gpu']['pci']['counts']['intel'], 2)
        self.assertEqual(result['gpu']['drm']['counts']['intel'], 2)
        self.assertEqual(result['gpu']['backend_status'], 'not_checked')

        # Permuting listings does not change the stable capability identity.
        reordered = Fake()
        reordered.dirs['/sys/bus/pci/devices'] = ['gpu1', 'gpu0', 'network0']
        pci_device(reordered, 'gpu0', '0x8086')
        pci_device(reordered, 'network0', '0x10de', '0x020000')
        pci_device(reordered, 'gpu1', '0x8086')
        reordered.dirs['/sys/class/drm'] = ['card1', 'card0-HDMI-A-1', 'card0']
        drm_card(reordered, 'card0', '0x8086')
        drm_card(reordered, 'card1', '0x8086')
        reordered_result = hardware.probe(reordered)
        self.assertIsNone(hardware.validate_inventory(reordered_result))
        self.assertEqual(hardware.identity(result), hardware.identity(reordered_result))

        # A repeated DRM card name is ambiguous only for DRM; PCI stays intact.
        f.dirs['/sys/class/drm'] = ['card0', 'card1', 'card0']
        self.assertEqual(hardware.probe(f)['gpu']['pci']['counts']['intel'], 2)
        duplicate_drm = hardware.probe(f)
        self.assertIsNone(hardware.validate_inventory(duplicate_drm))
        self.assertEqual(duplicate_drm['gpu']['drm'], {'status': 'unknown', 'counts': None})

    def _probe_synthetic_inventory(self, source):
        result = hardware.probe(source)
        self.assertIsNone(hardware.validate_inventory(result))
        restored = json.loads(core.canonical(result))
        self.assertEqual(restored, result)
        self.assertIsNone(hardware.validate_inventory(restored))
        self.assertEqual(result['gpu']['backend_status'], 'not_checked')
        return result

    def _assert_partial_display_inventory(self, source, baseline):
        pci = '/sys/bus/pci/devices'
        drm = '/sys/class/drm'
        source.dirs[pci] = ['device0', 'audio', 'network', 'device1']
        source.dirs[drm] = ['card0', 'card0-HDMI-A-1', 'renderD128', 'card1', 'card12']
        source.files.update({
            pci + '/device0/class': '0x030000',
            pci + '/device0/vendor': '0x8086',
            pci + '/audio/class': '0x040300',
            pci + '/network/class': '0x020000',
            pci + '/device1/class': '0x030200',
            pci + '/device1/vendor': '0x1234',
            drm + '/card0/device/vendor': '0x8086',
            drm + '/card1/device/vendor': '0x1002',
            drm + '/card12/device/vendor': '0x1234',
        })
        complete_pci = {'status': 'observed',
                        'counts': {'nvidia': 0, 'amd': 0, 'intel': 1, 'other': 1}}
        complete_drm = {'status': 'observed',
                        'counts': {'nvidia': 0, 'amd': 1, 'intel': 1, 'other': 1}}
        unknown = {'status': 'unknown', 'counts': None}

        for path, value, expected_pci, expected_drm in (
                (None, None, complete_pci, complete_drm),
                (pci + '/device1/class', PermissionError(), unknown, complete_drm),
                (pci + '/device1/class', '0x03000g', unknown, complete_drm),
                (pci + '/device1/vendor', PermissionError(), unknown, complete_drm),
                (pci + '/device1/vendor', '0x123g', unknown, complete_drm),
                (drm + '/card12/device/vendor', PermissionError(), complete_pci, unknown),
                (drm + '/card12/device/vendor', '0x123g', complete_pci, unknown)):
            with self.subTest(path=path, value=value):
                case = copy.deepcopy(source)
                case.reads.clear()
                if path is not None:
                    case.files[path] = value
                result = self._probe_synthetic_inventory(case)
                self.assertEqual(result['gpu']['pci'], expected_pci)
                self.assertEqual(result['gpu']['drm'], expected_drm)
                for group in ('platform', 'cpu', 'memory'):
                    self.assertEqual(result[group], baseline[group])

                # Each fault follows a valid display on the same bus.
                if path is not None:
                    first = (pci + '/device0/vendor' if path.startswith(pci)
                             else drm + '/card0/device/vendor')
                    self.assertLess(case.reads.index(first), case.reads.index(path))
                for entry in ('audio', 'network'):
                    self.assertIn(f'{pci}/{entry}/class', case.reads)
                    self.assertNotIn(f'{pci}/{entry}/vendor', case.reads)
                for entry in ('card0-HDMI-A-1', 'renderD128'):
                    self.assertNotIn(f'{drm}/{entry}/device/vendor', case.reads)

    def test_synthetic_linux_cpu_and_visible_limits(self):
        f = Fake()
        f.files['/proc/cpuinfo'] = '\n\n'.join(
            f'processor: {n}\nflags: sse4_2 avx2' for n in range(4))

        result = self._probe_synthetic_inventory(f)

        self.assertEqual(result['platform'], {'os': 'linux', 'architecture': 'x86_64', 'supported': True})
        self.assertEqual(result['cpu']['features'], ['avx2', 'sse4_2'])
        self.assertEqual(result['cpu']['affinity_count'], 4)
        self.assertEqual(result['cpu']['visible_quota_cores'], [3, 2])
        self.assertIsNone(result['cpu']['quota_cores'])
        self.assertEqual(result['memory']['total_bytes'], 8388608)
        self.assertEqual(result['memory']['available_bytes'], 4194304)
        self.assertEqual(result['memory']['visible_cgroup_limit_bytes'], 2500000)
        self.assertEqual(result['memory']['visible_cgroup_headroom_bytes'], 1000000)
        self.assertIsNone(result['memory']['effective_available_bytes'])
        self._assert_partial_display_inventory(f, result)

    def test_synthetic_arm_inventory_overlaps_pci_drm_and_lacks_evidence(self):
        f = Fake()
        f.architecture = lambda: 'aarch64'
        f.dirs['/sys/bus/pci/devices'] = ['device0']
        f.dirs['/sys/class/drm'] = ['card0', 'card0-HDMI-A-1']
        f.files.update({
            '/sys/bus/pci/devices/device0/class': '0x030000',
            '/sys/bus/pci/devices/device0/vendor': '0x8086',
            '/sys/class/drm/card0/device/vendor': '0x8086',
            '/cg/tenant/job/memory.current': PermissionError(),
        })
        # No proc memory or cpuinfo record is supplied; the inventory cannot
        # establish memory availability or CPU instruction features.
        del f.files['/proc/meminfo']

        result = self._probe_synthetic_inventory(f)

        self.assertEqual(result['platform']['architecture'], 'aarch64')
        self.assertEqual(result['cpu']['affinity_count'], 4)
        self.assertEqual(result['cpu']['visible_quota_cores'], [3, 2])
        self.assertIsNone(result['cpu']['features'])
        self.assertEqual(result['memory']['address_limit_bytes'], 6000000)
        self.assertIsNone(result['memory']['total_bytes'])
        self.assertIsNone(result['memory']['available_bytes'])
        self.assertIsNone(result['memory']['visible_cgroup_limit_bytes'])
        self.assertIsNone(result['memory']['visible_cgroup_headroom_bytes'])
        self.assertIsNone(result['memory']['effective_available_bytes'])
        self.assertEqual(result['gpu']['pci'], {
            'status': 'observed', 'counts': {'nvidia': 0, 'amd': 0, 'intel': 1, 'other': 0}})
        self.assertEqual(result['gpu']['drm'], {
            'status': 'observed', 'counts': {'nvidia': 0, 'amd': 0, 'intel': 1, 'other': 0}})
        self.assertEqual(result['gpu']['pci']['counts']['intel'], result['gpu']['drm']['counts']['intel'])
        self.assertEqual(result['gpu']['backend_status'], 'not_checked')
        self.assertNotIn('placement', result['gpu'])
        self._assert_partial_display_inventory(f, result)

    def test_identity_excludes_live_observations_and_tracks_limits(self):
        a = hardware.probe(Fake()); b = copy.deepcopy(a)
        b['memory']['available_bytes'] = 100; b['memory']['effective_available_bytes'] = 1
        b['memory']['visible_cgroup_headroom_bytes'] = 2; b['cpu']['affinity_count'] = 1
        self.assertEqual(hardware.identity(a), hardware.identity(b))
        b['memory']['visible_cgroup_limit_bytes'] += 1
        self.assertNotEqual(hardware.identity(a), hardware.identity(b))
        b = copy.deepcopy(a); b['cpu']['visible_quota_cores'] = [1, 1]
        self.assertNotEqual(hardware.identity(a), hardware.identity(b))
        self.assertEqual(len(hardware.identity(a)), 64)

    def test_closed_validator_accepts_linux_and_portable_probe_inventories(self):
        linux = Fake()
        linux.files['/proc/cpuinfo'] = '\n\n'.join(
            f'processor: {n}\nflags: sse4_2 avx2' for n in range(4))
        portable = Fake(); portable.os = 'darwin'

        linux_inventory = hardware.probe(linux)
        portable_inventory = hardware.probe(portable)
        self.assertIsNone(hardware.validate_inventory(linux_inventory))
        self.assertIsNone(hardware.validate_inventory(portable_inventory))
        # These are the pre-validation identity digests. The validator must not
        # silently change the stable identity projection.
        self.assertEqual(hardware.identity(linux_inventory),
                         '96ed3c6b022fc95e72e6d5e4a1f163e27db9e792be3ae925841b0edecf89cf48')
        self.assertEqual(hardware.identity(portable_inventory),
                         '24401468dca5829b72e9e80f0004a5e6a7783cc625f2a15bdf20bfe608653679')

    def test_portable_validator_requires_linux_only_memory_evidence_to_stay_null(self):
        for os_name in ('darwin', 'unknown-os'):
            for physical_total in (None, 8388608):
                with self.subTest(os=os_name, physical_total=physical_total):
                    source = Fake()
                    source.os = os_name
                    if physical_total is None:
                        source.physical_memory = lambda: None
                    else:
                        source.physical_memory = lambda: physical_total
                    inventory = hardware.probe(source)
                    self.assertEqual(inventory['cpu']['logical_count'], 8)
                    self.assertEqual(inventory['memory']['total_bytes'], physical_total)
                    self.assertIsNone(inventory['memory']['available_bytes'])
                    self.assertIsNone(inventory['memory']['address_limit_bytes'])
                    self.assertIsNone(hardware.validate_inventory(inventory))

                    original_identity = hardware.identity(inventory)
                    mutations = [
                        ('available_bytes', 0),
                        ('available_bytes', 4194304),
                        ('address_limit_bytes', 0),
                        ('address_limit_bytes', 6000000),
                        ('both zero', {'available_bytes': 0, 'address_limit_bytes': 0}),
                        ('both plausible', {'available_bytes': 4194304,
                                            'address_limit_bytes': 6000000}),
                    ]
                    for field, value in mutations:
                        changed = copy.deepcopy(inventory)
                        if isinstance(value, dict):
                            changed['memory'].update(value)
                        else:
                            changed['memory'][field] = value
                        with self.subTest(mutation=field, value=value):
                            self.assertEqual(hardware.identity(changed), original_identity)
                            with self.assertRaises(ValueError):
                                hardware.validate_inventory(changed)

    def test_linux_zero_available_and_finite_address_limit_are_valid(self):
        source = Fake()
        source.files['/proc/meminfo'] = 'MemTotal: 8192 kB\nMemAvailable: 0 kB\n'
        source.address_limit = lambda: 6000000
        inventory = hardware.probe(source)
        self.assertEqual(inventory['memory']['available_bytes'], 0)
        self.assertEqual(inventory['memory']['address_limit_bytes'], 6000000)
        self.assertIsNone(hardware.validate_inventory(inventory))

    def test_linux_validator_requires_total_and_available_as_a_pair(self):
        inventory = hardware.probe(Fake())
        self.assertEqual(inventory['platform']['os'], 'linux')
        self.assertTrue(inventory['platform']['supported'])
        self.assertEqual(inventory['memory']['total_bytes'], 8388608)
        self.assertEqual(inventory['memory']['available_bytes'], 4194304)
        self.assertIsNone(hardware.validate_inventory(inventory))

        # Each one-sided state must be rejected even though the rest of the
        # inventory still carries a valid Linux identity and other readings.
        for field in ('total_bytes', 'available_bytes'):
            changed = copy.deepcopy(inventory)
            changed['memory'][field] = None
            with self.subTest(field=field):
                self.assertEqual(len(hardware.identity(changed)), 64)
                with self.assertRaises(ValueError):
                    hardware.validate_inventory(changed)

    def test_validator_accepts_legitimate_unknowns_and_visible_only_observations(self):
        inventory = hardware.probe(Fake())
        self.assertIsNone(hardware.validate_inventory(inventory))

        unknown = copy.deepcopy(inventory)
        unknown['cpu'].update(affinity_count=None, features=None,
                              visible_quota_cores=None, cgroup_status='unknown')
        unknown['memory'].update(visible_cgroup_limit_bytes=None,
                                 visible_cgroup_headroom_bytes=None,
                                 cgroup_status='unknown')
        self.assertIsNone(hardware.validate_inventory(unknown))

        # A visible quota larger than one core and a visible memory headroom
        # are observations, not claims of effective limits.
        self.assertEqual(inventory['cpu']['visible_quota_cores'], [3, 2])
        self.assertEqual(inventory['memory']['cgroup_status'], 'visible_only')

    def test_memory_zero_and_exhausted_limits_round_trip_through_probe_and_validation(self):
        cases = [
            ('leaf zero limit', '/cg/tenant/job/memory.max', '0',
             '/cg/tenant/job/memory.current', '0', 0),
            ('ancestor zero limit with usage', '/cg/tenant/memory.max', '0',
             '/cg/tenant/memory.current', '7', 0),
            ('positive limit exhausted by usage', '/cg/tenant/job/memory.max', '123',
             '/cg/tenant/job/memory.current', '123', 123),
        ]
        for name, limit_path, limit, current_path, current, expected_limit in cases:
            with self.subTest(case=name):
                source = Fake()
                source.files[limit_path] = limit
                source.files[current_path] = current
                inventory = hardware.probe(source)
                memory = inventory['memory']
                self.assertEqual(memory['visible_cgroup_limit_bytes'], expected_limit)
                self.assertEqual(memory['visible_cgroup_headroom_bytes'], 0)
                self.assertIsNone(memory['effective_available_bytes'])
                self.assertEqual(memory['cgroup_status'], 'visible_only')
                self.assertIsNone(hardware.validate_inventory(inventory))

                # Identity includes the observed constraint, including zero,
                # while live headroom and effective availability stay out.
                changed = copy.deepcopy(inventory)
                changed['memory']['visible_cgroup_headroom_bytes'] = 0
                changed['memory']['available_bytes'] = 17
                self.assertEqual(hardware.identity(inventory), hardware.identity(changed))
                changed['memory']['visible_cgroup_limit_bytes'] = expected_limit + 1
                self.assertNotEqual(hardware.identity(inventory), hardware.identity(changed))

    def test_memory_unlimited_and_missing_reading_remain_distinct(self):
        unlimited = Fake()
        for path in ('/cg/tenant/job/memory.max', '/cg/tenant/memory.max', '/cg/memory.max'):
            unlimited.files[path] = 'max'
        inventory = hardware.probe(unlimited)
        self.assertIsNone(hardware.validate_inventory(inventory))
        self.assertIsNone(inventory['memory']['visible_cgroup_limit_bytes'])
        self.assertIsNone(inventory['memory']['visible_cgroup_headroom_bytes'])
        self.assertIsNone(inventory['memory']['effective_available_bytes'])

        missing = Fake()
        missing.files['/cg/tenant/job/memory.current'] = FileNotFoundError()
        inventory = hardware.probe(missing)
        self.assertIsNone(hardware.validate_inventory(inventory))
        self.assertEqual(inventory['memory']['cgroup_status'], 'unknown')
        self.assertIsNone(inventory['memory']['visible_cgroup_limit_bytes'])
        self.assertIsNone(inventory['memory']['visible_cgroup_headroom_bytes'])
        self.assertIsNone(inventory['memory']['effective_available_bytes'])

    def test_v2_nested_missing_memory_limits_require_each_parent_delegation_evidence(self):
        def nested_source(parent_control):
            source = Fake()
            source.files['/proc/self/cgroup'] = '0::/tenant/a/b/c\n'
            source.files['/cg/tenant/a/b/c/memory.max'] = FileNotFoundError()
            source.files['/cg/tenant/a/b/memory.max'] = FileNotFoundError()
            source.files.update({
                '/cg/cgroup.controllers': 'cpu memory',
                '/cg/tenant/a/b/cgroup.subtree_control': parent_control['b'],
                '/cg/tenant/a/cgroup.subtree_control': parent_control['a'],
                '/cg/tenant/a/memory.max': '900',
                '/cg/tenant/a/memory.current': '400',
                '/cg/tenant/memory.max': '700',
                '/cg/tenant/memory.current': '100',
                '/cg/memory.max': 'max',
                '/cg/memory.current': '200',
                '/cg/tenant/a/b/c/cpu.max': '300000 100000',
                '/cg/tenant/a/b/cpu.max': '500000 100000',
                '/cg/tenant/a/cpu.max': '500000 100000',
                '/cg/tenant/cpu.max': '200000 100000',
                '/cg/cpu.max': 'max 100000',
            })
            return source

        # Each absent limit is unconstrained only when its own parent does
        # not delegate memory. The observations above those gaps remain visible.
        source = nested_source({'b': 'cpu', 'a': 'cpu io'})
        inventory = hardware.probe(source)
        self.assertEqual(inventory['memory']['visible_cgroup_limit_bytes'], 700)
        self.assertEqual(inventory['memory']['visible_cgroup_headroom_bytes'], 500)
        self.assertEqual(inventory['memory']['cgroup_status'], 'visible_only')
        self.assertIsNone(inventory['memory']['effective_available_bytes'])
        self.assertEqual(inventory['cpu']['visible_quota_cores'], [2, 1])
        self.assertEqual(inventory['cpu']['cgroup_status'], 'visible_only')
        self.assertIsNone(hardware.validate_inventory(inventory))
        self.assertEqual([path for path in source.reads if path.endswith('/memory.current')], [
            '/cg/tenant/a/memory.current', '/cg/tenant/memory.current', '/cg/memory.current'])

        # A delegated controller, unreadable evidence, or malformed duplicate
        # tokens cannot prove that either missing file means no constraint.
        for label, b_control, a_control in (
                ('enabled at leaf parent', 'memory', 'cpu'),
                ('unreadable at leaf parent', PermissionError(), 'cpu'),
                ('duplicate token at leaf parent', 'cpu memory memory', 'cpu'),
                ('enabled at ancestor parent', 'cpu', 'memory'),
                ('unreadable at ancestor parent', 'cpu', PermissionError()),
                ('duplicate token at ancestor parent', 'cpu', 'memory memory')):
            with self.subTest(case=label):
                source = nested_source({'b': b_control, 'a': a_control})
                inventory = hardware.probe(source)
                self.assertEqual(inventory['memory']['cgroup_status'], 'unknown')
                self.assertIsNone(inventory['memory']['visible_cgroup_limit_bytes'])
                self.assertIsNone(inventory['memory']['visible_cgroup_headroom_bytes'])
                self.assertIsNone(inventory['memory']['effective_available_bytes'])
                self.assertEqual(inventory['cpu']['visible_quota_cores'], [2, 1])
                self.assertIsNone(hardware.validate_inventory(inventory))

    def test_v2_missing_limit_differs_from_missing_current_and_minima_are_independent(self):
        source = Fake()
        source.files['/proc/self/cgroup'] = '0::/tenant/a/b/c\n'
        # /b and /c lack limit files and are demonstrably undelegated.
        source.files.update({
            '/cg/cgroup.controllers': 'cpu memory',
            '/cg/tenant/a/b/c/memory.max': FileNotFoundError(),
            '/cg/tenant/a/b/cgroup.subtree_control': 'cpu',
            '/cg/tenant/a/b/memory.max': FileNotFoundError(),
            '/cg/tenant/a/cgroup.subtree_control': 'cpu',
            # Limit minimum comes from /a; headroom minimum comes from /tenant.
            '/cg/tenant/a/memory.max': '600',
            '/cg/tenant/a/memory.current': '100',
            '/cg/tenant/memory.max': '1000',
            '/cg/tenant/memory.current': '900',
            '/cg/memory.max': 'max',
            '/cg/memory.current': '7',
            '/cg/tenant/a/b/c/cpu.max': '300000 100000',
            '/cg/tenant/a/b/cpu.max': '500000 100000',
            '/cg/tenant/a/cpu.max': '500000 100000',
            '/cg/tenant/cpu.max': '200000 100000',
            '/cg/cpu.max': 'max 100000',
        })
        inventory = hardware.probe(source)
        self.assertEqual(inventory['memory']['visible_cgroup_limit_bytes'], 600)
        self.assertEqual(inventory['memory']['visible_cgroup_headroom_bytes'], 100)
        self.assertEqual(inventory['memory']['cgroup_status'], 'visible_only')
        self.assertIsNone(inventory['memory']['effective_available_bytes'])
        self.assertEqual(inventory['cpu']['visible_quota_cores'], [2, 1])
        self.assertIsNone(hardware.validate_inventory(inventory))
        self.assertEqual([path for path in source.reads if path.endswith('/memory.current')], [
            '/cg/tenant/a/memory.current', '/cg/tenant/memory.current', '/cg/memory.current'])

        # A present finite limit requires its matching usage file; unlike an
        # absent, proven undelegated limit, missing usage makes the result unknown.
        source.files['/cg/tenant/a/memory.current'] = FileNotFoundError()
        inventory = hardware.probe(source)
        self.assertEqual(inventory['memory']['cgroup_status'], 'unknown')
        self.assertIsNone(inventory['memory']['visible_cgroup_limit_bytes'])
        self.assertIsNone(inventory['memory']['visible_cgroup_headroom_bytes'])
        self.assertIsNone(inventory['memory']['effective_available_bytes'])
        self.assertEqual(inventory['cpu']['visible_quota_cores'], [2, 1])
        self.assertIsNone(hardware.validate_inventory(inventory))

    def test_validator_rejects_mutated_impossible_inventories(self):
        base = hardware.probe(Fake())
        mutations = [
            lambda r: r.__setitem__('schema', 'device-lab/hardware/2'),
            lambda r: r.__setitem__('unexpected', 1),
            lambda r: r['platform'].__setitem__('supported', False),  # linux is supported
            lambda r: r['cpu'].__setitem__('logical_count', True),
            lambda r: r['cpu'].__setitem__('affinity_count', True),
            lambda r: r['cpu'].__setitem__('features', ['sse4_2', 'avx2']),
            lambda r: r['cpu'].__setitem__('features', ['avx2', 'avx2']),
            lambda r: r['cpu'].__setitem__('visible_quota_cores', [True, 2]),
            lambda r: r['cpu'].__setitem__('quota_cores', [1, 1]),
            lambda r: r['cpu'].__setitem__('cgroup_status', 'observed'),
            lambda r: r['cpu'].__setitem__('unexpected', None),
            lambda r: r['memory'].__setitem__('available_bytes', r['memory']['total_bytes'] + 1),
            lambda r: r['memory'].__setitem__('visible_cgroup_headroom_bytes',
                                              r['memory']['visible_cgroup_limit_bytes'] + 1),
            lambda r: r['memory'].__setitem__('effective_available_bytes', 1),
            lambda r: r['memory'].__setitem__('visible_cgroup_limit_bytes', True),
            lambda r: r['memory'].__setitem__('visible_cgroup_limit_bytes', -1),
            lambda r: r['memory'].__setitem__('visible_cgroup_headroom_bytes', None),
            lambda r: r['memory'].update(visible_cgroup_limit_bytes=None,
                                         visible_cgroup_headroom_bytes=0),
            lambda r: r['memory'].update(visible_cgroup_limit_bytes=0,
                                         visible_cgroup_headroom_bytes=1),
            lambda r: r['memory'].__setitem__('effective_quota_bytes', 100),
            lambda r: r['memory'].__setitem__('total_bytes', True),
            lambda r: r['gpu'].__setitem__('backend_status', 'ready'),
            lambda r: r['gpu']['pci'].__setitem__('status', 'observed'),
            lambda r: r['gpu']['pci'].__setitem__('counts',
                                                   {'nvidia': 0, 'amd': 0, 'intel': 0, 'other': 0}),
            lambda r: r['gpu']['pci'].__setitem__('counts',
                                                   {'nvidia': 1, 'amd': 0, 'intel': 0, 'other': 0}),
        ]
        for mutate in mutations:
            with self.subTest(mutation=mutate):
                candidate = copy.deepcopy(base)
                mutate(candidate)
                with self.assertRaises(ValueError):
                    hardware.validate_inventory(candidate)

    def test_validator_bounds_each_observed_bus_across_vendor_buckets(self):
        base = hardware.probe(Fake())

        def counts(nvidia=0, amd=0, intel=0, other=0):
            return {'nvidia': nvidia, 'amd': amd, 'intel': intel, 'other': other}

        # The limit applies to each bus independently, and all vendor buckets
        # contribute to that bus's total.
        exact = copy.deepcopy(base)
        exact['gpu']['pci'] = {'status': 'observed',
                               'counts': counts(nvidia=hardware._MAX_ENTRIES)}
        exact['gpu']['drm'] = {'status': 'observed',
                               'counts': counts(amd=hardware._MAX_ENTRIES)}
        self.assertIsNone(hardware.validate_inventory(exact))

        over_single_vendor = copy.deepcopy(base)
        over_single_vendor['gpu']['pci'] = {
            'status': 'observed', 'counts': counts(intel=hardware._MAX_ENTRIES + 1)}

        over_combined_buckets = copy.deepcopy(base)
        over_combined_buckets['gpu']['drm'] = {
            'status': 'observed',
            'counts': counts(nvidia=hardware._MAX_ENTRIES // 2 + 1,
                             amd=hardware._MAX_ENTRIES // 2)}

        for candidate in (over_single_vendor, over_combined_buckets):
            with self.subTest(counts=candidate['gpu']):
                with self.assertRaises(ValueError):
                    hardware.validate_inventory(candidate)

    def test_validator_requires_affinity_for_cpu_features(self):
        base = hardware.probe(Fake())
        for features in ([], ['avx2']):
            candidate = copy.deepcopy(base)
            candidate['cpu']['affinity_count'] = None
            candidate['cpu']['features'] = features
            with self.subTest(features=features):
                with self.assertRaises(ValueError):
                    hardware.validate_inventory(candidate)

        # Missing features remain unknown even when a positive allowed set was
        # identified, and an unavailable allowed set remains a valid unknown.
        unavailable_features = copy.deepcopy(base)
        unavailable_features['cpu']['affinity_count'] = 4
        unavailable_features['cpu']['features'] = None
        self.assertIsNone(hardware.validate_inventory(unavailable_features))

        unavailable_affinity = copy.deepcopy(base)
        unavailable_affinity['cpu']['affinity_count'] = None
        unavailable_affinity['cpu']['features'] = None
        self.assertIsNone(hardware.validate_inventory(unavailable_affinity))

    def test_valid_live_readings_do_not_change_identity(self):
        baseline = hardware.probe(Fake())
        changed = copy.deepcopy(baseline)
        changed['memory']['available_bytes'] = 1000
        changed['memory']['visible_cgroup_headroom_bytes'] = 100
        changed['cpu']['affinity_count'] = 3
        self.assertIsNone(hardware.validate_inventory(changed))
        self.assertEqual(hardware.identity(baseline), hardware.identity(changed))

    def test_memory_cgroup_brackets_limit_reads_for_v1_and_v2(self):
        sentinel_4k = str(((1 << 63) - 1) // 4096 * 4096)

        def base_source(version):
            f = ScriptedReads({})
            if version == 2:
                f.files['/proc/self/cgroup'] = '0::/tenant/job\n'
                f.files['/proc/self/mountinfo'] = '1 0 0:1 / /cg rw - cgroup2 cgroup rw\n'
                f.files.update({
                    '/cg/tenant/job/memory.max': '3000000',
                    '/cg/tenant/job/memory.current': '1000000',
                    '/cg/tenant/memory.max': '2500000',
                    '/cg/tenant/memory.current': '1500000',
                    '/cg/memory.max': 'max',
                    '/cg/memory.current': '2000000',
                    '/cg/tenant/job/cpu.max': '250000 100000',
                    '/cg/tenant/cpu.max': '150000 100000',
                    '/cg/cpu.max': 'max 100000',
                })
                return f, '/cg/tenant/job/memory.max', '/cg/tenant/memory.max', '/cg/tenant/job/memory.current', 'max'
            f.files['/proc/self/cgroup'] = '5:memory:/tenant/job\n4:cpu,cpuacct:/tenant/job\n'
            f.files['/proc/self/mountinfo'] = (
                '1 0 0:1 /tenant /mem rw - cgroup cgroup rw,memory\n'
                '2 0 0:2 /tenant /cpu rw - cgroup cgroup rw,cpu,cpuacct\n')
            f.files.update({
                '/mem/job/memory.limit_in_bytes': '3000000',
                '/mem/job/memory.usage_in_bytes': '1000000',
                '/mem/memory.limit_in_bytes': '2500000',
                '/mem/memory.usage_in_bytes': '1500000',
                '/cpu/job/cpu.cfs_quota_us': '200000',
                '/cpu/job/cpu.cfs_period_us': '100000',
                '/cpu/cpu.cfs_quota_us': '150000',
                '/cpu/cpu.cfs_period_us': '100000',
            })
            return f, '/mem/job/memory.limit_in_bytes', '/mem/memory.limit_in_bytes', '/mem/job/memory.usage_in_bytes', sentinel_4k

        for version in (1, 2):
            # Stable control: bounded read counts, exact visible limits, CPU preserved.
            f, leaf_lim, anc_lim, leaf_cur, unlimited = base_source(version)
            f.files[leaf_cur] = '3000000'  # zero headroom on leaf
            inv = hardware.probe(f)
            self.assertIsNone(hardware.validate_inventory(inv))
            self.assertEqual(inv['memory']['cgroup_status'], 'visible_only')
            self.assertEqual(inv['memory']['visible_cgroup_limit_bytes'], 2500000)
            self.assertEqual(inv['memory']['visible_cgroup_headroom_bytes'], 0)
            self.assertIsNone(inv['memory']['effective_available_bytes'])
            self.assertEqual(inv['cpu']['visible_quota_cores'], [3, 2])
            self.assertEqual(f.reads.count(leaf_lim), 2)
            self.assertEqual(f.reads.count(anc_lim), 2)
            self.assertEqual(f.reads.count(leaf_cur), 1)

            # Ordinary usage fluctuation does not invalidate the observation
            # because usage is read once inside the limit bracket.
            f, leaf_lim, anc_lim, leaf_cur, unlimited = base_source(version)
            f.sequences[leaf_cur] = ['1000000', '2000000']
            inv = hardware.probe(f)
            self.assertIsNone(hardware.validate_inventory(inv))
            self.assertEqual(inv['memory']['cgroup_status'], 'visible_only')
            self.assertEqual(inv['memory']['visible_cgroup_headroom_bytes'], 1000000)
            self.assertEqual(f.reads.count(leaf_cur), 1)

            # Changed leaf/ancestor limits (including tightest-ancestor flips,
            # finite<->unlimited transitions, and lost/invalid second reads)
            # discard only memory cgroup values without retrying.
            cases = [
                ('leaf finite change', leaf_lim, ['3000000', '2000000']),
                ('leaf finite to unlimited', leaf_lim, ['3000000', unlimited]),
                ('leaf unlimited to finite', leaf_lim, [unlimited, '2000000']),
                ('leaf second read permission error', leaf_lim, ['3000000', PermissionError()]),
                ('leaf second read missing', leaf_lim, ['3000000', FileNotFoundError()]),
                ('leaf second read malformed', leaf_lim, ['3000000', 'bogus']),
                ('ancestor finite change', anc_lim, ['2500000', '4000000']),
                ('ancestor finite to unlimited', anc_lim, ['2500000', unlimited]),
                ('ancestor unlimited to finite', anc_lim, [unlimited, '2500000']),
                ('ancestor second read permission error', anc_lim, ['2500000', PermissionError()]),
                ('ancestor second read missing', anc_lim, ['2500000', FileNotFoundError()]),
                ('ancestor second read malformed', anc_lim, ['2500000', 'bogus']),
            ]
            for label, target, seq in cases:
                with self.subTest(version=version, case=label):
                    f, leaf_lim, anc_lim, leaf_cur, unlimited = base_source(version)
                    f.sequences[target] = seq
                    inv = hardware.probe(f)
                    self.assertIsNone(hardware.validate_inventory(inv))
                    self.assertEqual(inv['memory']['cgroup_status'], 'unknown')
                    self.assertIsNone(inv['memory']['visible_cgroup_limit_bytes'])
                    self.assertIsNone(inv['memory']['visible_cgroup_headroom_bytes'])
                    self.assertIsNone(inv['memory']['effective_available_bytes'])
                    # Unrelated observations remain intact.
                    self.assertEqual(inv['memory']['total_bytes'], 8388608)
                    self.assertEqual(inv['memory']['available_bytes'], 4194304)
                    self.assertEqual(inv['cpu']['visible_quota_cores'], [3, 2])
                    self.assertEqual(inv['cpu']['cgroup_status'], 'visible_only')
                    self.assertEqual(inv['cpu']['logical_count'], 8)
                    self.assertLessEqual(f.reads.count(target), 2)
                    self.assertEqual(f.reads.count(target), 2)

        # v1 sentinel confirmation detects page geometry change on the second read.
        f, leaf_lim, anc_lim, leaf_cur, unlimited = base_source(1)
        f.files[leaf_lim] = unlimited
        page_sizes = iter([4096, 65536])
        f.page_size = lambda: next(page_sizes)
        inv = hardware.probe(f)
        self.assertIsNone(hardware.validate_inventory(inv))
        self.assertEqual(inv['memory']['cgroup_status'], 'unknown')
        self.assertIsNone(inv['memory']['visible_cgroup_limit_bytes'])
        self.assertEqual(inv['cpu']['visible_quota_cores'], [3, 2])
        self.assertEqual(f.reads.count(leaf_lim), 2)

    def test_v1_cpu_cgroup_brackets_quota_and_period_reads(self):
        def base_source():
            f = ScriptedReads({})
            f.files['/proc/self/cgroup'] = '5:memory:/tenant/job\n4:cpu,cpuacct:/tenant/job\n'
            f.files['/proc/self/mountinfo'] = (
                '1 0 0:1 /tenant /mem rw - cgroup cgroup rw,memory\n'
                '2 0 0:2 /tenant /cpu rw - cgroup cgroup rw,cpu,cpuacct\n')
            f.files.update({
                '/mem/job/memory.limit_in_bytes': '3000000',
                '/mem/job/memory.usage_in_bytes': '1000000',
                '/mem/memory.limit_in_bytes': '2500000',
                '/mem/memory.usage_in_bytes': '1500000',
                # Exact fraction minimum: 3/10 (leaf) < 2/5 (ancestor)
                '/cpu/job/cpu.cfs_quota_us': '3',
                '/cpu/job/cpu.cfs_period_us': '10',
                '/cpu/cpu.cfs_quota_us': '2',
                '/cpu/cpu.cfs_period_us': '5',
            })
            return f

        # Stable v1 control with exact fractional quota and bounded read counts.
        f = base_source()
        inv = hardware.probe(f)
        self.assertIsNone(hardware.validate_inventory(inv))
        self.assertEqual(inv['cpu']['cgroup_status'], 'visible_only')
        self.assertEqual(inv['cpu']['visible_quota_cores'], [3, 10])
        self.assertIsNone(inv['cpu']['quota_cores'])
        self.assertEqual(inv['memory']['visible_cgroup_limit_bytes'], 2500000)
        self.assertEqual(inv['memory']['visible_cgroup_headroom_bytes'], 1000000)
        for path in ('/cpu/job/cpu.cfs_quota_us', '/cpu/job/cpu.cfs_period_us',
                     '/cpu/cpu.cfs_quota_us', '/cpu/cpu.cfs_period_us'):
            self.assertEqual(f.reads.count(path), 2)

        cases = [
            ('leaf quota flips tightest', '/cpu/job/cpu.cfs_quota_us', ['3', '5']),
            ('leaf quota finite to unlimited', '/cpu/job/cpu.cfs_quota_us', ['3', '-1']),
            ('leaf quota unlimited to finite', '/cpu/job/cpu.cfs_quota_us', ['-1', '3']),
            ('leaf quota second read error', '/cpu/job/cpu.cfs_quota_us', ['3', PermissionError()]),
            ('leaf period change', '/cpu/job/cpu.cfs_period_us', ['10', '5']),
            ('leaf period second read missing', '/cpu/job/cpu.cfs_period_us', ['10', FileNotFoundError()]),
            ('leaf period second read malformed', '/cpu/job/cpu.cfs_period_us', ['10', 'bad']),
            ('ancestor quota flips tightest', '/cpu/cpu.cfs_quota_us', ['2', '1']),
            ('ancestor quota finite to unlimited', '/cpu/cpu.cfs_quota_us', ['2', '-1']),
            ('ancestor quota unlimited to finite', '/cpu/cpu.cfs_quota_us', ['-1', '2']),
            ('ancestor quota second read error', '/cpu/cpu.cfs_quota_us', ['2', PermissionError()]),
            ('ancestor period change', '/cpu/cpu.cfs_period_us', ['5', '10']),
            ('ancestor period second read error', '/cpu/cpu.cfs_period_us', ['5', PermissionError()]),
        ]
        for label, target, seq in cases:
            with self.subTest(case=label):
                f = base_source()
                f.sequences[target] = seq
                inv = hardware.probe(f)
                self.assertIsNone(hardware.validate_inventory(inv))
                self.assertEqual(inv['cpu']['cgroup_status'], 'unknown')
                self.assertIsNone(inv['cpu']['visible_quota_cores'])
                self.assertIsNone(inv['cpu']['quota_cores'])
                # Unrelated observations remain intact.
                self.assertEqual(inv['memory']['cgroup_status'], 'visible_only')
                self.assertEqual(inv['memory']['visible_cgroup_limit_bytes'], 2500000)
                self.assertEqual(inv['memory']['visible_cgroup_headroom_bytes'], 1000000)
                self.assertEqual(inv['memory']['total_bytes'], 8388608)
                self.assertEqual(inv['cpu']['logical_count'], 8)
                self.assertEqual(f.reads.count(target), 2)


if __name__ == '__main__': unittest.main()
