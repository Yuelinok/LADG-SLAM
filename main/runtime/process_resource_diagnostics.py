"""Low-frequency Linux process gauges and interval counters; no torch imports.

VmSwap is current swapped anonymous memory, not swap traffic. pswpin/out are
system-wide traffic. Major faults include file-backed reads as well as swap.
Missing /proc fields stay unavailable; they must not become false zero deltas.
"""
import os
from pathlib import Path
import time


class ProcessResourceDiagnostics:
    def __init__(self, training, proc_root='/proc'):
        self.enabled = bool(training.get('pipeline_resource_enabled', False))
        self.pss = bool(training.get('pipeline_resource_pss', False))
        self.root = Path(proc_root)
        self.previous = None
        self.page_mib = os.sysconf('SC_PAGE_SIZE') / 1024**2
        self.clock_ticks = os.sysconf('SC_CLK_TCK')

    def _snapshot(self):
        started = time.monotonic()
        gauges, counters, unavailable = {}, {}, []

        def read(relative):
            try:
                return (self.root / relative).read_text()
            except (OSError, UnicodeError):
                unavailable.append(relative.replace('/', '_'))
                return ''

        def named(relative, fields, target, scale):
            lines = read(relative)
            found = set()
            for line in lines.splitlines():
                parts = line.split()
                key = parts[0].rstrip(':') if parts else ''
                if key in fields:
                    try:
                        target[fields[key]] = int(parts[1]) * scale
                        found.add(key)
                    except (ValueError, IndexError):
                        pass
            for key in fields.keys() - found:
                unavailable.append(key)

        named('self/status', {
            'RssAnon': 'proc_rss_anon_mib', 'RssFile': 'proc_rss_file_mib',
            'RssShmem': 'proc_rss_shmem_mib', 'VmRSS': 'proc_rss_mib',
            'VmSwap': 'proc_swap_mib',
        }, gauges, 1 / 1024)
        if self.pss:
            named('self/smaps_rollup', {
                'Pss': 'proc_pss_mib', 'Pss_Anon': 'proc_pss_anon_mib',
                'Pss_File': 'proc_pss_file_mib', 'Pss_Shmem': 'proc_pss_shmem_mib',
                'SwapPss': 'proc_swap_pss_mib',
            }, gauges, 1 / 1024)
        named('meminfo', {'MemAvailable': 'sys_mem_available_mib',
                          'SwapFree': 'sys_swap_free_mib'}, gauges, 1 / 1024)
        # comm may contain spaces and parentheses. Fields after the final ')'
        # start at field 3; minflt and majflt are fields 10 and 12 (not children).
        stat = read('self/stat')
        try:
            fields = stat[stat.rindex(')') + 1:].split()
            counters['proc_minor_faults'] = int(fields[7])
            counters['proc_major_faults'] = int(fields[9])
        except (ValueError, IndexError):
            unavailable.append('proc_faults')
        try:
            fields = stat[stat.rindex(')') + 1:].split()
            counters['proc_cpu_user_s'] = int(fields[11]) / self.clock_ticks
            counters['proc_cpu_system_s'] = int(fields[12]) / self.clock_ticks
        except (ValueError, IndexError):
            unavailable.append('proc_cpu')
        named('self/io', {
            'read_bytes': 'proc_read_mib', 'write_bytes': 'proc_write_mib',
            'rchar': 'proc_rchar_mib', 'wchar': 'proc_wchar_mib',
        }, counters, 1 / 1024**2)
        named('vmstat', {'pswpin': 'sys_swapin_mib',
                          'pswpout': 'sys_swapout_mib'}, counters, self.page_mib)
        ended = time.monotonic()
        return dict(pid=os.getpid(), clock=ended, gauges=gauges, counters=counters,
                    unavailable=sorted(set(unavailable)), read_ms=(ended-started)*1000)

    def start(self):
        # StageTimer may be constructed before the backend is forked.
        if self.enabled and (self.previous is None or self.previous['pid'] != os.getpid()):
            self.previous = self._snapshot()

    def report(self):
        if not self.enabled:
            return ''
        current = self._snapshot()
        previous = self.previous
        self.previous = current
        same_process = previous is not None and previous['pid'] == current['pid']
        fields = dict(resource_pid=current['pid'], resource_baseline=int(not same_process),
                      resource_interval_s=current['clock']-previous['clock'] if same_process else 'na',
                      resource_read_ms=current['read_ms'])
        fields.update(current['gauges'])
        # Gauge deltas are signed: a smaller VmSwap is not a swap-out counter reset.
        for key, value in current['gauges'].items():
            old = previous['gauges'].get(key) if same_process else None
            fields[key + '_delta'] = value-old if old is not None else 'na'
        resets = []
        for key, value in current['counters'].items():
            old = previous['counters'].get(key) if same_process else None
            if old is not None and value < old:
                resets.append(key)
                old = None
            fields[key + '_delta'] = value-old if old is not None else 'na'
        fields['resource_unavailable'] = ','.join(current['unavailable']) or 'none'
        fields['resource_counter_resets'] = ','.join(resets) or 'none'
        return ' '.join('{}={:.3f}'.format(k, v) if isinstance(v, float)
                        else '{}={}'.format(k, v) for k, v in fields.items())
