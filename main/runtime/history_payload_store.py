"""Reusable, lossless CPU backing for immutable camera payload tensors.

Optional file mappings preserve ordinary Tensor access for evaluation/loop
closure while making cold pages reclaimable instead of anonymous RAM. No
quantization, pose caching or global pinned-memory allocation is used.
"""

import mmap
import errno
import fcntl
import warnings
import ctypes
import os
import resource
import tempfile
import time
import weakref
from collections import OrderedDict
from multiprocessing.util import Finalize

import numpy as np
import torch


# torch.from_file's allocator closes its file descriptor after mmap. The
# optional POSIX advice only releases cold resident pages, never the mapping.
_madvise = getattr(ctypes.CDLL(None), "madvise", None)
if _madvise is not None:
    _madvise.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int)
    _madvise.restype = ctypes.c_int


def memory_pressure_summary():
    fields = {}
    try:
        with open("/proc/self/status") as stream:
            for line in stream:
                if line.startswith(("VmRSS:", "VmSwap:")):
                    key, value, _ = line.split()
                    fields[key[:-1].lower() + "_gb"] = int(value) / 1024**2
        with open("/proc/meminfo") as stream:
            for line in stream:
                if line.startswith(("MemAvailable:", "SwapFree:")):
                    key, value, _ = line.split()
                    fields[key[:-1].lower() + "_gb"] = int(value) / 1024**2
    except OSError:
        pass
    try:
        fields["open_fds"] = len(os.listdir("/proc/self/fd"))
        fields["fd_limit"] = resource.getrlimit(resource.RLIMIT_NOFILE)[0]
    except OSError:
        pass
    usage = resource.getrusage(resource.RUSAGE_SELF)
    fields.update(major_faults=usage.ru_majflt, minor_faults=usage.ru_minflt)
    return " ".join(f"{key}={value:.3f}" if isinstance(value, float)
                    else f"{key}={value}" for key, value in fields.items())


class HistoryPayloadStore:
    def __init__(self, training, fields, role):
        self.fields, self.role = tuple(fields), role
        self.mapped = bool(training.get("history_view_cache_mmap", False))
        self.directory = training.get("history_view_cache_directory", "/tmp")
        self.entries = {}
        self._temporary = None  # Create lazily in the owning process, after fork.
        self._finalizer = None
        self.h2d_bytes = self.d2h_bytes = self.reused_bytes = 0
        self.hits = self.misses = self.written_bytes = 0
        self._serial = 0
        self.reclaim_mode = str(training.get("history_view_cache_reclaim", "pressure"))
        if self.reclaim_mode not in ("pressure", "batch", "immediate", "off"):
            raise ValueError("history_view_cache_reclaim must be pressure, batch, immediate or off")
        self.reclaim_interval = max(0.1, float(training.get("history_view_cache_reclaim_interval_s", 1.0)))
        self.reclaim_budget = max(1, int(float(training.get("history_view_cache_reclaim_mb", 64)) * 1024**2))
        self.minimum_available = max(0., float(training.get("history_view_cache_min_available_gb", 8.))) * 1024**3
        self._pending_pages = OrderedDict()
        self._last_reclaim_check = 0.
        self.reclaim_calls = self.reclaimed_bytes = self.pressure_checks = 0
        self.disk_reserve = max(0., float(training.get("history_view_cache_disk_min_free_gb", 10.))) * 1024**3
        self.ram_fallback_limit = max(0., float(training.get("history_view_cache_ram_fallback_gb", 2.))) * 1024**3
        self.ram_fallback_bytes = self.disk_guard_events = 0
        self.disk_available = -1
        self._disk_disabled_reason = None

    def _disk_free(self):
        stat = os.statvfs(self.directory)
        self.disk_available = stat.f_bavail * stat.f_frsize
        return self.disk_available

    def _fallback_backing(self, cpu, size, reason):
        if self._disk_disabled_reason is None:
            self.disk_guard_events += 1
            self._disk_disabled_reason = reason
            warnings.warn(f"HistoryCache disk guard role={self.role} directory={self.directory!r}: "
                          f"{reason}; new payloads use bounded RAM fallback", RuntimeWarning)
        available = self._available_memory()
        if (self.ram_fallback_bytes + size > self.ram_fallback_limit or
                available is None or available - size < self.minimum_available):
            raise RuntimeError(f"HistoryCache cannot safely store payload: role={self.role}, "
                               f"directory={self.directory!r}, reason={reason}, bytes={size}, "
                               f"disk_available_bytes={self.disk_available}, "
                               f"ram_available_bytes={available}, fallback_used_bytes={self.ram_fallback_bytes}. "
                               "Move history_view_cache_directory to a filesystem with free space and restart.")
        master = cpu.clone()
        self.ram_fallback_bytes += size
        return master, None, None

    @staticmethod
    def _same_device(value, device):
        return value.device.type == device.type and (
            device.index is None or value.device.index == device.index)

    def _backing(self, value):
        cpu = value.detach().to("cpu")
        size = cpu.numel() * cpu.element_size()
        self.d2h_bytes += size if value.is_cuda else 0
        if not self.mapped or size == 0:
            return cpu.clone(), None, None
        if self._disk_disabled_reason is not None:
            return self._fallback_backing(cpu, size, self._disk_disabled_reason)
        if self._temporary is None:
            try:
                os.makedirs(self.directory, exist_ok=True)
                self._temporary = tempfile.TemporaryDirectory(
                    prefix=f"slam-{self.role}-{os.getpid()}-", dir=self.directory)
            except OSError as exc:
                if exc.errno not in (errno.ENOSPC, errno.EDQUOT):
                    raise
                return self._fallback_backing(cpu, size, str(exc))
            self._finalizer = Finalize(self, self._temporary.cleanup, exitpriority=10)
        filename = os.path.join(self._temporary.name, f"{self._serial}.bin")
        self._serial += 1
        # np.memmap retains a descriptor for every mapping (tens of thousands
        # on long sequences). PyTorch's file allocator closes it immediately.
        # Storage lifetime is owned by Tensor/NumPy references, not by an
        # explicit mmap.close(), which would invalidate outstanding views.
        try:
            # Serialize reservation across frontend/backend stores. Real block
            # allocation catches ENOSPC before a mapped write can fault; truncate
            # alone only creates a sparse file and is not a capacity guarantee.
            lock_fd = os.open(self.directory, os.O_RDONLY | os.O_DIRECTORY)
            try:
                # Lock the shared parent inode: no persistent lock file, and
                # no unlink/recreate race splitting frontend/backend locks.
                fcntl.flock(lock_fd, fcntl.LOCK_EX)
                if self._disk_free() - size < self.disk_reserve:
                    raise OSError(errno.ENOSPC, "cache filesystem reserve would be exceeded")
                with open(filename, "wb") as stream:
                    os.posix_fallocate(stream.fileno(), 0, size)
            finally:
                os.close(lock_fd)
        except OSError as exc:
            if os.path.exists(filename):
                os.unlink(filename)
            if exc.errno not in (errno.ENOSPC, errno.EDQUOT, errno.EOPNOTSUPP, errno.ENOSYS):
                raise
            return self._fallback_backing(cpu, size, str(exc))
        master = torch.from_file(filename, shared=True, size=cpu.numel(), dtype=cpu.dtype).reshape(cpu.shape)
        master.copy_(cpu)
        self.written_bytes += size
        return master, master, filename

    def _release_mapping(self, entry):
        # Dropping this entry must not invalidate tensors already returned to
        # cameras or evaluation. Unlinking is safe: live mappings own storage.
        self.ram_fallback_bytes -= entry.pop("ram_fallback_bytes", 0)
        entry["mapping"] = None
        self._pending_pages.pop(id(entry), None)
        filename = entry.get("filename")
        entry["filename"] = None
        return filename

    def _discard_pages(self, entry):
        if self.reclaim_mode == "off" or entry.get("mapping") is None:
            return
        if self.reclaim_mode == "immediate":
            self._advise_pages(entry)
            return
        # Queue cold entries once; recently accessed masters move to the back.
        # Do not discard on every CPU/GPU transition: that causes page faults
        # on the very next history replay even when ample RAM is available.
        self._pending_pages.pop(id(entry), None)
        self._pending_pages[id(entry)] = entry

    def _advise_pages(self, entry):
        mapped = entry.get("mapping")
        if mapped is not None and _madvise is not None and hasattr(mmap, "MADV_DONTNEED"):
            # Shared mappings retain dirty data through normal file writeback.
            size = mapped.numel() * mapped.element_size()
            if _madvise(mapped.data_ptr(), size, mmap.MADV_DONTNEED) == 0:
                self.reclaim_calls += 1
                self.reclaimed_bytes += size
                return size
        return 0

    @staticmethod
    def _available_memory():
        try:
            with open("/proc/meminfo") as stream:
                for line in stream:
                    if line.startswith("MemAvailable:"):
                        return int(line.split()[1]) * 1024
        except OSError:
            pass
        return None  # The OS can still reclaim file pages without our advice.

    def reclaim(self, force_check=False):
        if not self._pending_pages:
            return
        now = time.monotonic()
        if not force_check and now - self._last_reclaim_check < self.reclaim_interval:
            return
        self._last_reclaim_check = now
        if self.reclaim_mode == "pressure":
            self.pressure_checks += 1
            available = self._available_memory()
            if available is None or available >= self.minimum_available:
                return
        released = 0
        # Limit both bytes and syscall count per maintenance pass.
        for _ in range(min(128, len(self._pending_pages))):
            _, entry = self._pending_pages.popitem(last=False)
            released += self._advise_pages(entry)
            if released >= self.reclaim_budget:
                break

    def move(self, camera, device):
        device = torch.device(device)
        transferred = 0
        for name in self.fields:
            value = getattr(camera, name, None)
            if isinstance(value, np.ndarray):
                # Some loaders retain depth/gray payloads as NumPy arrays.
                # Keep that public type; immutable arrays never travel to CUDA.
                if device.type == "cpu" and self.mapped and value.size:
                    key = (int(camera.uid), name)
                    entry = self.entries.get(key)
                    if entry is None or entry["active"]() is not value:
                        master, mapping, filename = self._backing(torch.from_numpy(np.ascontiguousarray(value)))
                        if entry is not None:
                            old_filename = self._release_mapping(entry)
                            if old_filename:
                                os.unlink(old_filename)
                        array = master.numpy()
                        entry = dict(master=master, mapping=mapping, filename=filename,
                                     ram_fallback_bytes=(master.numel() * master.element_size()
                                                         if self.mapped and mapping is None else 0),
                                     active=weakref.ref(array), version=0)
                        self.entries[key] = entry
                        setattr(camera, name, array)
                    self._discard_pages(entry)
                continue
            if not torch.is_tensor(value) or isinstance(value, torch.nn.Parameter):
                continue
            key = (int(camera.uid), name)
            entry = self.entries.get(key)
            size = value.numel() * value.element_size()
            if device.type == "cpu":
                valid = (entry is not None and entry["active"]() is value
                         and entry["version"] == value._version)
                if valid:
                    master = entry["master"]
                    if value.is_cuda:
                        self.reused_bytes += size
                else:
                    master, mapping, filename = self._backing(value)
                    transferred += size if value.is_cuda else 0
                    if entry is not None:
                        old_filename = self._release_mapping(entry)
                        if old_filename:
                            os.unlink(old_filename)
                    entry = dict(master=master, mapping=mapping, filename=filename,
                                 ram_fallback_bytes=(master.numel() * master.element_size()
                                                     if self.mapped and mapping is None else 0))
                    self.entries[key] = entry
                setattr(camera, name, master)
                entry.update(active=weakref.ref(master), version=master._version)
                self._discard_pages(entry)
            elif not self._same_device(value, device):
                moved = value.detach().to(device)  # Synchronous lifetime boundary.
                setattr(camera, name, moved)
                self.h2d_bytes += size
                transferred += size
                self.misses += 1
                if entry is not None and entry["active"]() is value and entry["version"] == value._version:
                    entry.update(active=weakref.ref(moved), version=moved._version)
                    self._discard_pages(entry)
                else:
                    # A replaced/mutated CPU field must become the next master.
                    if entry is not None:
                        old_filename = self._release_mapping(entry)
                        if old_filename:
                            os.unlink(old_filename)
                        del self.entries[key]
            else:
                self.hits += 1
        self.reclaim()
        return transferred

    def discard(self, uid):
        """Release one camera's backing, preserving any outstanding tensor views.

        Return bytes no longer owned by the store. The caller must also clear
        the camera payload to release its storage; live tensors/arrays remain
        valid even after mapped files are unlinked.
        """
        released = 0
        for name in self.fields:
            entry = self.entries.pop((int(uid), name), None)
            if entry is None:
                continue
            master = entry["master"]
            released += master.numel() * master.element_size()
            filename = self._release_mapping(entry)
            if filename:
                os.unlink(filename)
        return released

    def summary(self):
        size = sum(e["master"].numel() * e["master"].element_size() for e in self.entries.values())
        if self.mapped and os.path.isdir(self.directory):
            self._disk_free()
        return (f"backing={'mmap' if self.mapped else 'ram'} backing_gb={size/1024**3:.3f} "
                f"h2d_gb={self.h2d_bytes/1024**3:.3f} d2h_gb={self.d2h_bytes/1024**3:.3f} "
                f"d2h_avoided_gb={self.reused_bytes/1024**3:.3f} "
                f"payload_hits={self.hits} payload_misses={self.misses} "
                f"disk_written_gb={self.written_bytes/1024**3:.3f} "
                f"reclaim={self.reclaim_mode} reclaim_calls={self.reclaim_calls} "
                f"reclaimed_gb={self.reclaimed_bytes/1024**3:.3f} "
                f"pressure_checks={self.pressure_checks} reclaim_pending={len(self._pending_pages)} "
                f"disk_available_gb={self.disk_available/1024**3:.3f} disk_reserve_gb={self.disk_reserve/1024**3:.3f} "
                f"disk_guard_events={self.disk_guard_events} disk_disabled={int(self._disk_disabled_reason is not None)} "
                f"ram_fallback_gb={self.ram_fallback_bytes/1024**3:.3f} cache_directory={self.directory}")

    def close(self):
        for entry in list(self.entries.values()):
            self._release_mapping(entry)
        self.entries.clear()
        self._pending_pages.clear()
        if self._temporary is not None:
            self._finalizer()
            self._finalizer = None
            self._temporary = None
