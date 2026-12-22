"""Low-frequency allocator/GC gauges; no forced GC, trimming or heap walk."""
import ctypes
import gc
import os
import tempfile
import time
import xml.etree.ElementTree as ET


class _Mallinfo2(ctypes.Structure):
    _fields_ = [(name, ctypes.c_size_t) for name in (
        'arena', 'ordblks', 'smblks', 'hblks', 'hblkhd', 'usmblks',
        'fsmblks', 'uordblks', 'fordblks', 'keepcost')]


def _parse_allocator_xml(payload):
    root = ET.fromstring(payload)
    # Only direct children are process totals; summing heap children again
    # would double count arenas. XML values avoid old mallinfo's int overflow.
    totals = {v.attrib['type']: int(v.attrib['size']) for v in root.findall('total')}
    systems = {v.attrib['type']: int(v.attrib['size']) for v in root.findall('system')}
    arena = systems['current']
    free = totals.get('fast', 0) + totals.get('rest', 0)
    return dict(source='malloc_info', arena_bytes=arena, arena_free_bytes=free,
                arena_used_estimate_bytes=max(0, arena-free), mmap_bytes=totals.get('mmap', 0),
                heaps=len(root.findall('heap')))


def _malloc_info(libc):
    fdopen, fclose, fflush = libc.fdopen, libc.fclose, libc.fflush
    fdopen.argtypes, fdopen.restype = [ctypes.c_int, ctypes.c_char_p], ctypes.c_void_p
    fclose.argtypes, fclose.restype = [ctypes.c_void_p], ctypes.c_int
    fflush.argtypes, fflush.restype = [ctypes.c_void_p], ctypes.c_int
    emit = libc.malloc_info
    emit.argtypes, emit.restype = [ctypes.c_int, ctypes.c_void_p], ctypes.c_int
    with tempfile.TemporaryFile() as file:
        fd = os.dup(file.fileno())
        stream = fdopen(fd, b'w')
        if not stream:
            os.close(fd)
            raise OSError('fdopen failed for allocator diagnostic')
        try:
            if emit(0, stream) or fflush(stream):
                raise OSError('malloc_info failed')
            file.seek(0)
            payload = file.read(2**20 + 1)
            if len(payload) > 2**20:
                raise ValueError('allocator XML exceeds 1 MiB diagnostic limit')
            return _parse_allocator_xml(payload)
        finally:
            fclose(stream)


def allocator_snapshot():
    started = time.perf_counter()
    result = dict(gc_counts=list(gc.get_count()), gc_thresholds=list(gc.get_threshold()),
                  gc_generations=gc.get_stats(), gc_garbage_objects=len(gc.garbage),
                  scope='glibc_only_not_all_native_allocators')
    try:
        libc = ctypes.CDLL(None)
        if hasattr(libc, 'mallinfo2'):
            fn = libc.mallinfo2
            fn.argtypes = []
            fn.restype = _Mallinfo2
            info = fn()
            result['glibc'] = dict(source='mallinfo2', arena_bytes=info.arena, arena_used_bytes=info.uordblks,
                                  arena_free_bytes=info.fordblks, mmap_bytes=info.hblkhd,
                                  mmap_regions=info.hblks, releasable_top_bytes=info.keepcost)
        else:
            result['glibc'] = _malloc_info(libc)
    except (AttributeError, OSError, ValueError, ET.ParseError) as error:
        result['unavailable'] = str(error)[:160]
    result['host_ms'] = (time.perf_counter() - started) * 1000
    return result
