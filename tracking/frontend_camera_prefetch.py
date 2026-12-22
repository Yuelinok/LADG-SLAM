"""One-frame input preparation while the frontend waits for a backend reply.

The loader owns the stateful KITTI dataset until the future completes. Only
the frontend consumes the camera or interacts with its queues.
"""
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from threading import Event
import time


class FrontendCameraPrefetch:
    def __init__(self, load, count, context=nullcontext):
        self._load = load
        self._count = count
        self._context = context
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="kitti-camera")
        self._pending = None
        self._uid = None
        self._dataset_ready = None
        self.scheduled = 0
        self.consumed = 0
        self.load_s = 0.0
        self.join_s = 0.0
        self.finish_wait_s = 0.0
        self.prepared_s = 0.0

    def _prepare(self, uid, dataset_ready, prepare):
        started = time.perf_counter()
        try:
            with self._context():
                camera = self._load(uid)
        finally:
            dataset_ready.set()
        load_s = time.perf_counter() - started
        started = time.perf_counter()
        if prepare is not None:
            with self._context():
                prepare(camera)
        return camera, load_s, time.perf_counter() - started

    def start(self, uid, prepare=None):
        if not 0 <= uid < self._count:
            return
        if self._pending is not None:
            if self._uid != uid:
                raise RuntimeError("Cannot prefetch a second dataset frame before consuming the first")
            return
        self._uid = uid
        self._dataset_ready = Event()
        self._pending = self._pool.submit(self._prepare, uid, self._dataset_ready, prepare)
        self.scheduled += 1

    def wait_before_dataset_reads(self):
        # Sync/export can reread old sensor inputs. Preparing SAM2 uses only
        # the completed camera and can overlap those reads on the frontend.
        if self._dataset_ready is not None and not self._dataset_ready.is_set():
            started = time.perf_counter()
            self._dataset_ready.wait()
            self.join_s += time.perf_counter() - started

    def take(self, uid):
        if self._pending is None:
            return self._load(uid)
        if uid != self._uid:
            raise RuntimeError("Prepared camera UID does not match the next frontend frame")
        self.wait_before_dataset_reads()
        started = time.perf_counter()
        camera, elapsed, prepare_s = self._pending.result()
        self.finish_wait_s += time.perf_counter() - started
        self._pending = self._uid = self._dataset_ready = None
        self.consumed += 1
        self.load_s += elapsed
        self.prepared_s += prepare_s
        return camera

    def close(self):
        if self._pending is not None:
            self._pending.cancel()
        self._pool.shutdown(wait=True)
