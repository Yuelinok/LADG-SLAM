"""Lazy spawn client for SAM2; the parent never imports Torch or SAM2 here."""
import copy
import multiprocessing as mp
import os
import queue
import threading
import time

import numpy as np


def _worker_main(config, requests, responses):
    # This function is the only production caller of the model adapter.
    try:
        import sys
        sys.dont_write_bytecode = True
        import torch
        from main.dynamic.sam2_runtime import build_predictor, runtime_report
        from main.dynamic.sam2_video_stream import SAM2VideoStream
        training = config.get("Training", {})
        torch.set_num_threads(max(1, int(training.get("sam2_worker_cpu_threads", 2))))
        predictor = build_predictor(config, kind="video")
        stream = SAM2VideoStream(predictor, config)
        responses.put({"type": "ready", "runtime": runtime_report()})
    except Exception as error:
        responses.put({"type": "startup_error", "error_type": type(error).__name__, "reason": str(error)})
        return
    while True:
        request = requests.get()
        operation = request.get("op")
        if operation == "close":
            return
        try:
            if operation == "reset":
                stream.reset()
                result = {"reset": True}
            elif operation in ("process", "refine_current"):
                tick = time.perf_counter()
                device = str(training.get("sam2_device", "cuda"))
                use_amp = device.startswith("cuda") and bool(training.get("sam2_bfloat16", True))
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    if operation == "process":
                        result = stream.process(request["rgb"], request["uid"], request["timestamp"], request["prompts"])
                    else:
                        result = stream.refine_current(request["uid"], request["timestamp"], request["prompts"])
                if device.startswith("cuda"):
                    torch.cuda.synchronize()
                result["stats"]["worker_inference_s"] = time.perf_counter() - tick
            else:
                raise ValueError("Unknown SAM2 worker operation")
            responses.put({"type": "result", "request_id": request["request_id"], "result": result})
        except Exception as error:
            # A failed frame must never preserve partially updated tracking state.
            stream.reset()
            responses.put({"type": "error", "request_id": request["request_id"],
                           "error_type": type(error).__name__, "reason": str(error)})


class SAM2Worker:
    """CPU-only synchronous protocol; timeout/error returns an empty result.

    Only this client's child process is terminated on failure/close. Failed
    startup is latched until reset so a missing model cannot stall every frame.
    """
    def __init__(self, config, *, _worker_target=None):
        training = config.get("Training", {})
        self.config = {"Training": copy.deepcopy({key: value for key, value in training.items()
                                                  if key.startswith("sam2_") or key == "use_sam2_dynamic"})}
        self._target = _worker_target or _worker_main
        self._owner = os.getpid()
        self._process = self._requests = self._responses = None
        self._sequence = 0
        self._failed = None
        self._closed = False
        self._last_frame = None
        self._lock = threading.RLock()
        self.runtime = None

    def __getstate__(self):
        return {"config": self.config, "target": self._target}

    def __setstate__(self, state):
        self.__init__(state["config"], _worker_target=state["target"])

    def _adopt(self):
        if self._owner != os.getpid():
            # A copied Dataset/client must never kill its original owner's child.
            self._owner = os.getpid()
            self._process = self._requests = self._responses = None
            self._failed, self._closed = None, False
            self._last_frame = None

    def _stop(self):
        process = self._process
        if process is not None and self._owner == os.getpid():
            if process.is_alive():
                try:
                    self._requests.put_nowait({"op": "close"})
                except (queue.Full, OSError, ValueError):
                    pass
                process.join(timeout=.25)
            if process.is_alive():
                process.terminate()
                process.join(timeout=1.)
            if process.is_alive() and hasattr(process, "kill"):
                process.kill()
                process.join(timeout=1.)
            if not process.is_alive():
                process.close()
        for channel in (self._requests, self._responses):
            if channel is not None:
                channel.cancel_join_thread()
                channel.close()
        self._process = self._requests = self._responses = None
        self._last_frame = None

    def _start(self):
        context = mp.get_context("spawn")
        self._requests, self._responses = context.Queue(1), context.Queue(1)
        self._process = context.Process(target=self._target,
                                        args=(self.config, self._requests, self._responses),
                                        name="sam2-worker", daemon=True)
        self._process.start()
        timeout = max(.01, float(self.config["Training"].get("sam2_startup_timeout_s", 90.)))
        try:
            response = self._responses.get(timeout=timeout)
        except queue.Empty:
            raise TimeoutError("SAM2 startup exceeded %.3fs" % timeout)
        if response.get("type") != "ready":
            raise RuntimeError("%s: %s" % (response.get("error_type", "StartupError"), response.get("reason", "startup failed")))
        self.runtime = response.get("runtime", {})

    def _request(self, payload):
        self._sequence += 1
        payload["request_id"] = self._sequence
        timeout = max(.01, float(self.config["Training"].get("sam2_timeout_s", 30.)))
        begin = time.perf_counter()
        try:
            self._requests.put(payload, timeout=timeout)
            remaining = max(.001, timeout - (time.perf_counter() - begin))
            response = self._responses.get(timeout=remaining)
        except queue.Empty:
            raise TimeoutError("SAM2 request exceeded %.3fs" % timeout)
        except queue.Full:
            raise TimeoutError("SAM2 input queue exceeded %.3fs" % timeout)
        if response.get("request_id") != self._sequence:
            raise RuntimeError("Stale SAM2 response rejected")
        if response.get("type") != "result":
            raise RuntimeError("%s: %s" % (response.get("error_type", "WorkerError"), response.get("reason", "inference failed")))
        return response["result"]

    def process(self, rgb_uint8, uid, timestamp, prompts):
        with self._lock:
            self._adopt()
            shape = list(getattr(rgb_uint8, "shape", ())[:2])
            base = {"uid": int(uid), "timestamp": float(timestamp), "shape": shape, "instances": {}}
            training = self.config["Training"]
            if not training.get("use_sam2_dynamic", False):
                base["stats"] = {"status": "disabled"}
                return base
            if self._closed or self._failed:
                base["stats"] = {"status": "fallback", **(self._failed or {"reason": "worker closed", "error_type": "Closed"})}
                return base
            try:
                if not isinstance(rgb_uint8, np.ndarray) or rgb_uint8.dtype != np.uint8 or rgb_uint8.ndim != 3 or rgb_uint8.shape[2] != 3:
                    raise ValueError("SAM2 requires a CPU HxWx3 uint8 RGB array")
                # Explicit copies prevent caller mutation while Queue's feeder
                # pickles. No Torch/CUDA object can enter the protocol.
                cpu_prompts = {int(source_id): {
                    "points": np.asarray(item.get("points", []), np.float32).reshape(-1, 2).copy(),
                    "labels": np.asarray(item.get("labels", []), np.int32).reshape(-1).copy(),
                    "refresh": bool(item.get("refresh", False)),
                } for source_id, item in prompts.items()}
                if len(cpu_prompts) > 1024:
                    raise ValueError("Too many SAM2 source objects in one request")
                if self._process is None:
                    self._start()
                tick = time.perf_counter()
                result = self._request({"op": "process", "rgb": np.ascontiguousarray(rgb_uint8).copy(),
                                        "uid": int(uid), "timestamp": float(timestamp), "prompts": cpu_prompts})
                if result.get("uid") != base["uid"] or result.get("timestamp") != base["timestamp"] or result.get("shape") != shape:
                    raise RuntimeError("SAM2 response frame identity mismatch")
                for source_id, item in result.get("instances", {}).items():
                    mask = item.get("mask")
                    if not isinstance(source_id, int) or not isinstance(mask, np.ndarray) or mask.dtype != bool or list(mask.shape) != shape:
                        raise RuntimeError("Invalid CPU SAM2 mask response")
                result.setdefault("stats", {})["request_wall_s"] = time.perf_counter() - tick
                if result["stats"].get("status") == "ok":
                    self._last_frame = (int(uid), float(timestamp), shape)
                return result
            except Exception as error:
                self._failed = {"reason": str(error), "error_type": type(error).__name__}
                self._stop()
                base["stats"] = {"status": "fallback", **self._failed}
                return base

    def refine_current(self, uid, timestamp, prompts):
        """Correct selected sources on the current worker frame without RGB IO."""
        with self._lock:
            self._adopt()
            shape = list(self._last_frame[2]) if self._last_frame is not None else []
            base = dict(uid=int(uid), timestamp=float(timestamp), shape=shape, instances={})
            if self._closed or self._failed:
                base["stats"] = {"status": "fallback", **(self._failed or {"reason": "worker closed", "error_type": "Closed"})}
                return base
            try:
                if not self.config["Training"].get("sam2_dynamic_refine_on_geometry_failure", False):
                    raise ValueError("SAM2 geometry-failure refinement is disabled")
                if (self._process is None or self._last_frame is None or
                        self._last_frame[:2] != (int(uid), float(timestamp))):
                    raise ValueError("SAM2 refinement frame identity mismatch")
                cpu_prompts = {int(source_id): {
                    "points": np.asarray(item.get("points", []), np.float32).reshape(-1, 2).copy(),
                    "labels": np.asarray(item.get("labels", []), np.int32).reshape(-1).copy(),
                    "refresh": True,
                } for source_id, item in prompts.items()}
                if not cpu_prompts or len(cpu_prompts) > 8:
                    raise ValueError("Invalid SAM2 refinement source count")
                tick = time.perf_counter()
                result = self._request(dict(op="refine_current", uid=int(uid),
                                            timestamp=float(timestamp), prompts=cpu_prompts))
                if (result.get("uid") != base["uid"] or result.get("timestamp") != base["timestamp"]
                        or result.get("shape") != shape):
                    raise RuntimeError("SAM2 refinement response frame identity mismatch")
                for source_id, item in result.get("instances", {}).items():
                    mask = item.get("mask")
                    if (not isinstance(source_id, int) or not isinstance(mask, np.ndarray)
                            or mask.dtype != bool or list(mask.shape) != shape):
                        raise RuntimeError("Invalid CPU SAM2 refinement mask response")
                result.setdefault("stats", {})["request_wall_s"] = time.perf_counter() - tick
                return result
            except Exception as error:
                self._failed = {"reason": str(error), "error_type": type(error).__name__}
                self._stop()
                base["stats"] = {"status": "fallback", **self._failed}
                return base

    def reset(self):
        with self._lock:
            self._adopt()
            self._failed, self._closed = None, False
            self._last_frame = None
            if self._process is not None:
                try:
                    self._request({"op": "reset"})
                except Exception:
                    self._stop()

    def close(self):
        with self._lock:
            self._adopt()
            self._closed = True
            self._stop()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
