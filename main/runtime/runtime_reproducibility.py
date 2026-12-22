"""Optional process-local repeatability controls for ordinary slam.py runs.

No configured options means no library imports, RNG/environment changes or log.
Deterministic cuDNN does not make CUDA atomic operations bit-exact. Mapper-owned
Random/default_rng instances retain Backend.Mapping.seed independently.
"""
import json
from numbers import Integral


_THREADPOOL_LIMITER = None


def _integer(value, name, minimum, maximum):
    if (isinstance(value, bool) or not isinstance(value, Integral)
            or not minimum <= value <= maximum):
        raise ValueError(f'Training.{name} must be an integer in [{minimum}, {maximum}] or None')
    return int(value)


def configure(config, role):
    """Apply explicit controls in this process; return the small logged record.

    Seed uses a nonnegative signed 32-bit range shared by Open3D and NumPy.
    Thread limits update already-loaded native pools and the three standard
    environment variables inherited by later spawned processes.
    """
    cfg = config.get('Training', {}) or {}
    seed, threads = cfg.get('runtime_seed'), cfg.get('runtime_cpu_threads')
    if seed is None and threads is None:
        return None
    # Validate the complete request before changing any process state.
    if seed is not None:
        seed = _integer(seed, 'runtime_seed', 0, 2**31 - 1)
    if threads is not None:
        threads = _integer(threads, 'runtime_cpu_threads', 1, 2**31 - 1)
    if not isinstance(role, str) or not role.strip():
        raise ValueError('Runtime reproducibility role must be a nonempty string')

    import os
    import torch
    if threads is not None:
        try:
            from threadpoolctl import threadpool_limits
        except ImportError as error:
            raise RuntimeError('Training.runtime_cpu_threads requires threadpoolctl') from error
        for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
            os.environ[name] = str(threads)
        torch.set_num_threads(threads)

    open3d_status, cuda_seeded = 'not_requested', False
    if seed is not None:
        import random
        import numpy as np
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        cuda_seeded = bool(torch.cuda.is_available())
        if cuda_seeded:
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        try:
            import open3d as o3d
        except ImportError:
            open3d_status = 'unavailable'
        else:
            seed_open3d = getattr(getattr(getattr(o3d, 'utility', None), 'random', None), 'seed', None)
            if callable(seed_open3d):
                seed_open3d(seed)
                open3d_status = 'seeded'
            else:
                open3d_status = 'seed_api_unavailable'

    if threads is not None:
        # Open3D can load additional native pools, so apply this after imports.
        # Keep the limiter alive; this is a process setting, not a with-block.
        global _THREADPOOL_LIMITER
        _THREADPOOL_LIMITER = threadpool_limits(limits=threads)
    record = dict(role=role, seed=seed, cpu_threads=int(torch.get_num_threads()),
        requested_cpu_threads=threads, open3d=open3d_status, cuda_seeded=cuda_seeded,
        cuda_atomic_bitexact_guaranteed=False)
    print('RuntimeReproducibility ' + json.dumps(record, separators=(',', ':')), flush=True)
    return record
