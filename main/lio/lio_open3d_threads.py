"""Optional OpenMP scope for the ordinary Open3D normals and ICP calls.

Parallel ICP changes reduction/correspondence order and is a numerical
experiment. Setting1 preserves the current process runtime without inspecting
or changing any pool. BLAS limits are never changed by this helper.
"""
from contextlib import contextmanager
import json


OPTION = 'lio_open3d_num_threads'
_ANNOUNCED = '_lio_open3d_threads_announced'


@contextmanager
def open3d_thread_scope(owner):
    requested = owner.config.get('Training', {}).get(OPTION, 1)
    if type(requested) is not int or requested < 1:
        raise ValueError('Training.' + OPTION + ' must be a positive integer')
    if requested == 1:
        # Do not import threadpoolctl, inspect native libraries, force CPU1 or
        # log on the default path. Other runtime_cpu_threads values stay valid.
        yield
        return
    try:
        from threadpoolctl import threadpool_info, threadpool_limits
    except ImportError as error:
        raise RuntimeError('Training.' + OPTION + ' > 1 requires threadpoolctl') from error
    announce = not getattr(owner, _ANNOUNCED, False)
    baseline = None
    if announce:
        baseline = sorted({item['num_threads'] for item in threadpool_info()
                           if item.get('user_api') == 'openmp'})
    # threadpool_limits restores each original library limit on both ordinary
    # and exceptional exits; user_api excludes BLAS from the active limit.
    with threadpool_limits(limits=requested, user_api='openmp'):
        yield
    if announce:
        setattr(owner, _ANNOUNCED, True)
        print('LIOOpen3DThreads ' + json.dumps(dict(
            requested=requested, outside_baseline_openmp_threads=baseline,
            numerical_parallel_icp=True), separators=(',', ':')), flush=True)
