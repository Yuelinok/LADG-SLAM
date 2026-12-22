"""Detect an exited mapping worker while the frontend awaits its reply.

Call only after checking that the frontend queue is empty, so an existing
backend_error packet retains its original traceback. No elapsed-time limit is
imposed on a live worker.
"""


def ensure_backend_alive(owner, frame):
    process = getattr(owner, '_backend_process', None)
    # Standalone frontend fixtures may not own a subprocess. slam.py installs
    # the real Process handle immediately after starting its worker.
    if process is None or process.is_alive():
        return
    raise RuntimeError(
        'SLAM backend exited before frontend completed: '
        'pid={}, exitcode={}, frame={}, pending_init={}, pending_keyframe={}, '
        'pending_nonkeyframe_mapping={}, pending_extra_mapping={}, '
        'pending_nonkeyframe_frame={}'.format(
            process.pid, process.exitcode, int(frame),
            bool(getattr(owner, 'requested_init', False)),
            int(getattr(owner, 'requested_keyframe', 0)),
            int(getattr(owner, 'requested_nonkeyframe_mapping', 0)),
            int(getattr(owner, 'requested_extra_mapping', 0)),
            int(getattr(owner, '_pending_nonkeyframe_mapping_wait_start_frame', -1))))
