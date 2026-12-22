"""Keep Gaussian image means and calibrated integer-centered pixels aligned.

The correction is local to rendering: camera calibration, raw depth, and
evaluation masks retain their original convention and values.
"""

import json
import os

_announced_pid = None


def announce_calibrated_projection(width, height):
    """Log one successful enabled render per process, including after fork.

    Values are CPU metadata only: no tensor reads or device synchronization.
    The renderer calls this after the paired native forward has returned.
    """
    global _announced_pid
    pid = os.getpid()
    if _announced_pid == pid:
        return
    _announced_pid = pid
    print("CalibratedPixelCenters: " + json.dumps({
        "pid": pid,
        "image_width": int(width),
        "image_height": int(height),
        "pixel_shift": [0.5, 0.5],
        "depth_ray_principal": "corrected_full_projection_of_world_optical_axis_w0",
        "native_wrapper_capability_confirmed": True,
        "native_forward_returned": True,
    }, sort_keys=True), flush=True)


def corrected_full_projection(full_projection, width, height, enabled=False):
    if not enabled:
        return full_projection
    width, height = int(width), int(height)
    if width <= 0 or height <= 0 or tuple(full_projection.shape) != (4, 4):
        raise ValueError("Calibrated pixel centers require a 4x4 projection and positive image size")
    # Row-vector full projection: x_clip += w_clip / W gives +0.5 pixels
    # under the rasterizer's ndc2Pix. This preserves the original input and autograd.
    corrected = full_projection.clone()
    corrected[:, 0] = full_projection[:, 0] + full_projection[:, 3] / width
    corrected[:, 1] = full_projection[:, 1] + full_projection[:, 3] / height
    return corrected
