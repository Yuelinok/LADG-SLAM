"""Checked, atomic output writes: failed writes never replace a valid file."""

import errno
import os
from pathlib import Path
import shutil
import tempfile

import cv2


def atomic_write_bytes(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=path.parent, prefix=f".{path.name}.", delete=False
        ) as output:
            temporary = output.name
            if output.write(data) != len(data):
                raise OSError(errno.EIO, "Short output write", str(path))
            output.flush()
        os.replace(temporary, path)
        temporary = None
    finally:
        if temporary is not None:
            try:
                os.unlink(temporary)
            except FileNotFoundError:
                pass


def atomic_write_text(path, text):
    atomic_write_bytes(path, text.encode("utf-8"))


def atomic_write_image(path, image):
    # imwrite() can return False after printing libpng errors. Encoding first
    # lets normal file writes report ENOSPC and keeps partial PNGs private.
    success, encoded = cv2.imencode(Path(path).suffix, image)
    if not success:
        raise OSError(errno.EIO, "Image encoding failed", str(path))
    atomic_write_bytes(path, memoryview(encoded).cast("B"))


def atomic_copy_file(source, path):
    path = Path(path)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as output:
            temporary = output.name
        shutil.copyfile(source, temporary)
        os.replace(temporary, path)
        temporary = None
    finally:
        if temporary is not None:
            os.unlink(temporary)
