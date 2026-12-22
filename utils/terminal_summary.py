"""Persist selected end-of-run terminal summaries with stable line breaks."""

import fcntl
import os
from pathlib import Path

from utils.output_utils import atomic_write_text


SUMMARY_FILENAME = "terminal_summary.txt"


def initialize_terminal_summary(save_dir):
    """Create an empty summary for this run, replacing any stale contents."""
    if not save_dir:
        return None
    path = Path(save_dir) / SUMMARY_FILENAME
    atomic_write_text(path, "")
    return path


def append_terminal_summary(save_dir, heading, lines=()):
    """Append one complete section without allowing processes to interleave it."""
    if not save_dir:
        return None

    path = Path(save_dir) / SUMMARY_FILENAME
    path.parent.mkdir(parents=True, exist_ok=True)
    section = [str(heading).rstrip()]
    section.extend(f"  {str(line).rstrip()}" for line in lines)
    payload = "\n".join(section) + "\n\n"

    with path.open("a", encoding="utf-8", newline="\n") as output:
        fcntl.flock(output.fileno(), fcntl.LOCK_EX)
        try:
            output.write(payload)
            output.flush()
            os.fsync(output.fileno())
        finally:
            fcntl.flock(output.fileno(), fcntl.LOCK_UN)
    return path


def pipeline_timing_lines(message):
    """Split a StageTimer report into readable field and per-stage lines."""
    before_stages, separator, stages = str(message).partition(
        " stages_s/pct/calls: "
    )
    lines = before_stages.split()
    if separator:
        lines.append("stages_s/pct/calls:")
        lines.extend(f"  {stage}" for stage in stages.split())
    return lines
