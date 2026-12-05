"""Run a Python product worker while classifying filesystem-capacity failures."""
from __future__ import annotations

import errno
import runpy
import sys
from typing import Sequence


STORAGE_EXHAUSTED_EXIT_CODE = 86


def main(argv: Sequence[str] | None = None) -> int:
    """Execute a Python module or file; reserve exit 86 for ENOSPC/EDQUOT."""
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) < 2 or args[0] not in {"--module", "--script"}:
        raise ValueError("worker runner requires --module NAME or --script PATH and its arguments")
    mode, target, *worker_args = args
    sys.argv = [target, *worker_args]
    try:
        if mode == "--module":
            runpy.run_module(target, run_name="__main__", alter_sys=True)
        else:
            runpy.run_path(target, run_name="__main__")
    except SystemExit as error:
        if error.code == STORAGE_EXHAUSTED_EXIT_CODE:
            return 1
        raise
    except OSError as error:
        if error.errno in {errno.ENOSPC, getattr(errno, "EDQUOT", -1)}:
            return STORAGE_EXHAUSTED_EXIT_CODE
        raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
