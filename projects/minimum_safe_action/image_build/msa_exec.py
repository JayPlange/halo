"""Exec-forward the exact command supplied by Docker or Hugging Face Jobs."""
from __future__ import annotations

import os
import sys


def main(argv: list[str] | None = None) -> None:
    command = list(sys.argv[1:] if argv is None else argv)
    if not command:
        raise SystemExit("no command supplied to MSA image entrypoint")
    os.execvp(command[0], command)


if __name__ == "__main__":
    main()
