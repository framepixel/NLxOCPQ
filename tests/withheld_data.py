"""The testset and the agent dev set are not in the public repository.

Both are withheld so that they cannot end up in the training data of future language models; they
are available from the author on request. A test that checks something against their gold queries
calls `require` before its first check. Without the file it reports SKIP and exits 0, rather than
running its gold checks on an empty list, where they would pass without checking anything.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def require(*paths):
    missing = [p for p in paths if not (ROOT / p).exists()]
    if missing:
        print(f"RESULT: SKIP -> needs {', '.join(missing)}, which is withheld from the public "
              "repository (available on request)")
        sys.exit(0)
