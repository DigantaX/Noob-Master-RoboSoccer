"""training/common.py - paths.  The course arena (grid2v2/, baselines/, tools/) is expected at <repo>/arena."""
import os, sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARENA = os.environ.get("ARENA", os.path.join(REPO, "arena"))
for p in (os.path.join(REPO, "training"), REPO, ARENA):       # arena first, then the repo (teams/ is a namespace package)
    if p not in sys.path:
        sys.path.insert(0, p)
