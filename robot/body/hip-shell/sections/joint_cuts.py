"""Which parts make the bare hip skeleton (assumption A-01), for leg/fast_check.py. The cut sheets this file drew (Idle
T-czv2d8) are in Git history before 2026-12-25.
"""
import sys
from pathlib import Path


HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent))
import kit  # noqa: E402


ARM_LINKS = ("shoulder", "elbow", "arm", "wrist", "finger", "palm", "hand", "neck", "head")


def skeleton_parts(body):
    """Assumption A-01: the bare skeleton = every hip-region part except body shells and covers, fasteners and
    hardware (kit._hip_parts), and the arms and head (they move on their own; their clearance is a separate check)."""
    return {n: p for n, p in kit._hip_parts(body).items()
            if p.get("role") != "body_shell" and not any(k in p["owning_link"].lower() for k in ARM_LINKS)}
