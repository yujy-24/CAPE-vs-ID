"""4090 three-arm training entry for the C-line.

Swaps the official model class for AuxVJEPAPolicy (same file/loss logic,
one extra third loss term), then runs the OFFICIAL training main verbatim —
same argparse, same launcher flags, same data path, same packed-state
contract (the identity checks in train_vjepa_policy.main keep seeing the
original build_vjepa_policy; only the class it instantiates changes).

Usage on the 4090 (per docs/VJEPA_POLICY_REMOTE_RUN.md, entry swapped):
  source configs/recipes/libero.env (+ the local .env paths as in the
  repro run); then, from the release root:
    AUX_ARM={none|id|cape} AUX_LAM=<float> AUX_INIT_CKPT=<ckpt> \
    python /path/to/c_line/c_train_entry.py <same flags as repro>
  Control arm: AUX_ARM=none AUX_LAM=0 (predictor-init from the same ckpt).
Outputs: standard runs/ checkpoints; the saved "predictor" state includes
aux_head.* keys — strip them before serving (see eval notes in the log).
"""
import os
import sys

RELEASE = os.environ.get("VJEPA_POLICY_RELEASE")
if not RELEASE or not os.path.isfile(os.path.join(RELEASE, "scripts", "train_vjepa_policy.py")):
    raise SystemExit("Set VJEPA_POLICY_RELEASE to the pinned VJEPA-Policy checkout")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, RELEASE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(RELEASE, "scripts"))

os.environ.setdefault("AUX_ARM", "none")

import aux_policy  # noqa: E402  (imports release modules)
import vjepa_policy.models.vjepa_policy as _vp  # noqa: E402

_vp.VJEPAPolicy = aux_policy.AuxVJEPAPolicy  # class swap inside builder

from train_vjepa_policy import main  # noqa: E402  (official, unmodified)

if __name__ == "__main__":
    sys.argv[0] = "train_vjepa_policy.py"
    main()
