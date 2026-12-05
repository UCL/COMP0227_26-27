"""Compare two lockstep_demo.py --dump files: report the first frame at which they differ.

    python compare_runs.py run1.npz run2.npz
"""

import sys

import numpy as np

a, b = (np.load(f) for f in sys.argv[1:3])
n = min(len(a["states"]), len(b["states"]))
same_pose = np.array([np.array_equal(a["poses"][i], b["poses"][i], equal_nan=True) for i in range(n)])
same_rest = (a["states"][:n] == b["states"][:n]) & (a["sizes"][:n] == b["sizes"][:n]).all(axis=1)
diff = np.flatnonzero(~(same_pose & same_rest))
if diff.size == 0:
    print(f"identical over {n} frames (poses bit for bit, states, keyframe and point counts)")
else:
    i = int(diff[0])
    d = np.nanmax(np.abs(a["poses"][i] - b["poses"][i]))
    print(f"first difference at frame {i} of {n}: pose {'same' if same_pose[i] else f'differs by up to {d:.3g}'}, "
          f"states {a['states'][i]} / {b['states'][i]}, (keyframes, points) {tuple(a['sizes'][i])} / {tuple(b['sizes'][i])}; "
          f"{diff.size} frames differ in all")
