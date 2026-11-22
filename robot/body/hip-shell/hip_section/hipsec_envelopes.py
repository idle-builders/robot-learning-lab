"""What moves through each cut over the library poses (option independent): union of the section polygons of the right
leg's yaw-link, pitch-link, thigh and shin parts at the 151 library poses, per cut. Writes envelopes.pkl in the scratch folder.
Run like hipsec_measure.py (main checkout cwd, memguard)."""
import pickle
import sys
from pathlib import Path

import numpy as np
from shapely.ops import unary_union

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hipsec_lib as C  # noqa: E402


def main():
    body, parts = C.load()
    P = C.poses(body)
    cuts = list(C.CUTS)
    env = {c: {g: [] for g in ("yaw", "pitch", "thigh", "shin")} for c in cuts}
    # the parts stay in standing; sectioning a posed copy: transform the plane instead (cheaper: inverse-transform the cut)
    big = [n for n, p in parts.items() if p["side"] == "R" and p["group"] in env[cuts[0]]]
    for i, (name, fam, q) in enumerate(P):
        for n in big:
            p = parts[n]
            T = body.link_T(p["link"], q)
            m = p["mesh"].copy()
            m.apply_transform(T)
            for c in cuts:
                polys = C.section_polys(m, c)
                env[c][p["group"]] += [g.buffer(0.3) for g in polys]
        if i % 20 == 0:
            print(i, flush=True)
    out = {c: {g: unary_union(v) if v else None for g, v in d.items()} for c, d in env.items()}
    pickle.dump(out, open(C.SCRATCH / "envelopes.pkl", "wb"))
    print("done")


if __name__ == "__main__":
    main()
