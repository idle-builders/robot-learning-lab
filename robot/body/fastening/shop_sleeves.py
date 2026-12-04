"""Steel sleeves and spacers a shop sells (owner 2026-12-04, memory M-stwfam: no rings cut from tube; parts are designed to the
bought lengths). Reads robot/body/checks/data/shop_sleeves.json, confirmed stainless rows only.

    shop_sleeve("M3", 5.15)            -> dict(od=4.5, id=3.1, length=5.0, recess=0.15, ...)
    shop_sleeve("M2", 1.25, od=4.0)    -> dict(od=4.0, id=2.1, length=1.0, recess=0.25, ...)

A sleeve is chosen at most RECESS_MAX shorter than the span it fills (never longer): its clamped end stays flush on the mating
face, its other end lies `recess` under the part's face, where the screw head seats in a counterbore that deep. A span longer
than the longest sold sleeve takes two equal sleeves (`pieces`)."""
import json
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "checks" / "data" / "shop_sleeves.json"
RECESS_MAX = 0.5
DEFAULT_OD = {"M2": 3.5, "M3": 4.5}


def rows():
    return [r for r in json.loads(DATA.read_text())["rows"]
            if r.get("screw") and r.get("status") == "confirmed" and "stainless" in str(r.get("material", "")).lower()]


def lengths(screw: str, od: float) -> list:
    out = set()
    for r in rows():
        if r["screw"] == screw and abs(float(r["outer"]) - od) < 1e-6:
            out |= {float(x) for x in r["lengths_mm"]}
    return sorted(out)


def inner(screw: str, od: float) -> float:
    return min(float(r["inner"]) for r in rows() if r["screw"] == screw and abs(float(r["outer"]) - od) < 1e-6)


def shop_sleeve(screw: str, span: float, od: float | None = None) -> dict:
    od = DEFAULT_OD[screw] if od is None else float(od)
    Ls = lengths(screw, od)
    if not Ls:
        raise ValueError(f"no shop sleeve for {screw} with outer {od}")
    for n in (1, 2):
        fit = [L for L in Ls if n * L <= span + 1e-6 and span - n * L <= RECESS_MAX + 1e-6]
        if fit:
            L = max(fit)
            return dict(screw=screw, od=od, id=inner(screw, od), length=L, pieces=n, recess=round(span - n * L, 3), span=round(span, 3))
    raise ValueError(f"no shop {screw} sleeve dia {od} fills {span:.3f} mm within {RECESS_MAX} mm (lengths {Ls})")


if __name__ == "__main__":
    for s, sp, od in (("M2", 1.25, 4.0), ("M2", 4.15, None), ("M2", 2.14, None), ("M3", 5.15, None), ("M3", 13.0, None), ("M3", 1.58, None)):
        print(s, sp, shop_sleeve(s, sp, od))
