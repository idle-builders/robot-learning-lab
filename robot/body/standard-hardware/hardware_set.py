"""The body's hardware set (hardware-set.json) as items, and the match of a BOM line's spec against it.

  .venv/bin/python -B robot/body/standard-hardware/hardware_set.py     # print the set, one line per item

The BOM checks each declaration before merging lines. A definition takes its canonical fields from bom_line(id),
so every section spells a set item the same way."""
from __future__ import annotations

import json
from pathlib import Path

SET_FILE = Path(__file__).resolve().parent / "hardware-set.json"
KINDS = ("screw", "sleeve", "spacer", "nut", "washer", "insert", "threaded_sleeve", "pin", "spring", "bearing")


def load(path=SET_FILE):
    return json.loads(Path(path).read_text())


def items(hs=None):
    """Every item of the set: dict(id, name, kind, key, extra) where key is what a line's spec must carry to be the item and
    extra the further spec fields of its canonical line (the standard that names a sleeve's or insert's material for the FEM)."""
    hs = hs or load()
    out = []
    s = hs["screws"]
    for t, Ls in s["lengths_mm"].items():
        for L in Ls:
            out.append(dict(id=f"hw:{t}-x-{L:g}-{s['head'].replace(' ', '-')}", name=f"{t} x {L:g} {s['head']}", kind="screw",
                            key=dict(thread=t, family=s["family"], standard=s["head"], length_mm=L)))
    tb = hs["tubes"]
    for t, d in tb["sizes"].items():
        for L in tb["lengths_mm"]:
            od, id_ = d["outer_dia_mm"], d["inner_dia_mm"]
            out.append(dict(id=f"sleeve:{od:g}x{id_:g}x{L:g}", name=f"304 steel sleeve {od:g} x {id_:g} x {L:g} mm ({t})", kind="sleeve",
                            kinds=tb["kinds"], key=dict(outer_dia_mm=od, inner_dia_mm=id_, length_mm=L), extra=dict(standard=tb["standard"])))
    m4 = hs.get("rs05_output")
    if m4:                                               # the RS05's output flange: one M4 screw on one tube
        c, d = m4["screw"], m4["tube"]
        out.append(dict(id=f"hw:M4-x-{c['length_mm']:g}-{c['head'].replace(' ', '-')}", name=f"M4 x {c['length_mm']:g} {c['head']}", kind="screw",
                        key=dict(thread="M4", family=c["family"], standard=c["head"], length_mm=c["length_mm"])))
        od, id_, Lt = d["outer_dia_mm"], d["inner_dia_mm"], d["length_mm"]
        out.append(dict(id=f"sleeve:{od:g}x{id_:g}x{Lt:g}", name=f"304 steel sleeve {od:g} x {id_:g} x {Lt:g} mm (M4)", kind="sleeve", kinds=tb["kinds"],
                        key=dict(outer_dia_mm=od, inner_dia_mm=id_, length_mm=Lt), extra=dict(standard=tb["standard"])))
    n = hs["nuts"]
    for t, d in n["sizes"].items():
        out.append(dict(id=f"hw:{t}-hex-nut-{n['standard'].replace(' ', '-')}", name=f"{t} hex nut {n['standard']}", kind="nut",
                        key=dict(thread=t, standard=n["standard"])))
    w = hs["washers"]
    for t, d in w["sizes"].items():
        out.append(dict(id=f"hw:{t}-washer-{w['standard'].replace(' ', '-')}",
                        name=f"{t} washer {w['standard']} ({d['inner_dia_mm']:g} / {d['outer_dia_mm']:g} x {d['thickness_mm']:g})", kind="washer",
                        key=dict(inner_dia_mm=d["inner_dia_mm"], outer_dia_mm=d["outer_dia_mm"], thickness_mm=d["thickness_mm"])))
    sh = hs["shims"]
    for d in sh["sizes"]:
        dims = f"{d['inner_dia_mm']:g}x{d['outer_dia_mm']:g}x{d['thickness_mm']:g}"
        out.append(dict(id=f"shim:{sh['standard'].replace(' ', '')}-{dims}", name=f"{sh['standard']} stainless shim ring {dims.replace('x', ' x ')} mm",
                        kind="washer", key=dict(standard=sh["standard"], inner_dia_mm=d["inner_dia_mm"], outer_dia_mm=d["outer_dia_mm"],
                                                thickness_mm=d["thickness_mm"])))
    ins = hs["inserts"]
    for t, d in ins["sizes"].items():
        out.append(dict(id=f"insert:{t}x{d['length_mm']:g}-brass-heat-set", name=f"Brass knurled heat-set insert {t} x {d['length_mm']:g} mm",
                        kind="insert", key=dict(thread=t, length_mm=d["length_mm"], outer_dia_mm=d["outer_dia_mm"]), extra=dict(standard=ins["standard"])))
    p = hs["pins"]
    for d, Ls in p["lengths_mm"].items():
        for L in Ls:
            out.append(dict(id=f"pin:ISO2338-{d}x{L:g}", name=f"Dowel pin ISO 2338 {d} m6 x {L:g}", kind="pin",
                            key=dict(standard=p["standard"], outer_dia_mm=float(d), length_mm=L)))
    for k, d in hs["springs"]["sizes"].items():
        out.append(dict(id=f"spring:{k}", name=d["name"], kind="spring",
                        key=dict(inner_dia_mm=d["inner_dia_mm"], outer_dia_mm=d["outer_dia_mm"], label=d["label"])))
    b = hs["bearings"]
    for k, d in b["sizes"].items():
        dims = f"{d['inner_dia_mm']:g} x {d['outer_dia_mm']:g} x {d['length_mm']:g}"
        out.append(dict(id=f"bearing:{k}", name=f"Deep groove ball bearing {k} ({dims})", kind="bearing",
                        key=dict(standard=b["standard"], inner_dia_mm=d["inner_dia_mm"], outer_dia_mm=d["outer_dia_mm"], length_mm=d["length_mm"],
                                 label=f"{k} {dims}")))
    return out


def shops() -> dict:
    """{BOM line id: where to buy it} (hardware-shops.json)."""
    return json.loads(SET_FILE.with_name("hardware-shops.json").read_text())["items"]


def order(shop: dict, need: int) -> dict:
    """The cheapest order of at least `need` pieces in whole packs: dict(pieces, eur), without shipping."""
    p = int(shop["pack"])
    c = []
    for start, each in shop["eur_each_from"]:
        n = -(-max(need, start) // p) * p
        c.append((round(n * each, 2), n))
    eur, n = min(c)
    return dict(pieces=n, eur=eur)


def tube(thread: str, span: float) -> dict:
    """The set's sleeve tube for a span (mm) of a printed hole: the longest set length that is not longer than the span, one
    piece or two equal ones. `recess` = how far the tube's free end lies under the part's face (the head seats that deep in
    its counterbore); the builder shapes the part so the recess is what it wants (deeper counterbore, or the span moved
    onto a set length)."""
    tb = load()["tubes"]
    d = tb["sizes"][thread]
    c = [(round(span - n * L, 3), n, L) for n in (1, 2) for L in tb["lengths_mm"] if n * L <= span + 1e-6]
    if not c:
        raise ValueError(f"no set {thread} tube fits a {span:.3f} mm span (lengths {tb['lengths_mm']})")
    recess, n, L = min(c)
    return dict(thread=thread, od=d["outer_dia_mm"], id=d["inner_dia_mm"], length=L, pieces=n, recess=max(recess, 0.0), span=round(span, 3),
                line=f"sleeve:{d['outer_dia_mm']:g}x{d['inner_dia_mm']:g}x{L:g}")


def split(length: float) -> tuple:
    """The set tube lengths that stand end to end to exactly `length` mm: the fewest pieces, then the fewest kinds, then the longest first."""
    from itertools import combinations_with_replacement as combos
    Ls = sorted(load()["tubes"]["lengths_mm"], reverse=True)
    for n in range(1, 7):
        fits = [c for c in combos(Ls, n) if abs(sum(c) - length) <= 0.01]
        if fits:
            return tuple(float(x) for x in min(fits, key=lambda c: (len(set(c)), [-x for x in c])))
    raise ValueError(f"no set tubes add up to {length:g} mm (lengths {Ls})")


def pieces(p_in, p_out) -> list:
    """[(start, end)] of the set tubes standing end to end from p_in to p_out (split): what a builder models, one solid per bought tube."""
    d = [float(b) - float(a) for a, b in zip(p_in, p_out)]
    span = sum(x * x for x in d) ** 0.5
    at, out = 0.0, []
    for L in split(span):
        out.append(tuple(tuple(float(a) + x / span * t for a, x in zip(p_in, d)) for t in (at, at + L)))
        at += L
    return out


def bom_line(item_id: str, its=None) -> dict:
    """The canonical BOM line fields (line, name, spec) of a set item, for a
    definition's hardware entry."""
    it = next(x for x in (its or items()) if x["id"] == item_id)
    return dict(line=it["id"], name=it["name"], spec=dict(kind=it["kind"], **it["key"], **it.get("extra", {})))


def differs(line_id, entry, its) -> list:
    """The fields (name, spec) in which a definition's entry under a set item's id is not that item's
    canonical line; [] for an entry that is not under a set id. A spacer may declare kind spacer for a tube."""
    it = next((x for x in its if x["id"] == line_id), None)
    if it is None:
        return []
    want, bad = bom_line(line_id, its), []
    if entry.get("name") != want["name"]:
        bad.append("name")
    spec = dict(entry.get("spec") or {})
    if spec.get("kind") in it.get("kinds", [it["kind"]]):
        spec["kind"] = it["kind"]
    if set(spec) != set(want["spec"]) or not all(_same(spec[k], v) for k, v in want["spec"].items()):
        bad.append("spec")
    return bad


def _same(a, b):
    if isinstance(b, (int, float)) and not isinstance(b, bool):
        try:
            return float(a) == b
        except (TypeError, ValueError):
            return False
    return a == b


def match(spec, its):
    """The set item a spec is, or None."""
    k = (spec or {}).get("kind")
    for it in its:
        if k not in it.get("kinds", [it["kind"]]):
            continue
        if all(_same(spec.get(f), v) for f, v in it["key"].items()):
            return it
    return None


def check(line_id, entry, its, exceptions):
    """Return a finding kind and message for a single declaration, or None."""
    if line_id in exceptions:
        return None
    name = entry.get("name", line_id)
    spec = entry.get("spec") or {}
    if spec.get("kind") in KINDS:
        it = match(spec, its)
        if it is None:
            return ("hardware_outside_set",
                    f"{name}: outside the hardware set (robot/body/standard-hardware/hardware-set.json). Use a set item or ask the owner for an exception.")
        if it["id"] != line_id:
            return "hardware_spelling", f"{name}: the set's item is line {it['id']} ({it['name']})"
    bad = differs(line_id, entry, its)
    if bad:
        return ("hardware_spelling",
                f"{name}: {', '.join(bad)} differ from the hardware set. Take the fields from hardware_set.bom_line({line_id!r}).")
    return None


if __name__ == "__main__":
    for it in items():
        print(f"{it['kind']:7} {it['id']:32} {it['name']}")
