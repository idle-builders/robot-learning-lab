"""RS05 body: the custom power boards sized from their components (T-qkhhnx).

The torso fit (rs05_fit.py, T-6857fs) placed the ten cells and every bought board, but not the custom parts at their
r33 planning sizes. This script designs those parts as boards from real component sizes and finds the smallest outline
each fits on, so the fit can place them:

  * every component is a rectangle at its datasheet size (source per part; a part without a published size is marked
    planning and says why);
  * the parts are packed on a candidate outline (maxrects, best short side) with 1.0 mm between courtyards, 1.5 mm to the
    board edge and a 6 x 6 mm keep-out at each corner for the carrier's M2 screw and spacer;
  * an outline passes when everything goes on and the parts cover at most COVER of the board (the rest is copper,
    vias and silkscreen: a planning allowance, not a routed board);
  * the board envelope is the outline x (PCB + tallest part + 1 mm).

Architecture against the T-56bwsw layout (shared clamp in place of local clamps):
  * BMS: the BQ76952 drives high-side N-FETs, so its CHG / DSG FETs are also the main switch, and its PCHG / PDSG
    P-FETs with a resistor are the precharge: r33's main/precharge board goes.
  * Distribution: one main fuse and one fuse per branch (4 RS05 limbs, the 3 regulator inputs, the supervisor feed) on one
    small board with the motor bulk capacitors. No reverse blockers: regenerated energy flows back into the pack through
    the closed CHG FET, so one central brake clamp replaces four.
  * Brake clamp: comparator + N-FET + a 50 W TO-220 resistor on a heatsink plate across the motor bus, always
    connected (it also works when the BMS opens on a full pack or the e-stop drops the main); plus the supervisor's
    always-on 5 V regulator (D36V28F5, fed before the main switch).
  * Supervisor: an RP2040-Zero on the brake clamp board, next to its 5 V regulator: e-stop (hard-wired to BQ76952
    DFETOFF and the limb regulators' EN), rail sequencing, I2C to the BQ76952, UART to the ROCK 4D. r33's 94 x 68 mm
    supervisor goes; as a board of its own it found no room once every board was in card guides (2026-12-21).
  * The torso has no 5 V compute rail: the ROCK 4D makes its 5 V in the head from the 12 V head feed (D24V50F5, the
    head the owner accepted, M-f78pta), so r33's D42V110F5 and its fuse go (2026-12-21).
  * Service disconnect: an XT60 cable pair (r33 XT90 target); charge port: XT30PW on the rear bracket (r33 target).

    .venv/bin/python -B robot/electronics/power/rs05_boards.py      # writes rs05-boards.json, layout drawings

Writes robot/electronics/power/rs05-boards.json (committed) and .cache/work/rs05-fit/boards/*.png (derived).
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RECORD = ROOT / "robot/electronics/power/rs05-boards.json"
WORK = ROOT / ".cache/work/rs05-fit/boards"
PCB = 1.6            # mm board thickness
GAP = 1.0            # mm between part courtyards
EDGE = 1.5           # mm from the board edge
CORNER = 6.0         # mm square keep-out per corner (hole centre 3 mm from both edges)
HOLE_D = 2.2         # mm clearance for the carrier M2 screw under a 3.5 mm OD spacer
COVER = 0.60         # parts may cover at most this share of the board

TI = "TI BQ76952 datasheet SLUSE13B, www.ti.com/lit/ds/symlink/bq76952.pdf"
INF = "Infineon BSC027N10NS5 datasheet, www.infineon.com/part/BSC027N10NS5"
BEL = "Bel Fuse 0679L datasheet (125 VDC, 250 mA-20 A, 6.10 x 2.54 x 2.54), www.belfuse.com/media/datasheets/products/circuit-protection/ds-cp-0679l-series.pdf"
EATON = "Eaton Bussmann 1025HC datasheet 10572 (20-40 A 72 VDC, 40-50 A body 12.4 x 4.5 x 2.7), www.farnell.com/datasheets/4810323.pdf"
NICHICON = "Nichicon UPW catalogue (63 V 470 uF 12.5 x 25), www.nichicon.co.jp/english/series_items/catalog_pdf/e-upw.pdf"
VISHAY = "Vishay LTO50 datasheet (50 W on heatsink, body 10.4 x 16.2 x 3.2, leads 12.7), www.vishay.com/docs/50050/lto50.pdf"
TLV = "TI TLV3012 datasheet (SOT-23-6 2.90 x 1.60 body), www.ti.com/lit/ds/symlink/tlv3012.pdf"
POLOLU_D36 = "Pololu D36V28F5 (3782) 0.7 x 0.8 x 0.345 in, www.pololu.com/product/3782/specs"
RP2040Z = "Waveshare RP2040-Zero 23.5 x 18 mm, www.waveshare.com/rp2040-zero.htm (thickness not stated: 4.5 mm planning)"
PLAN = "planning size (no maker part chosen yet)"
XH = "JST XH datasheet p.5 (2.5 mm pitch, 5.75 deep, 7.0 above the board), www.jst-mfg.com/product/pdf/eng/eXH.pdf"
PH = ("JST PH datasheet p.3 (2.0 mm pitch, 4.5 deep, 6.0 above the board; B2B 5.9 and B6B 13.9 long, so 2.0 per "
      "circuit + 1.9), www.jst-mfg.com/product/pdf/eng/ePH.pdf")
SI2325 = ("Vishay SI2325DS-T1-E3 (SOT-23, -150 V, the PCHG/PDSG FET on TI's BQ76952EVM, SLUUC33A), "
          "www.vishay.com/docs/73238/73238.pdf; the precharge resistor limits its current")

# Components: name -> (length, width, height mm, source). Heights include the part's own leads or connector body.
C = {
    "BQ76952": (9.0, 9.0, 1.2, TI + ": TQFP-48 PFB, 9.0 across the leads"),
    "NFET_100V": (5.1, 6.1, 1.1, INF + ": SuperSO8 5 x 6, 100 V, 2.7 mOhm"),
    "PFET_PCHG": (3.04, 2.64, 1.12, SI2325),
    "R2512": (6.4, 3.2, 0.7, PLAN + ": 2512 chip resistor (sense 1 mOhm / precharge)"),
    "R1206": (3.2, 1.6, 0.6, PLAN + ": 1206 chip resistor (cell balancing)"),
    "RC0603": (3.4, 0.9, 0.9, PLAN + ": one 0603 resistor and one 0603 capacitor side by side (cell filter, divider)"),
    "XH_11": (29.9, 5.75, 7.0, XH + ": B11B-XH-A, cell taps"),
    "XH_2": (7.4, 5.75, 7.0, XH + ": B2B-XH-A, NTC"),
    "PH_4": (9.9, 4.5, 6.0, PH + ": B4B-PH-K-S, I2C, ALERT, DFETOFF"),
    "PH_6": (13.9, 4.5, 6.0, PH + ": B6B-PH-K-S, regulator EN lines"),
    "PH_3": (7.9, 4.5, 6.0, PH + ": B3B-PH-K-S, UART to the ROCK 4D"),
    "PH_2": (5.9, 4.5, 6.0, PH + ": B2B-PH-K-S, e-stop"),
    "PAD_12AWG": (8.0, 5.0, 2.0, PLAN + ": solder pad and strain hole for a 12 AWG lead"),
    "PAD_18AWG": (5.0, 3.5, 1.5, PLAN + ": solder pad for an 18 AWG lead"),
    "FUSE_40A": (12.4, 4.5, 2.7, EATON + ": 1025HC40"),
    "FUSE_0679L": (6.1, 2.54, 2.54, BEL),
    "CAP_470U_63V": (25.0, 12.5, 12.5, NICHICON + ", laid flat"),
    "LTO50": (22.0, 10.4, 3.2, VISHAY + "; footprint with the leads bent down 5.8 mm from the body"),
    "TLV3012": (2.9, 2.8, 1.45, TLV + ", with leads"),
    "D36V28F5": (20.3, 17.8, 8.8, POLOLU_D36 + ", soldered flat on the clamp board"),
    "RP2040_ZERO": (23.5, 18.0, 4.5, RP2040Z),
    "SUPPORT": (6.0, 4.0, 1.0, PLAN + ": a cluster of small passives (decoupling, gate resistors, pull-ups)"),
}

BOARDS = [
    dict(name="BMS_10S_board", heatsink_mm=0.0, parts=[
        ("BQ76952", 1), ("NFET_100V", 4), ("PFET_PCHG", 2), ("R2512", 2), ("R1206", 10), ("RC0603", 11),
        ("XH_11", 1), ("XH_2", 2), ("PH_4", 1), ("PAD_12AWG", 3), ("SUPPORT", 4)],
         function="10S monitor and protection (cell OV/UV, OC, temperature), CHG/DSG high-side FETs as the main "
                  "switch (2 + 2 in parallel), PCHG/PDSG precharge, sense resistor, cell balancing"),
    dict(name="Distribution_board", heatsink_mm=0.0, parts=[
        ("FUSE_40A", 1), ("FUSE_0679L", 8), ("CAP_470U_63V", 2), ("PAD_12AWG", 6), ("PAD_18AWG", 5), ("SUPPORT", 1)],
         function="main fuse 40 A; branch fuses 20 A x 4 (RS05 R/L leg, R/L arm), 10 A x 3 (the three D42V110F12), "
                  "1 A x 1 (supervisor feed); motor bulk capacitance 2 x 470 uF 63 V"),
    # the supervisor sits on the brake clamp board next to its own 5 V regulator (T-qkhhnx, 2026-12-21): as a board of
    # its own it found no slot in the torso once every board was in card guides (rs05_fit.py carriers_planned)
    dict(name="Brake_clamp_supervisor_board", heatsink_mm=3.0, parts=[
        ("LTO50", 1), ("NFET_100V", 1), ("TLV3012", 1), ("RC0603", 4), ("D36V28F5", 1), ("PAD_12AWG", 2),
        ("PAD_18AWG", 2), ("RP2040_ZERO", 1), ("PH_2", 1), ("PH_4", 1), ("PH_3", 1), ("PH_6", 1), ("SUPPORT", 2)],
         function="motor-bus brake clamp (turn-on above 42 V, below 60 V) into a 50 W resistor on a 3 mm aluminium "
                  "plate; the RP2040 supervisor (e-stop, rail sequencing: EN of the three 12 V regulators, I2C to the "
                  "BQ76952, UART to the ROCK 4D) and its always-on 5 V regulator"),
]
CABLE_ITEMS = [
    dict(name="XT60_service_disconnect", size_mm=[40.7, 15.5, 8.1],
         source="AMASS XT60-M 20.50 + XT60-F 20.20 long, 15.50 x 8.10 (catalogue p.8, "
                "datasheet.lcsc.com/datasheet/pdf/266fd4de8ced439ab8f3a91fc5a49212.pdf); mated length taken as the "
                "sum (engagement not stated): conservative"),
    dict(name="XT30PW_charge_port", size_mm=[14.9, 13.3, 6.0],
         source="AMASS XT30PW-M 14.90 x 13.30 x 6.00 (same catalogue p.8), on the rear bracket, reached with the back shell off (owner 2026-12-21, M-m3b5bp)"),
]


def size_board(board):
    """Smallest-area outline (2 mm steps, aspect <= 2.5) whose layout passes."""
    area_parts = sum(C[k][0] * C[k][1] * n for k, n in board["parts"])
    best = None
    for L in range(20, 122, 2):
        for Wd in range(16, L + 1, 2):
            if L / Wd > 2.5 or L * Wd * COVER < area_parts or (best and L * Wd >= best[0] * best[1]):
                continue
            placed = layout_fixed_corners(board, float(L), float(Wd))
            if placed is not None:
                best = (L, Wd, placed)
    return best


def layout_fixed_corners(board, L, Wd):
    """Pack with the four corner keep-outs fixed: maxrects on the outline with the corners as pre-placed blocks."""
    inner_L, inner_W = L - 2 * EDGE + GAP, Wd - 2 * EDGE + GAP
    ck = CORNER - EDGE + GAP / 2
    rects = []
    for key, n in board["parts"]:
        l, w, _, _ = C[key]
        rects += [(l + GAP, w + GAP, f"{key}#{i}") for i in range(n)]
    # free space = outline minus the four corner squares, as maxrects free rectangles
    free = [(ck, 0.0, inner_L - 2 * ck, inner_W), (0.0, ck, inner_L, inner_W - 2 * ck)]
    out = []
    for w0, h0, key in sorted(rects, key=lambda r: -r[0] * r[1]):
        best = None
        for fx, fy, fw, fh in free:
            for w, h in ((w0, h0), (h0, w0)):
                if w <= fw + 1e-9 and h <= fh + 1e-9:
                    score = (min(fw - w, fh - h), max(fw - w, fh - h))
                    if best is None or score < best[0]:
                        best = (score, fx, fy, w, h)
        if best is None:
            return None
        _, x, y, w, h = best
        out.append((x, y, w, h, key))
        nxt = []
        for fx, fy, fw, fh in free:
            if x >= fx + fw or x + w <= fx or y >= fy + fh or y + h <= fy:
                nxt.append((fx, fy, fw, fh))
                continue
            if x > fx:
                nxt.append((fx, fy, x - fx, fh))
            if x + w < fx + fw:
                nxt.append((x + w, fy, fx + fw - x - w, fh))
            if y > fy:
                nxt.append((fx, fy, fw, y - fy))
            if y + h < fy + fh:
                nxt.append((fx, y + h, fw, fy + fh - y - h))
        free = [f for i, f in enumerate(nxt) if f[2] > 0 and f[3] > 0 and not any(
            j != i and f[0] >= g[0] - 1e-9 and f[1] >= g[1] - 1e-9 and f[0] + f[2] <= g[0] + g[2] + 1e-9 and
            f[1] + f[3] <= g[1] + g[3] + 1e-9 and (f != g or j < i) for j, g in enumerate(nxt))]
    return out


def draw(board, L, Wd, placed, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    fig, ax = plt.subplots(figsize=(6, 6 * Wd / L + 0.8))
    ax.add_patch(Rectangle((0, 0), L, Wd, fc="#2f6f4f", ec="k"))
    ck = CORNER
    for cx, cy in ((0, 0), (L - ck, 0), (0, Wd - ck), (L - ck, Wd - ck)):
        ax.add_patch(Rectangle((cx, cy), ck, ck, fc="#c9c9c9", ec="none"))
        ax.add_patch(plt.Circle((cx + ck / 2, cy + ck / 2), HOLE_D / 2, fc="white", ec="k"))
    for x, y, w, h, key in placed:
        k = key.split("#")[0]
        ax.add_patch(Rectangle((x + EDGE, y + EDGE), w - GAP, h - GAP, fc="#e8d9b0" if C[k][3].startswith(PLAN) else "#d8d8d0",
                               ec="k", lw=0.6))
        if (w - GAP) * (h - GAP) > 30:
            ax.text(x + EDGE + (w - GAP) / 2, y + EDGE + (h - GAP) / 2, k.replace("_", " "), ha="center", va="center",
                    fontsize=6)
    ax.set_xlim(-2, L + 2)
    ax.set_ylim(-2, Wd + 2)
    ax.set_aspect("equal")
    ax.set_title(f"{board['name']}: {L} x {Wd} mm (grey: datasheet size, tan: planning size)", fontsize=8)
    ax.set_xlabel(f"mm (M2 holes Ø{HOLE_D} mm)")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    rec = dict(schema="ape0.power.rs05-boards.v1", task="T-qkhhnx", fit="robot/electronics/power/rs05-fit.json",
               method="\n\n".join(__doc__.split("\n\n")[1:3]).strip(), architecture=__doc__.split("\n\n")[3].strip(),
               rules=dict(pcb_mm=PCB, gap_mm=GAP, edge_mm=EDGE, corner_keepout_mm=CORNER, hole_diameter_mm=HOLE_D, max_cover=COVER),
               components={k: dict(size_mm=list(v[:3]), source=v[3]) for k, v in C.items()}, boards=[],
               cable_items=CABLE_ITEMS)
    for b in BOARDS:
        best = size_board(b)
        if best is None:
            rec["boards"].append(dict(name=b["name"], fits=False))
            print(b["name"], "no outline found")
            continue
        L, Wd, placed = best
        hmax = max(C[k][2] for k, _ in b["parts"])
        env = [float(L), float(Wd), round(PCB + hmax + 1.0 + b["heatsink_mm"], 1)]
        area = sum(C[k][0] * C[k][1] * n for k, n in b["parts"])
        planning = sorted({k for k, _ in b["parts"] if C[k][3].startswith(PLAN)})
        rec["boards"].append(dict(name=b["name"], function=b["function"], outline_mm=[L, Wd], envelope_mm=env,
                                  parts=[dict(part=k, qty=n) for k, n in b["parts"]],
                                  parts_cover=round(area / (L * Wd), 2), planning_parts=planning,
                                  placement=[dict(part=key, x=round(x + EDGE, 1), y=round(y + EDGE, 1),
                                                  w=round(w - GAP, 1), h=round(h - GAP, 1)) for x, y, w, h, key in placed]))
        draw(b, L, Wd, placed, WORK / f"{b['name']}.png")
        print(f"{b['name']}: {L} x {Wd} mm, envelope {env}, parts cover {area / (L * Wd):.0%}, planning parts {planning}")
    RECORD.write_text(json.dumps(rec, indent=1) + "\n")


if __name__ == "__main__":
    main()
