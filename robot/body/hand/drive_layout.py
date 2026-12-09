"""The hand drive's layout in the right forearm (body frame, mm; the left side is the x mirror). One source for both builders that
place it: robot/body/hand/hand.py (lines, floating plate, spool, servo, screws) and robot/body/arm/stage4_y.py (the holes and
ear shelves in stage 4). Owner 2026-12-08/09 (T-zv3tby, M-jwv8dw, M-5cbnxa): the hand rests open and closes to a fist on one
Feetech STS3032; the line travel (about 13 mm) does not fit in the palm, so the floating plate that splits the pull runs in
stage 4's hollow column and the servo stands beside the column under the forearm cover (cover outer side 3.2 mm fuller).

  lines     each digit line leaves the paw through its exit sleeve, crosses the palm cavity to its LINE_HOLES sleeve in the
            wrist deck (the bend is on that steel), then rises straight through stage 4's floor to a corner of the plate
  plate     a floating triangle in the column: thumb line at one corner, each finger line at the other two, the main line at
            the weighted centre PLATE_MAIN = (2 thumb + front + back) / 4, so the thumb takes T/2 and each finger T/4 and every
            digit closes until it meets something (a 2D whiffletree: lift and two tilts)
  turn      the main line rises from the plate, wraps a steel pin across the column (REDIRECT) and runs out along +x through
            the column's outer wall (MAIN_HOLE) to the spool
  servo     STS3032 upside down beside the column (shaft down): the spool on its spline below it winds the main line; its
            ears rest on two shelves of stage 4 (EAR_SHELVES), M2 screws up from under them into nuts on the ears. Each ear's
            outer edge is cut back to EAR_TRIM_X: the cover rounds there
"""
from __future__ import annotations

# ---- lines through the wrist deck (palm_lower) and stage 4's floor: vertical holes, (x, y); they clear the wrist screws'
# twin-nut slots in stage 4's floor (>= 1.24 mm) and the press tip on the deck sleeves
LINE_HOLES = {"thumb": (128.3, -9.0), "finger_front": (135.0, -11.0), "finger_back": (140.3, 4.5)}   # the back one clear of the
# back cover nuts inside the column (y >= 7.75) and of the column's inner wall (x 142.9)
DECK_SLEEVE = (1.5, 1.05)               # 3.0 x 2.1 shop sleeve (M2 family) in the deck: the line bends on its steel rim
FLOOR_HOLE_R = 0.6                      # stage 4's floor: a plain 1.2 mm hole (the 0.5-0.6 line runs straight through it)

# ---- floating plate (2D whiffletree)
_t, _f, _b = LINE_HOLES["thumb"], LINE_HOLES["finger_front"], LINE_HOLES["finger_back"]
PLATE_MAIN = ((2 * _t[0] + _f[0] + _b[0]) / 4.0, (2 * _t[1] + _f[1] + _b[1]) / 4.0)
PLATE_T = 4.0                           # plate thickness (3.0 gave a p99 strength ratio of 1.08 at stall: the knot recesses left 1.8)
PLATE_Z0_OPEN = 147.4                   # plate underside at open: 0.58 over the front 178 cover screw (z 146.82 under it)
PLATE_LUG = {"thumb": 2.6, "finger_front": 2.6, "finger_back": 2.0, "main": 2.6}   # corner radii (the back one by the column's inner wall)

# ---- spool and servo (STS3032: 23 x 12 x 27.5, ears 32 x 1.5 with holes 28 apart at 20.5 from the case bottom, shaft 5.71 from
# one end; Feetech spec sheet A/0). Upside down: shaft face at SERVO_SHAFT_Z, case bottom at the top.
SPOOL_R = 3.95                          # groove radius (the main line's lever on the servo)
SPOOL_FLANGE_R = 5.0
LINE_Z = 167.3                          # height of the horizontal main line (spool groove, redirect pin top)
SERVO_X = (145.35, 157.35)              # 0.4 off the column's outer face (x 144.95)
SERVO_SHAFT = (151.35, PLATE_MAIN[1] - SPOOL_R)          # the main line runs along +x at y PLATE_MAIN[1], tangent to the spool
SERVO_Y = (SERVO_SHAFT[1] - 5.71, SERVO_SHAFT[1] - 5.71 + 23.0)
SERVO_SHAFT_Z, SERVO_TOP_Z = 170.0, 197.5                # stage 4's elbow bar starts at z 198.1 there
EAR_Z = (SERVO_TOP_Z - 20.5 - 1.5, SERVO_TOP_Z - 20.5)  # ear plate (1.5 thick)
SERVO_YC = 0.5 * sum(SERVO_Y)
EAR_HOLES = [(SERVO_SHAFT[0], SERVO_YC - 14.0), (SERVO_SHAFT[0], SERVO_YC + 14.0)]
EAR_Y = (SERVO_YC - 16.0, SERVO_YC + 16.0)
EAR_TRIM_X = 154.0                      # each ear's outer edge (+x) cut back to this x, 3.35 mm: the cover's inner skin rounds there
EAR_SHELF_T = 3.0                       # stage 4's shelves under the ears
EAR_SHELF_X1 = 153.8                    # shelves end 1 mm inside the cover's inner skin (it rounds toward the corners)
EAR_SHELF_R = 1.0                       # plan corner radius
EAR_SHELVES = [((141.0, EAR_Y[0] - 0.6, EAR_Z[0] - EAR_SHELF_T), (EAR_SHELF_X1, SERVO_Y[0], EAR_Z[0])),
               ((143.6, SERVO_Y[1], EAR_Z[0] - EAR_SHELF_T), (EAR_SHELF_X1, EAR_Y[1] + 0.6, EAR_Z[0]))]
EAR_SCREW = "M2x8 ISO 7380-1"           # up from under each shelf through it and the ear into an ISO 4032 M2 nut on the ear

# ---- the turn inside the column and the hole out to the spool
REDIRECT_R = 1.0                        # ISO 2338 2 m6 dowel across the column, pressed into its front and back walls
REDIRECT = (PLATE_MAIN[0] + REDIRECT_R, LINE_Z - REDIRECT_R)   # (x, z) of its axis (along y): the line wraps its top
REDIRECT_LEN = 28.0                      # 1.3-1.5 mm into each wall (outer faces y -17.15 / 11.4 at the pin)
MAIN_HOLE_R = 1.0                       # through the column's outer wall at (y PLATE_MAIN[1], z LINE_Z), along x
