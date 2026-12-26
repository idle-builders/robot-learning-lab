"""Bore and seat sizes of the head carrier's inserts, shared with head_unit.py. The neck and head connector study this file
built is in Git history before 2026-12-25; its configured values stay in build_neck_head_connectors.bom.yaml."""
SEAT_FLOOR = 1.0       # material in front of the seat insert (its ledge); the screw's tip runs on through SEAT_TIP_BORE
SEAT_TIP_BORE = 3.4    # M3 clearance (ISO 273 medium) for the screw's tip past the insert
SKIN_TIP_BORE = 2.4    # M2 clearance for the skin screw's tip past the lug insert
