"""Power and bus layout for the RS05 body (T-56bwsw): 10 RobStride RS05 on a 10S pack, 14 Feetech bus servos on 12 V.

The figures below are the makers' own, each with its source; a figure no maker document gives is None and listed under
`unknown`. The current budget reads the joint loads of the RS05 body from the inverse-dynamics allocation study
(robot/actuators/rs05-fit: target-tape RMS and worst-motion RMS torque per joint group) until the RS05 simulation model
has torque traces; joints the study does not model (hand, neck) use the maker's rated value. Peaks are the makers'
peak and stall values. Writes the layout record and the block diagram:

    python3 robot/electronics/power/rs05_layout.py

Design draft: nothing here is bought, built or measured. See T-qkhhnx for board placement.
"""
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
OUT_JSON, OUT_SVG = HERE / 'rs05-layout.json', HERE / 'rs05-layout.svg'

# ---------------------------------------------------------------------------------------------------------------- sources
SRC = {
    'rs05_manual': 'RobStride RS05 User Manual (CAN 2.0, file 260713, v1.0 2025-11-25), github.com/RobStride/Product_Information,'
                   ' "Product Literature/RS05/RS05User Manual260713.pdf". Driver details cross-checked against the 260713'
                   ' Chinese manual (https://www.scribd.com/document/1100115634) and earlier 251112 English issue.',
    'rs05_protocol': 'RobStride EDULITE_A3, el_a3_sdk/docs/电机通信协议汇总.md (RS05 range for 0x7018 and 0x7026 timing)',
    'rs05_spec': 'RobStride Product Specification Document 2025-06-26, Robstride 05 page (files.seeedstudio.com/products/RobStride/),'
                 ' read 2026-12-19',
    'rs05_readme': 'github.com/RobStride/Product_Information README.md (figures from the 2026-07-13 spec), read 2026-12-19',
    'sts3250': 'Feetech STS3250 product specification A/0 2024-01-16 (artifacts/robot/actuators/interfaces/sources/feetech-sts3250-spec.pdf)',
    'st3215': 'Waveshare ST3215 Servo wiki (www.waveshare.com/wiki/ST3215_Servo) and SKU 22414 specifications at https://docs.waveshare.com/ST3215_Servo',
    'pololu_f12': 'Pololu D42V110F12, www.pololu.com/product/5677, read 2026-12-19',
    'pololu_head5': 'Pololu D24V50F5 (2851): 6-38 V in, 5 V 5 A typ, 17.8 x 20.3 x 8.8 mm, www.pololu.com/product/2851/specs,'
                    ' read 2026-12-21; the accepted head\'s local 5 V (M-f78pta)',
    'fit': 'robot/electronics/power/rs05-fit.json (torso, carriers_final) and rs05-head-fit.json (head), T-qkhhnx',
    'pololu_d24': 'Pololu D24V22F5, https://www.pololu.com/product/2858, read 2026-12-19',
    'p50b': 'Molicel INR-21700-P50B product page and data sheet, https://www.molicel.com/product/inr-21700-p50b/'
            ' and https://files.batteryjunction.com/frontend/files/molicel/DataSheets/MOLICEL-P50B-Updated-DataSheet.pdf',
    'rock4d': 'Radxa ROCK 4D docs: docs.radxa.com/en/rock4/rock4d (spec), .../hardware-use/pin-gpio, .../hardware-use/canbus, read 2026-12-19',
    'canable': 'canable.io (CANable 2.0), read 2026-12-19',
    'bus_adapter': 'Waveshare Bus Servo Adapter (A) schematic and ST3215 Serial Tool Usage,'
                   ' https://docs.waveshare.com/ST3215_Servo/Serial-Debugging-Tool-Use',
    'bq76952': 'TI BQ76952 product page, www.ti.com/product/BQ76952, read 2026-12-19',
    'boards': 'robot/electronics/power/rs05_boards.py and rs05-boards.json (T-qkhhnx): every part with its datasheet source',
    'battery': 'robot/electronics/power/battery.json (P50B: 15 Ah and 162 Wh for 3S3P = 5 Ah and 3.6 V per cell)',
    'motor_map': 'robot/model/motor-map/motor-map.json (r5-tier3, owner-locked 2026-11-08)',
    'body': 'artifacts/robot/body/rs05/assembly-parts-rs05.json (RS05 body manifest, branch rs05-rebuild)',
    'loads_legs': 'robot/actuators/rs05-fit/per-joint.json combo tier3-rs05-legs-shoulder (inverse dynamics, 59 target motions, 402 s tape)',
    'loads_elbow': 'robot/actuators/rs05-fit/elbow-motors.json row four+rs05 (tier3-rs05-legs-shoulder-elbow)',
    'deals': 'docs/research/actuators-power-and-electronics.md, deal survey 2026-12-06 and motor map prices',
    'r33': 'data/power-design-closeout-20261026/selection.json (selected power design r33, functions list)',
}

# ---------------------------------------------------------------------------------------------------------- maker figures
RS05 = {
    'rated_voltage_V': (48, 'rs05_manual 1.2 / 2.1'),
    'operating_voltage_V': ([15, 60], 'rs05_manual 1.2'),
    'max_allowed_voltage_V': (60, 'rs05_manual 2.1'),
    'overvoltage_fault_V': (60, 'rs05_manual 3.3.7 (fault bit3)'),
    'undervoltage_fault_V': (12, 'rs05_manual 3.3.7 (fault bit2)'),
    'rated_torque_Nm': (1.6, 'rs05_manual 1.2 (on a 70 x 70 mm aluminium heat sink, 100 rpm); README now lists 1.8 (rs05_readme)'),
    'peak_torque_Nm': (5.5, 'rs05_manual 1.3'),
    'no_load_speed_rpm': (480, 'rs05_manual 1.3, at 48 V'),
    'rated_output_power_W': (17, 'rs05_spec'),
    'no_load_phase_current_Arms': (0.14, 'rs05_manual 1.3'),
    'rated_phase_current_Apk': (2.4, 'rs05_manual 1.3 / 2.1'),
    'peak_phase_current_Apk': (11.0, 'rs05_manual 1.3 / 2.1'),
    'torque_constant_Nm_per_Arms': (0.94, 'rs05_manual 1.3 (output side; 1.6 N m at 2.4 Apk)'),
    'line_resistance_ohm': (2.72, 'rs05_spec'),
    'inductance_mH': (0.813, 'rs05_spec'),
    'back_emf_Vrms_per_krpm': (7.4, 'rs05_manual 1.3'),
    'standby_current_A': (0.018, 'rs05_manual 2.1 ("Standby power <= 18 mA")'),
    'winding_protection_C': (145, 'rs05_manual 1.3 (overload test constraint)'),
    'board_max_temperature_C': (135, 'rs05_manual 2.1'),
    'motor_thermistor_fault_C': (135, 'rs05_manual 260713 Chinese 3.3.7 bit 0'),
    'connector': ('AMASS XT30PB(2+2)-M (board), XT30(2+2)-F (lead): power and CAN in one plug', 'rs05_manual 2.3'),
    'can': ('CAN 2.0, extended 29-bit frames, 1 Mbps default (500k/250k/125k by command type 23); also MIT standard-frame'
            ' and CANopen, switched by command and a power cycle', 'rs05_manual 4.1 / 6'),
    'control_frame': ('type 1: one 8-byte frame per joint (angle, velocity, Kp, Kd, torque feed-forward); reply type 2'
                      ' (angle, velocity, torque, temperature, faults)', 'rs05_manual 4.1.2 / 4.1.3'),
    'active_report_ms': (10, 'rs05_manual 3.3.2 / 4.2.1 (type 2 report every 10 ms when on, off by default, min 10 ms)'),
    'can_timeout': ('canTimeout 0x7028: motor resets after no command for N/20000 s; 0 = off (default)', 'rs05_manual 3.3.6 / 4.1.14'),
    'termination': ('120 ohm per bus end; the maker names a DIP terminator on its USB-CAN tool, not on the motor', 'rs05_manual 3.1'),
    'regeneration': ('damping mode generates power: "requires power supply to prevent overvoltage"', 'rs05_manual 4.3.1'),
    'current_limit_param': ('limit_cur 0x7018: writable speed/position-mode phase-current setting. RS05 protocol table lists 0–11 A; the 260713'
                            ' Chinese manual register table lists 0–16 A. Driver maximum is 11 Apk.',
                            'rs05_protocol; rs05_manual 4.1.14 / 2.1'),
    'mass_g': (191, 'rs05_manual 1.4'),
}
SERVOS = {
    'sts3250': {'part': 'Feetech STS3250 (12 V, 50 kg cm, 1:345)', 'voltage_V': ([6, 12], 'sts3250 5-7'),
                'stall_torque_Nm': (4.9, 'sts3250 5-4 (50 kg cm)'), 'rated_torque_Nm': (1.57, 'sts3250 5-8 (16 kg cm)'),
                'idle_A': (0.024, 'sts3250 5-6'), 'no_load_A': (0.28, 'sts3250 5-3'), 'rated_A': (1.4, 'sts3250 5-9'),
                'stall_A': (4.2, 'sts3250 5-5'), 'bus': ('TTL half duplex, 38400 bps - 1 Mbps (1 Mbps default)', 'sts3250 7-2 / 7-4'),
                'connector': ('5264-3P (GND, Vcc, signal)', 'sts3250 6-7')},
    'c047': {'part': 'Waveshare ST3215 12 V (Feetech ST-3215-C047, SKU 22414, 30 kg cm)', 'voltage_V': ([6, 12.6], 'st3215'),
             'stall_torque_Nm': (2.94, 'st3215 (30 kg cm at 12 V)'), 'rated_torque_Nm': (0.980665, 'st3215 (10 kg cm at 12 V)'),
             'idle_A': (None, 'not stated by the maker'), 'no_load_A': (0.2, 'st3215'), 'rated_A': (0.9, 'st3215 (at 12 V)'),
             'stall_A': (2.7, 'st3215 (locked-rotor current)'), 'bus': ('TTL half duplex, 1 Mbps', 'st3215'),
             'connector': ('5264 / 2.54 mm 3-pin', 'st3215')},
}

# ------------------------------------------------------------------------------------------------- the body's actuators
# Joint group -> actuator on the RS05 body (body manifest; neck and hand from the motor map and hand.bom.yaml).
JOINTS = {
    'hip_pitch': 'rs05', 'knee': 'rs05', 'ankle_pitch': 'rs05', 'shoulder_pitch': 'rs05', 'elbow': 'rs05',
    'hip_roll': 'sts3250', 'shoulder_roll': 'sts3250', 'shoulder_yaw': 'sts3250',
    'hip_yaw': 'c047', 'ankle_roll': 'c047', 'hand_close': 'c047',
}
NECK = {'neck_yaw': 'c047', 'neck_pitch': 'c047'}

# Buses: per side one CAN line (the host taps it in the torso; ends terminated at the elbow and the ankle) and one
# servo line; the neck rides the right servo line.
CAN_BUSES = {
    'CAN-R': ['R_shoulder_pitch', 'R_elbow', 'R_hip_pitch', 'R_knee', 'R_ankle_pitch'],
    'CAN-L': ['L_shoulder_pitch', 'L_elbow', 'L_hip_pitch', 'L_knee', 'L_ankle_pitch'],
}
SERVO_BUSES = {
    'TTL-R': ['R_hip_roll', 'R_hip_yaw', 'R_ankle_roll', 'R_shoulder_roll', 'R_shoulder_yaw', 'R_hand_close', 'neck_yaw', 'neck_pitch'],
    'TTL-L': ['L_hip_roll', 'L_hip_yaw', 'L_ankle_roll', 'L_shoulder_roll', 'L_shoulder_yaw', 'L_hand_close'],
}
# 12 V rails, one regulator each (Pololu regulators are not paralleled).
RAILS_12V = {
    '12V-R': ['R_hip_roll', 'R_hip_yaw', 'R_ankle_roll', 'R_shoulder_roll', 'R_shoulder_yaw', 'R_hand_close'],
    '12V-L': ['L_hip_roll', 'L_hip_yaw', 'L_ankle_roll', 'L_shoulder_roll', 'L_shoulder_yaw', 'L_hand_close'],
    '12V-H': ['neck_yaw', 'neck_pitch', 'head'],
}
# RS05 power branches from the motor distribution (fused per limb, as the r33 four-limb-branch direction).
RS05_BRANCHES = {
    'R-leg': ['R_hip_pitch', 'R_knee', 'R_ankle_pitch'], 'L-leg': ['L_hip_pitch', 'L_knee', 'L_ankle_pitch'],
    'R-arm': ['R_shoulder_pitch', 'R_elbow'], 'L-arm': ['L_shoulder_pitch', 'L_elbow'],
}

# ---------------------------------------------------------------------------------------------------------------- pack
CELLS_S, CELL_NOM_V, CELL_AH = 10, 3.6, 5.0
PACK = {
    'cells': '10S1P Molicel INR-21700-P50B (one more cell than today\'s 3S3P)',
    'nominal_V': CELLS_S * CELL_NOM_V, 'full_V': CELLS_S * 4.2, 'low_V_assumed': CELLS_S * 3.0,
    'capacity_Ah': CELL_AH, 'energy_Wh': CELLS_S * CELL_NOM_V * CELL_AH,
    'cell_basis': SRC['p50b'] + '; 4.2 V charge voltage; 3.0 V per cell is the assumed loaded pack floor.',
    'cell_continuous_discharge_A': 60,
    'cell_continuous_discharge_cutoff_C': 80,
}
V_NOM, V_LOW, EFF_BUCK = PACK['nominal_V'], PACK['low_V_assumed'], 0.9  # buck efficiency assumed, not from Pololu's curve
HEAD_12V_W = {'sustained': 28, 'peak': 45}  # allocated at the head's 12 V input, from the r33 electronics reserve
SERVO_INPUT_V = {'12V-R': 12.0, '12V-L': 12.0, '12V-H': 12.0}


def side_free(joint):
    return joint[2:] if joint[:2] in ('R_', 'L_') else joint


def loads():
    """Per joint group: RMS torque over the actuator's rated torque on the whole target tape and on its worst motion."""
    combo = json.loads((ROOT / 'robot/actuators/rs05-fit/per-joint.json').read_text())['combos']['tier3-rs05-legs-shoulder']
    elbow = json.loads((ROOT / 'robot/actuators/rs05-fit/elbow-motors.json').read_text())['rows']['four+rs05']['elbow']
    out = {g: {k: v[k] for k in ('tape_rms_over_rated', 'worst_motion', 'worst_motion_rms_over_rated', 'peak_speed_rad_s')}
           for g, v in combo.items() if g != 'elbow'}
    out['elbow'] = {k: elbow[k] for k in ('tape_rms_over_rated', 'worst_motion', 'worst_motion_rms_over_rated', 'peak_speed_rad_s')}
    for g in out:
        out[g]['basis'] = 'loads_elbow' if g == 'elbow' else 'loads_legs'
    return out


def rs05_power_W(rms_over_rated, peak_speed):
    """DC input power of one RS05 at an RMS torque: copper loss (3 I^2 R_phase, R_phase = line R / 2) plus standby, and
    an upper bound on the mechanical share (RMS torque x the joint's peak speed)."""
    i = rms_over_rated * RS05['rated_phase_current_Apk'][0] / math.sqrt(2)
    copper = 1.5 * i * i * RS05['line_resistance_ohm'][0]
    standby = RS05['standby_current_A'][0] * V_NOM
    mech_max = rms_over_rated * RS05['rated_torque_Nm'][0] * peak_speed
    return copper + standby, copper + standby + mech_max


def rs05_peak_W():
    """One RS05 at its peak phase current (11 Apk) and at peak torque up to 16 rad/s (the 36 V speed to which the
    sidecar model keeps 5.5 N m, robot/model/dynamics/actuator-dynamics.json)."""
    i = RS05['peak_phase_current_Apk'][0] / math.sqrt(2)
    return 1.5 * i * i * RS05['line_resistance_ohm'][0] + RS05['peak_torque_Nm'][0] * 16.0


def servo_A(model, rms_over_rated):
    """Estimate moving current from the maker's no-load, rated and stall points at 12 V."""
    s = SERVOS[model]
    # The study normalized both servo curves at a third of stall torque.
    torque = rms_over_rated * s['stall_torque_Nm'][0] / 3.0
    rated_torque = s['rated_torque_Nm'][0]
    rated_current = s['rated_A'][0]
    if torque <= rated_torque:
        no_load = s['no_load_A'][0]
        return no_load + (rated_current - no_load) * torque / rated_torque
    stall_fraction = (torque - rated_torque) / (s['stall_torque_Nm'][0] - rated_torque)
    return rated_current + (s['stall_A'][0] - rated_current) * min(stall_fraction, 1.0)


def budget():
    ld = loads()
    rows = {}
    for joint_list in list(RAILS_12V.values()) + list(RS05_BRANCHES.values()):
        for j in joint_list:
            if j == 'head' or j in rows:
                continue
            g = side_free(j)
            act = JOINTS.get(g) or NECK.get(g)
            l = ld.get(g)
            if act == 'rs05':
                lo_c, hi_c = rs05_power_W(l['tape_rms_over_rated'], l['peak_speed_rad_s'])
                lo_w, hi_w = rs05_power_W(l['worst_motion_rms_over_rated'], l['peak_speed_rad_s'])
                rows[j] = {'actuator': 'rs05', 'rail': 'pack', 'basis': l['basis'],
                           'continuous_A': [round(lo_c / V_NOM, 3), round(hi_c / V_NOM, 3)],
                           'worst_motion': l['worst_motion'],
                           'worst_motion_A': [round(lo_w / V_NOM, 3), round(hi_w / V_NOM, 3)],
                           'peak_A': round(rs05_peak_W() / V_LOW, 2)}
            else:
                s = SERVOS[act]
                if l:
                    c, w, basis, wm = servo_A(act, l['tape_rms_over_rated']), servo_A(act, l['worst_motion_rms_over_rated']), l['basis'], l['worst_motion']
                else:  # hand and neck use published rated current
                    c = w = s['rated_A'][0]
                    basis, wm = 'st3215 rated current; joint absent from load study', None
                rows[j] = {'actuator': act, 'rail': '12V', 'basis': basis, 'continuous_A': round(c, 3),
                           'worst_motion': wm, 'worst_motion_A': round(w, 3), 'peak_A': s['stall_A'][0]}

    def rail_sum(names, key, idx=None):
        t = 0.0
        for n in names:
            if n == 'head':
                continue
            v = rows[n][key]
            t += v[idx] if isinstance(v, list) else v
        return t

    rails = {}
    for r, names in RAILS_12V.items():
        head = r == '12V-H'
        voltage = SERVO_INPUT_V[r]
        c = rail_sum(names, 'continuous_A') + (HEAD_12V_W['sustained'] / voltage if head else 0)
        w = rail_sum(names, 'worst_motion_A') + (HEAD_12V_W['sustained'] / voltage if head else 0)
        p = rail_sum(names, 'peak_A') + (HEAD_12V_W['peak'] / voltage if head else 0)
        regulator = 'Pololu D42V110F12, 9 A typical continuous at 42 V in'
        rails[r] = {'joints': names, 'nominal_V': voltage, 'continuous_A': round(c, 2),
                    'worst_motions_together_A': round(w, 2), 'all_at_stall_A': round(p, 2),
                    'regulator': regulator, 'pack_continuous_A': c * voltage / EFF_BUCK / V_NOM,
                    'pack_worst_motions_A': w * voltage / EFF_BUCK / V_NOM,
                    'pack_all_at_stall_demand_A': p * voltage / EFF_BUCK / V_LOW}
        if head:
            rails[r]['head_W'] = HEAD_12V_W
    branches = {}
    for b, names in RS05_BRANCHES.items():
        branches[b] = {'joints': names,
                       'continuous_A': [round(rail_sum(names, 'continuous_A', 0), 2), round(rail_sum(names, 'continuous_A', 1), 2)],
                       'worst_motions_together_A': [round(rail_sum(names, 'worst_motion_A', 0), 2), round(rail_sum(names, 'worst_motion_A', 1), 2)],
                       'all_at_peak_A': round(rail_sum(names, 'peak_A'), 1)}
    logic_W = 0.5  # assumed extra pack-side supervisor reserve; USB adapters draw from the head reserve
    pack_cont = [sum(b['continuous_A'][i] for b in branches.values()) + sum(r['pack_continuous_A'] for r in rails.values()) + logic_W / V_NOM
                 for i in (0, 1)]
    pack_worst = [sum(b['worst_motions_together_A'][i] for b in branches.values())
                  + sum(r['pack_worst_motions_A'] for r in rails.values()) + logic_W / V_NOM for i in (0, 1)]
    pack_peak = sum(b['all_at_peak_A'] for b in branches.values()) + sum(r['pack_all_at_stall_demand_A'] for r in rails.values()) + logic_W / V_LOW
    usable_Wh = PACK['energy_Wh'] * 0.8
    whole = {
        'continuous_A': [round(x, 2) for x in pack_cont],
        'continuous_W': [round(x * V_NOM, 1) for x in pack_cont],
        'runtime_h_at_continuous': [round(usable_Wh / (x * V_NOM), 2) for x in reversed(pack_cont)],
        'every_joint_on_its_worst_motion_A': [round(x, 1) for x in pack_worst],
        'all_rs05_at_peak_and_servos_at_stall_demand_A': round(pack_peak, 1),
        'per_cell_A': 'same as pack current (1P)',
        'notes': [
            'continuous: RMS torque over the whole 402 s target tape, every joint at once; the estimate spans copper loss + standby'
            ' (low) to that plus RMS torque x peak joint speed as an upper bound on mechanical power (high). Drive and transmission losses beyond this model are unmeasured.',
            'worst motion: each joint group\'s hardest target motion RMS, all at the same time: a stress sum, not one motion.',
            'Peak demand: all 10 RS05 at 11 Apk and 5.5 N m x 16 rad/s, all servos at catalog stall current and head at 45 W,'
            ' referred to a loaded 30 V pack. This is a simultaneous demand scenario. Delivered peak and duration depend on'
            ' converter, BMS, cell sag and fuse behavior.',
            'Servo estimates use the 12 V maker currents and omit current changes from speed and transients. Hand and neck'
            ' use 0.9 A rated each (43.2 W total at 12 V); they idle most of the time, so this is high.',
            'Runtime estimate uses 80% of nominal energy. Pack sag and thermal duty are unmeasured.',
            'instantaneous motion peaks (landing, quick crouch) are not in the RMS figures: the RS05 simulation model\'s torque'
            ' traces replace these numbers when that task has them.',
        ],
    }
    for rail in rails.values():
        for key in ('pack_continuous_A', 'pack_worst_motions_A', 'pack_all_at_stall_demand_A'):
            rail[key] = round(rail[key], 2)
    return rows, rails, branches, whole


def bus_timing():
    """Bus load per control cycle at 1 Mbps. CAN: 5 command + 5 reply extended frames per bus, 160 bits budgeted per frame,
    including stuffing and interframe spacing. Feetech: one sync write (8 + 8 n bytes), then a per-servo
    8-byte read and 22-byte reply for a 16-byte feedback window (robot/model/build/contracts.py). Wire time only."""
    can_frame_us = 160
    out = {}
    for b, j in CAN_BUSES.items():
        cyc = 2 * len(j) * can_frame_us
        out[b] = {'joints': j, 'cycle_us': cyc, 'load_at_50Hz': round(cyc * 50 / 1e6, 3),
                  'load_at_200Hz': round(cyc * 200 / 1e6, 3), 'max_rate_at_50pct_load_Hz': int(0.5e6 / cyc)}
    for b, j in SERVO_BUSES.items():
        n = len(j)
        cyc = (8 + (8 + 8 + 22) * n) * 10
        out[b] = {'joints': j, 'cycle_us': cyc, 'load_at_50Hz': round(cyc * 50 / 1e6, 3),
                  'load_at_200Hz': round(cyc * 200 / 1e6, 3), 'max_rate_at_50pct_load_Hz': int(0.5e6 / cyc),
                  'note': 'Return delay, line turnaround and USB/host scheduling add to this wire time.'}
    return out


PARTS = [  # item, qty, supplier/source, price, status
    ('RobStride RS05 joint module', 10, 'AIFitLab (RobStride reseller) / Seeed', '$103 at 5+, $110 at 1', 'deals'),
    ('Feetech STS3250 12 V', 6, 'AliExpress listing / OpenELAB', '$64.18 / $73.99', 'motor_map'),
    ('Waveshare ST3215 12 V (C047), SKU 22414', 8, 'Waveshare', '$16.99-21.99', 'st3215'),
    ('Molicel INR-21700-P50B cell', 10, 'unknown (no supplier recorded)', 'unknown', 'battery'),
    ('10S battery monitor, TI BQ76952 (3-16S)', 1, 'TI / distributors (on the custom BMS board, T-jj3wtm)', 'unknown', 'bq76952'),
    ('Pololu D42V110F12 12 V step-down (12-60 V in, 9 A typical continuous at 42 V), one per rail', 3, 'Pololu 5677', '$69.95', 'pololu_f12'),
    ('Pololu D24V50F5 5 V step-down for the ROCK 4D, in the head on the 12 V head feed (the accepted head)', 1, 'Pololu 2851', 'unknown', 'pololu_head5'),
    ('Pololu D36V28F5 supervisor 5 V (5.3-50 V in, replaces D24V22F5, max 36 V), on the brake clamp board', 1, 'Pololu 3782', 'unknown', 'boards'),
    ('CANable 2.0 USB-CAN (candleLight / gs_usb, CAN 2.0 1 Mbps)', 2, 'Openlight Labs store (canable.io)', 'not stated on the page', 'canable'),
    ('Waveshare Bus Servo Adapter (A), USB mode', 2, 'Waveshare', 'unknown', 'bus_adapter'),
    ('AMASS XT30(2+2)-F motor drops for the RS05 harness', 10, 'unknown', 'unknown', 'rs05_manual'),
    ('120 ohm CAN terminators at the elbow and ankle ends', 4, 'unknown', 'unknown', 'rs05_manual'),
    ('Bel Fuse 0679L SMD fuses (125 VDC): 20 A x 4 RS05 limbs, 10 A x 3 regulator inputs, 1 A supervisor feed', 8, 'Bel Fuse', 'unknown', 'boards'),
    ('Eaton Bussmann 1025HC40 main fuse (40 A, 72 VDC, 500 A interrupting)', 1, 'Eaton', 'unknown', 'boards'),
    ('AMASS XT60 cable pair as the service disconnect (r33: XT90); XT30PW-M charge port on the rear bracket, both reached with the back shell off (owner 2026-12-21)', 1, 'AMASS (LCSC)', '$0.59 + $0.38', 'boards'),
    ('Custom boards: BMS (BQ76952, CHG/DSG FETs as main switch, SI2325DS precharge), distribution, brake clamp with supervisor (RP2040-Zero)', 3, 'to make', 'unknown', 'boards'),
    ('Switched neck feed and head input protection', 1, 'unknown', 'unknown', 'r33'),
    ('Central motor-bus brake clamp: TLV3012 + BSC027N10NS5 + Vishay LTO50 50 W resistor on a heatsink plate, >42 V turn-on, <60 V', 1, 'TI / Infineon / Vishay', 'unknown', 'boards'),
]

CHANGES = [
    'Pack 3S3P (10.8 V, 9 cells, 162 Wh) -> 10S1P (36 V, 10 cells, 180 Wh): the joint study modeled a 36 V RS05 rail;'
    ' one pack and 12 V regulators instead of a second pack.',
    'BMS: the native 3S board is replaced by a 10S monitor (BQ76952 class) on the custom power board round (T-jj3wtm).',
    'Three regulated 12 V rails (right, left, head+neck) replace raw pack power for the bus servos. A D42V110F12 can reach'
    ' 12.36 V at +3 %, 0.36 V over the STS3250\'s 12 V rated input but under the 12.6 V a full 3S pack gave in the selected'
    ' design; measure the delivered voltage at the servo before first power-up (Codex review proposed an 11.5 V limb buck,'
    ' not kept: no named part).',
    'Neck: the XM335 functions (S18V20ALV x2, neck OV/current isolation, 0.1 ohm limiters, XM335 180 uF, neck clamps) go; the'
    ' neck is two ST3215 on 12V-H, as the motor map already says.',
    'Motor distribution keeps its four limb branches, now for the RS05 chains (R/L leg 3, R/L arm 2) at pack voltage; the draft'
    ' shares one clamp and two bulk capacitors across the four fused branches.',
    'Supervisor 5 V: D24V22F5 (max 36 V in) cannot run on 42 V; a D36V28F5 (5.3-50 V in) replaces it (T-qkhhnx).',
    'The r33 central 5 V D42V110F5 is dropped (T-qkhhnx, 2026-12-21): the head the owner accepted (M-f78pta) makes the ROCK'
    ' 4D\'s 5 V itself with a Pololu D24V50F5 on the protected 12 V head feed, and the torso had no room left for it.',
    'New: two CAN buses and two Feetech buses to the ROCK 4D over four USB ports (2 x CANable 2.0, 2 x Bus Servo Adapter);'
    ' the right-side pair sits in the head next to the ROCK 4D, the left-side pair in the torso (the head has room for one'
    ' pair, owner 2026-12-21: "Move them to the head"), so two USB cables run through the neck.',
    'Regeneration: the RS05 manual warns that back-driven motors need a supply that absorbs the energy. T-qkhhnx drops the'
    ' per-branch reverse blockers: regenerated energy returns to the pack through the closed CHG FET, and one central brake'
    ' clamp across the motor bus catches it when the pack is full or the BMS / e-stop opens the main.',
]

PROTECTION = [
    'Pack: 10S BMS (cell over/under voltage, over current, cell temperature) with the r33 charge-temperature interlock.',
    'Main: XT60 service disconnect; the BQ76952 CHG/DSG high-side FETs are the load switch, its PCHG/PDSG P-FETs with a'
    ' resistor the precharge; 40 A main fuse (1025HC40, 72 VDC). Interrupt capacity and time-current coordination with the'
    ' branch fuses are still to check against the pack short-circuit current.',
    'Each RS05 limb: a 20 A fuse (0679L, 125 VDC); shared 2 x 470 uF 63 V bulk on the distribution board. No reverse blockers'
    ' (T-qkhhnx): regenerated energy returns to the pack; one central brake clamp across the motor bus, always connected,'
    ' targets turn-on above 42 V. Margin below 60 V at each motor is unverified. Dump energy and resistor rating need the torque traces.',
    'Each low-voltage rail has branch protection. Specify overload duration and voltage droop separately from the'
    ' continuous regulator rating. Protect the head input and give the neck a separate switched feed from the same rail.',
    'Supervisor (r33 Power_supervisor): monitors pack voltage/current/temperatures, sequences rails and motor main, and'
    ' signals the host on a fault. A hardware e-stop drops the RS05 main, disables both limb servo rails and cuts the'
    ' switched neck feed while retaining head and supervisor power.',
    'Enable RS05 canTimeout for loss of commands. The phase-current setting is not a pack current limit. Impedance-mode'
    ' limit_cur behavior and coordinated peak durations require verification before setting a host or supervisor budget.',
]

COMPUTE = [
    'ROCK 4D (RK3576) host: its CAN controller (CAN1 on header pins 27/28 or 29/37) has CAN FD but no on-board transceiver;'
    ' it is the fallback for one bus. Two USB CAN adapters (gs_usb, SocketCAN) give two identical buses.',
    'Two Feetech TTL buses use Waveshare Bus Servo Adapter (A) in USB mode (jumper B). Run signal and ground from each adapter.'
    ' Feed servo V+ separately from its assigned rail, keeping the right limb and neck supplies isolated on TTL-R.'
    ' CAN uses a continuous twisted pair with short motor drops and common signal reference; disable host-tap termination.',
    'USB: the ROCK 4D has 2 x USB 3.0 and 2 x USB 2.0 Type-A; these four buses take all four. Whether the head needs a USB port'
    ' for anything else is open.',
    'Design cadence is 50 Hz (robot/model/timestep/README.md); evaluate 200 Hz as a stretch case. The host sends one'
    ' impedance command per RS05 per step and uses its reply with periodic active reports disabled. Keep mixed-servo'
    ' feedback at individual addressed reads until common sync-read support is confirmed.',
]


def svg(rows, rails, branches, whole, timing):
    W, H = 1180, 760
    e = []
    a = e.append
    a(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" font-family="Helvetica, Arial, sans-serif" font-size="12">')
    a('<rect width="100%" height="100%" fill="#fbfaf7"/>')
    a('<defs><marker id="ar" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8 z" fill="#555"/></marker></defs>')

    def box(x, y, w, h, title, lines=(), fill='#fff', stroke='#444'):
        a(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="6" fill="{fill}" stroke="{stroke}"/>')
        a(f'<text x="{x + 8}" y="{y + 17}" font-weight="bold">{title}</text>')
        for i, t in enumerate(lines):
            a(f'<text x="{x + 8}" y="{y + 33 + 14 * i}" fill="#333">{t}</text>')

    def line(x1, y1, x2, y2, col='#555', dash=None, wdt=1.6):
        d = f' stroke-dasharray="{dash}"' if dash else ''
        a(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{col}" stroke-width="{wdt}"{d} marker-end="url(#ar)"/>')

    a('<text x="20" y="28" font-size="17" font-weight="bold">APE0 RS05 body: power and bus layout (draft, T-56bwsw)</text>')
    a('<text x="20" y="46" fill="#555">Red: pack voltage (30-42 V). Orange: 12 V. Blue: CAN 2.0 1 Mbps. Green: Feetech TTL 1 Mbps. '
      'Currents: continuous (target tape) / simultaneous peak demand.</text>')
    pc = whole['continuous_A']
    box(20, 70, 230, 110, 'Pack 10S1P P50B', [f'{PACK["nominal_V"]:.0f} V nominal, 30-42 V', f'{PACK["capacity_Ah"]:.0f} Ah, {PACK["energy_Wh"]:.0f} Wh, 10 cells',
                                               f'continuous {pc[0]:.1f}-{pc[1]:.1f} A', f'peak demand {whole["all_rs05_at_peak_and_servos_at_stall_demand_A"]:.0f} A'], '#fde8e4')
    box(20, 200, 230, 120, 'BMS + supervisor', ['10S monitor BQ76952, FETs = main switch', 'precharge, XT30 charge port', 'RP2040 supervisor, D36V28F5 5 V',
                                                 'enables rails + motor switch'], '#f2f2f2')
    box(280, 70, 220, 110, 'Main', ['40 A fuse, XT60 disconnect', 'split head/actuator feeds', 'brake clamp on motor bus', 'e-stop cuts actuator feeds'], '#fde8e4')
    line(250, 125, 280, 125, '#c0392b')
    line(135, 180, 135, 200, '#777', '4 3')
    # motor distribution
    box(540, 70, 230, 150, 'Motor distribution (pack V)', [f'{b}: {len(v["joints"])} RS05, {v["continuous_A"][0]:.2f}-{v["continuous_A"][1]:.2f} A'
                                                           for b, v in branches.items()] + ['20 A fuse per branch', 'bulk 2 x 470 uF, one central clamp'], '#fde8e4')
    line(500, 125, 540, 125, '#c0392b')
    # regulators: fed from the main by a trunk on their left
    y0 = 250
    a('<polyline points="300,180 300,{0}" fill="none" stroke="#c0392b" stroke-width="1.6"/>'.format(y0 + 70 + 2 * 80 + 33))
    box(315, y0, 220, 50, 'Actuator rail controls', ['disable limb bucks / switch neck'], '#f2f2f2')
    line(250, 270, 315, 275, '#777', '4 3')
    for i, (r, v) in enumerate(rails.items()):
        y = y0 + 70 + i * 80
        label = 'D42V110F12'
        box(315, y, 200, 66, f'{r}: {label}', [f'{v["continuous_A"]:.2f} A continuous', f'{v["all_at_stall_A"]:.2f} A stall demand'], '#fff3e0')
        line(300, y + 33, 315, y + 33, '#c0392b')
    # RS05 chains
    cx = 820
    for i, (b, v) in enumerate(branches.items()):
        y = 70 + i * 62
        box(cx, y, 340, 52, f'RS05 {b}', [' - '.join(j.split('_', 1)[1].replace('_', ' ') for j in v['joints'])
                                          + f'   peak {v["all_at_peak_A"]:.0f} A'], '#fde8e4')
        line(770, 145, cx, y + 26, '#c0392b', wdt=1.2)
    # servo rails
    sy = 340
    for i, (r, v) in enumerate(rails.items()):
        y = sy + i * 80
        names = [n for n in v['joints']]
        parts = [n.split('_', 1)[1].replace('_', ' ') if n[:2] in ('R_', 'L_') else ('head 12 V endpoint' if n == 'head' else n.replace('_', ' '))
                 for n in names]
        box(cx, y, 340, 66, f'{r} ({len([n for n in names if n != "head"])} servos)', [', '.join(parts[:3]), ', '.join(parts[3:])], '#fff3e0')
        line(515, y0 + 103 + i * 80, cx, y + 33, '#e67e22', wdt=1.2)
    # compute
    box(540, 600, 230, 140, 'Compute: ROCK 4D (head)', ['head 12 V endpoint, D24V50F5 5 V', 'CAN-R + TTL-R adapters in the head,', '  CAN-L + TTL-L in the torso (USB)',
                                                         f'CAN-R/L: {timing["CAN-R"]["cycle_us"]} us per cycle', f'  {timing["CAN-R"]["load_at_50Hz"]*100:.0f} % at 50 Hz, {timing["CAN-R"]["load_at_200Hz"]*100:.0f} % at 200 Hz',
                                                         f'TTL-R: {timing["TTL-R"]["cycle_us"]} us, TTL-L {timing["TTL-L"]["cycle_us"]} us'], '#e8f0fb')
    a('<polyline points="515,537 532,537 532,575 600,575" fill="none" stroke="#e67e22" stroke-width="1.6"/>')
    line(600, 575, 600, 600, '#e67e22')
    for i in range(4):
        line(770, 640 + i * 6, cx, 95 + i * 62, '#2e6fd8', '5 3', 1.0)
    for i in range(3):
        line(770, 690 + i * 6, cx, sy + 45 + i * 80, '#27ae60', '5 3', 1.0)
    for k, t in enumerate(['CAN-R: R elbow, shoulder pitch | host tap in torso |', '  R hip pitch, knee, ankle pitch; both ends 120 ohm.',
                           'CAN-L: the same on the left.', 'TTL-R: right side 6 servos + neck 2. TTL-L: left 6.']):
        a(f'<text x="20" y="{600 + 16 * k}" fill="#333">{t}</text>')
    a('<text x="20" y="680" fill="#a33">Not measured: nothing here is bought, built or bench-tested.</text>')
    a('</svg>')
    return '\n'.join(e)


def main():
    rows, rails, branches, whole = budget()
    timing = bus_timing()
    record = {
        'schema': 'ape0.rs05-power-bus-layout.v1',
        'task': 'T-56bwsw',
        'status': 'draft for the owner; nothing bought, built or measured; board placement in T-qkhhnx',
        'sources': SRC,
        'rs05': {k: {'value': v[0], 'source': v[1]} for k, v in RS05.items()},
        'servos': {m: {k: ({'value': v[0], 'source': v[1]} if isinstance(v, tuple) else v) for k, v in s.items()} for m, s in SERVOS.items()},
        'actuators': {'rs05': 10, 'sts3250': 6, 'c047': 8, 'by_joint_group': JOINTS, 'neck': NECK},
        'pack': PACK,
        'buses': {'can': CAN_BUSES, 'servo': SERVO_BUSES, 'timing': timing},
        'rails_12V': rails,
        'rs05_branches': branches,
        'per_joint': rows,
        'whole_robot': whole,
        'protection': PROTECTION,
        'compute': COMPUTE,
        'changes_from_r33': CHANGES,
        'parts': [{'item': p, 'qty': q, 'supplier': s, 'price': pr, 'source': SRC[k]} for p, q, s, pr, k in PARTS],
        'unknown': [
            'P50B pulse current and duration in this pack (60 A continuous at 80 °C cutoff; simultaneous modeled demand exceeds it)',
            'XT30(2+2) power and signal pin ratings (AMASS site not readable)',
            'ST3215 C047 stopped idle current; Waveshare specifies moving no-load, rated and stall current',
            'RS05 DC supply current: RobStride gives phase currents only; DC figures here come from copper loss and power',
            'RS05 rated torque 1.6 N m (manual, 70 x 70 mm heat sink) against 1.8 N m (README, 2026-07-13 spec); inside a printed shell likely lower',
            'Feetech return delay setting and its effect on the TTL cycle',
            'CANable 2.0 and bus adapter prices; CANable 2.0 board size',
            'RS05 harness trunk and short drop implementation; each motor has one combined power/CAN port',
            'Limb buck supplier, transient output and overload behavior; head rail margin at neck stall plus head peak',
            'Shared clamp in place of branch reverse blockers and local clamps (owner 2026-12-21, M-m9wj6t). Check isolation and the path for'
            ' regenerated energy with an open branch fuse. Shared clamp pulse energy and thermal capacity unverified.',
            'Motion peak overlap, usable pack pulse envelope and coordinated fuse/BMS settings',
        ],
    }
    OUT_JSON.write_text(json.dumps(record, indent=1) + '\n')
    OUT_SVG.write_text(svg(rows, rails, branches, whole, timing) + '\n')
    print(json.dumps({'whole_robot': whole, 'rails_12V': {k: {kk: v[kk] for kk in ('continuous_A', 'worst_motions_together_A', 'all_at_stall_A')} for k, v in rails.items()},
                      'rs05_branches': branches, 'timing': {k: (v['cycle_us'], v['load_at_50Hz'], v['load_at_200Hz']) for k, v in timing.items()}}, indent=1))


if __name__ == '__main__':
    main()
