"""The head skin's source shape (the one-piece primate head shell, `original_profile_head_skin_v23`) made from its parameters.

head_unit.py splits this skin into its front and back halves (neck.head-skin). It used to read the mesh motor-refit wrote
(artifacts/robot/body/motor-refit/parts/original_profile_head_skin_v23.npz), a generated file outside Git that a clean
checkout cannot make again (the storage rule in docs/operations/working-rules.md; T-j5fwzv). That mesh was this shell, as
robot/body/assembly/assemble_complete_fdm_body.py build_cute_ape_head_shell makes it, with one range notch from motor-refit
(motor_refit.py fix_range_contacts: combined__neck_yaw_to_pitch_link swept over neck_pitch, 4.6 mm3 at x -24.5..-22.2,
y 15.2..18.5, z 409.1..411.7). The notch lies wholly inside head_unit's neck opening (THROAT, z 370 to 425). Even the
outermost box corner gives (24.5/28)^2.4 + (12.5/30)^2.4 = 0.848 < 1. The opening is cut first, so the halves are the same from
the shell alone; every other vertex of motor-refit's mesh is a vertex of this one (checked 2026-12-22).

The code is build_cute_ape_head_shell's skin part, copied unchanged (its neck collar left out): the assembler is read by the
thigh, shoulder clevis and hip builders, and moving the function out of it would mark all of their components out of date.
Builds in about 6 s; deterministic (numpy, trimesh's Taubin smoothing, manifold3d booleans)."""
from __future__ import annotations

import math

import numpy as np
import trimesh


def head_skin() -> trimesh.Trimesh:
    """The closed head shell (mm, body frame): outer surface with its fine grooves, 1.65 mm wall, eye bores and collars, the
    neck bore through its underside."""
    import manifold3d as md

    def _sig(x: float) -> float:
        if x > 30.0:
            return 1.0
        if x < -30.0:
            return 0.0
        return 1.0 / (1.0 + math.exp(-x))

    def _smin(a: float, b: float, k: float = 0.10) -> float:
        h = max(k - abs(a - b), 0.0) / k
        return min(a, b) - h * h * k * 0.25

    n_u = 168
    n_v = 296
    u_grid = np.linspace(0.0, 1.0, n_u)
    v_grid = np.linspace(-np.pi, np.pi, n_v, endpoint=False)

    def _eval_surface(is_inner: bool, include_fine_grooves: bool = False) -> np.ndarray:
        pts = np.zeros((n_u, n_v, 3), dtype=np.float64)
        wall = 1.65 if is_inner else 0.0

        for iu, u in enumerate(u_grid):
            phi = u * np.pi
            c_phi = math.cos(phi)
            s_phi = math.sin(phi)

            for iv, v in enumerate(v_grid):
                cv = math.cos(v)
                sv = math.sin(v)

                pole_w = s_phi ** 0.65
                z_bot_v = 403.5 + pole_w * (8.0 * sv - 0.5 * (cv * cv))
                z_top_v = 500.0 + pole_w * (0.8 * sv - 0.4 * (cv * cv))
                if is_inner:
                    z_bot_v += wall
                    z_top_v -= wall

                zc_v = 0.5 * (z_top_v + z_bot_v)
                hz_v = 0.5 * (z_top_v - z_bot_v)
                vert_t = -math.copysign(abs(c_phi) ** 0.94, c_phi)
                z0 = zc_v + hz_v * vert_t
                h = vert_t

                if s_phi <= 1e-6:
                    rad_env = 0.0
                elif h >= 0.0:
                    rad_env = (max(0.0, 1.0 - (h ** 2.28))) ** 0.46
                else:
                    p_low = 3.60 + 0.55 * max(0.0, sv)
                    rad_env = (max(0.0, 1.0 - (abs(h) ** p_low))) ** (0.41 - 0.04 * max(0.0, sv))

                cheek_taper = 1.0 - 0.14 * _sig((416.0 - z0) / 6.5)
                rx = 54.4 * cheek_taper * rad_env

                occiput_swell = 1.0 + 0.09 * math.exp(-0.5 * ((z0 - 452.0) / 24.0) ** 2)
                ry_back = 45.6 * occiput_swell * rad_env

                forehead_swell = 1.0 + 0.10 * math.exp(-0.5 * ((z0 - 472.0) / 16.0) ** 2)
                jaw_front_tuck = 1.0 - 0.12 * _sig((410.0 - z0) / 6.5)
                ry_front = 36.2 * forehead_swell * jaw_front_tuck * rad_env

                corner_boost = 1.0 + (0.145 if sv < 0.0 else 0.095) * (cv * cv) * (sv * sv) * 4.0 * _sig((z0 - 416.0) / 4.5)

                if is_inner:
                    rx = max(0.0, rx - wall)
                    ry_back = max(0.0, ry_back - wall)
                    ry_front = max(0.0, ry_front - wall)

                x0 = rx * cv * corner_boost
                y_hemi = (ry_back * sv if sv >= 0.0 else ry_front * sv) * corner_boost
                yc_shift = 3.0 - 3.0 * _sig((434.0 - z0) / 10.0)
                y0 = yc_shift + y_hemi

                if sv < -0.04 and s_phi > 0.02:
                    front_w = max(0.0, -sv) ** 0.75

                    z_brow_x = 475.5 - 2.2 * math.exp(-0.5 * (x0 / 11.5) ** 2) - 0.0030 * (x0 ** 2)
                    z_cheek_x = 434.8 + 0.0020 * (x0 ** 2)
                    zc_eye = 0.5 * (z_brow_x + z_cheek_x)
                    hz_eye = max(6.0, 0.5 * (z_brow_x - z_cheek_x))
                    dx_e = abs(x0) / 39.8
                    dz_e = abs(z0 - zc_eye) / hz_eye
                    d_visor = (dx_e ** 3.5 + dz_e ** 3.3) ** (1.0 / 3.4)

                    z_muz_top = 436.5 + 9.0 * math.exp(-0.5 * (x0 / 15.5) ** 2) - 0.0035 * (x0 ** 2)
                    z_muz_bot = 395.5 + 1.5 * ((x0 / 28.0) ** 2)
                    zc_muz = 0.5 * (z_muz_top + z_muz_bot)
                    hz_muz = max(6.0, 0.5 * (z_muz_top - z_muz_bot))
                    wx_muz = 28.0 - 1.2 * _sig((z0 - 433.0) / 4.0)
                    dx_m = abs(x0) / wx_muz
                    dz_m = abs(z0 - zc_muz) / hz_muz
                    d_muzzle = (dx_m ** 3.1 + dz_m ** 3.0) ** (1.0 / 3.05)

                    d_mask = _smin(d_visor, d_muzzle, k=0.08)

                    in_visor = _sig((1.0 - d_visor) * 12.5) * _sig((z0 - z_muz_top + 0.8) / 1.6)
                    y_visor_target = -28.2 + 2.0 * ((x0 / 39.8) ** 2) + (wall if is_inner else 0.0)
                    y0 = y0 * (1.0 - 0.76 * in_visor * front_w) + y_visor_target * (0.76 * in_visor * front_w)

                    if d_muzzle < 1.35:
                        in_muz = _sig((1.01 - d_muzzle) * 10.0) * front_w
                        dz_lip = (z0 - 419.5) / 20.5
                        y_center_z = -45.2 + 7.4 * (dz_lip ** 2) + 2.0 * (dz_lip ** 3)
                        y_center_z -= 1.5 * math.exp(-0.5 * ((z0 - 438.5) / 3.6) ** 2) * math.exp(-0.5 * (x0 / 11.0) ** 2)
                        y_muz_target = y_center_z + 9.8 * (abs(x0 / (wx_muz + 1.2)) ** 2.2) + (wall if is_inner else 0.0)
                        y0 = y0 * (1.0 - in_muz) + min(y0, y_muz_target) * in_muz

                    if not is_inner and d_mask < 1.35:
                        brow_w = _sig((z0 - 433.0) / 3.0) * (1.0 + 0.45 * _sig((z0 - 462.0) / 5.0))
                        y0 -= 1.50 * brow_w * math.exp(-0.5 * ((d_mask - 1.05) / 0.08) ** 2) * front_w

                    d_sock = math.hypot(abs(x0) - 20.9, z0 - 456.0)
                    if not is_inner and d_sock < 12.5:
                        y0 -= 0.95 * math.exp(-0.5 * ((d_sock - 8.7) / 1.2) ** 2) * front_w

                    if not is_inner and include_fine_grooves:
                        if z0 < 437.5 and d_muzzle < 1.25:
                            crease = 1.40 * math.exp(-0.5 * ((d_muzzle - 1.00) / 0.052) ** 2) * _sig((436.5 - z0) / 1.8) * front_w
                            y0 += crease
                        if abs(x0) < 27.0 and abs(z0 - z_muz_top) < 2.2:
                            nb_groove = 0.85 * math.exp(-0.5 * ((z0 - z_muz_top) / 0.65) ** 2) * front_w
                            y0 += nb_groove

                        if abs(x0) < 19.8 and 407.5 < z0 < 418.0:
                            z_sm = 411.5 + 0.0042 * (x0 ** 2)
                            d_sm = abs(z0 - z_sm)
                            if d_sm < 1.5:
                                w_x = (1.0 - (abs(x0) / 19.8) ** 2) ** 0.75
                                y0 += 1.35 * math.exp(-0.5 * (d_sm / 0.42) ** 2) * w_x * front_w

                        if z0 > 444.0 and 1.05 < d_visor < 1.32:
                            cap_groove = 0.78 * math.exp(-0.5 * ((d_visor - 1.18) / 0.042) ** 2) * _sig((z0 - 445.0) / 2.0) * front_w
                            y0 += cap_groove
                        if z0 > 481.5 and abs(x0) < 1.4:
                            y0 += 0.62 * math.exp(-0.5 * (x0 / 0.38) ** 2) * _sig((z0 - 482.0) / 1.0) * front_w

                if not is_inner and include_fine_grooves and abs(cv) > 0.45:
                    side_w = ((abs(cv) - 0.45) / 0.55) ** 1.3
                    d_ear = math.hypot((y0 - 4.5) / 14.5, (z0 - 442.0) / 19.5)
                    if d_ear < 1.35:
                        ear_groove = -0.75 * math.exp(-0.5 * ((d_ear - 1.0) / 0.055) ** 2) * side_w
                        ear_flat = -0.35 * _sig((0.95 - d_ear) * 8.0) * side_w
                        x0 += math.copysign(ear_groove + ear_flat, x0)
                    if 404.0 < z0 < 423.0:
                        y_seam = -4.0 + 5.0 * ((z0 - 404.0) / 19.0)
                        d_jseam = abs(y0 - y_seam)
                        if d_jseam < 1.5:
                            x0 -= math.copysign(0.50 * math.exp(-0.5 * (d_jseam / 0.42) ** 2) * side_w, x0)

                pts[iu, iv] = [x0, y0, z0]
        return pts

    p_out_base = _eval_surface(is_inner=False, include_fine_grooves=False)
    p_out_grooves = _eval_surface(is_inner=False, include_fine_grooves=True)
    p_in = _eval_surface(is_inner=True, include_fine_grooves=False)

    def _pts_to_trimesh(pts: np.ndarray) -> trimesh.Trimesh:
        v_list = [pts[0, :, :].mean(axis=0)]
        for iu in range(1, n_u - 1):
            for iv in range(n_v):
                v_list.append(pts[iu, iv])
        north_idx = len(v_list)
        v_list.append(pts[-1, :, :].mean(axis=0))
        v_arr = np.asarray(v_list, dtype=np.float64)

        f_list = []
        for iv in range(n_v):
            iv_n = (iv + 1) % n_v
            f_list.append([0, 1 + iv_n, 1 + iv])
        for iu in range(1, n_u - 2):
            r0 = 1 + (iu - 1) * n_v
            r1 = 1 + iu * n_v
            for iv in range(n_v):
                iv_n = (iv + 1) % n_v
                f_list.append([r0 + iv, r0 + iv_n, r1 + iv_n])
                f_list.append([r0 + iv, r1 + iv_n, r1 + iv])
        r_last = 1 + (n_u - 3) * n_v
        for iv in range(n_v):
            iv_n = (iv + 1) % n_v
            f_list.append([r_last + iv, r_last + iv_n, north_idx])

        return trimesh.Trimesh(vertices=v_arr, faces=np.asarray(f_list, dtype=np.int64), process=False)

    tm_out_base = _pts_to_trimesh(p_out_base)
    tm_out_grooves = _pts_to_trimesh(p_out_grooves)
    groove_delta = np.asarray(tm_out_grooves.vertices, dtype=np.float64) - np.asarray(tm_out_base.vertices, dtype=np.float64)
    trimesh.smoothing.filter_taubin(tm_out_base, lamb=0.40, nu=-0.42, iterations=3)
    tm_out_base.vertices = np.asarray(tm_out_base.vertices, dtype=np.float64) + groove_delta
    trimesh.smoothing.filter_taubin(tm_out_base, lamb=0.32, nu=-0.34, iterations=1)
    mf_out = md.Manifold(md.Mesh64(np.asarray(tm_out_base.vertices, dtype=np.float64), np.asarray(tm_out_base.faces, dtype=np.uint64)))

    tm_in = _pts_to_trimesh(p_in)
    trimesh.smoothing.filter_taubin(tm_in, lamb=0.40, nu=-0.42, iterations=3)
    mf_in = md.Manifold(md.Mesh64(np.asarray(tm_in.vertices, dtype=np.float64), np.asarray(tm_in.faces, dtype=np.uint64)))

    mf_shell = mf_out - mf_in

    for sx in (-1.0, 1.0):
        eye_cyl = md.Manifold.cylinder(45.0, 7.8, 7.8, 64).rotate([-90.0, 0.0, 0.0]).translate([sx * 20.9, -60.0, 456.0])
        mf_shell = mf_shell - eye_cyl
        collar_out = md.Manifold.cylinder(11.0, 9.8, 9.8, 64).rotate([-90.0, 0.0, 0.0]).translate([sx * 20.9, -36.5, 456.0])
        collar_in = md.Manifold.cylinder(13.0, 7.8, 7.8, 64).rotate([-90.0, 0.0, 0.0]).translate([sx * 20.9, -37.5, 456.0])
        mf_shell = mf_shell + ((collar_out - collar_in) ^ mf_out)

    neck_cyl = md.Manifold.cylinder(28.0, 26.0, 26.0, 48).scale([1.04, 0.94, 1.0]).translate([-0.8, 3.5, 384.0])
    mf_shell = mf_shell - neck_cyl

    def _to_tm(mf: md.Manifold) -> trimesh.Trimesh:
        r = mf.to_mesh()
        return trimesh.Trimesh(
            vertices=np.asarray(r.vert_properties, dtype=np.float64)[:, :3].copy(),
            faces=np.asarray(r.tri_verts, dtype=np.int64).copy(),
            process=False,
        )

    return _to_tm(mf_shell)
