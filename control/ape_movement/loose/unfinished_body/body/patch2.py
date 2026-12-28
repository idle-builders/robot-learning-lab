p='control/wbc/worldmodel/plain_ape.py'; t=open(p).read()
def sub(a,b):
    global t
    assert t.count(a)==1,(t.count(a),a[:70]); t=t.replace(a,b)
sub('''def grip_hand(s,''','''_h, _q = np.linspace(0, 1, 6), np.arange(12) * math.pi / 6


def lying(a, b, lat, ra, rb, wa, wb, c, along, radius):
    """How cones (..., K, 3) lie against a rod or ball (points c (..., 3), directions along (..., 3), zero for a ball): (smallest gap from skin to surface, minus = cut this deep; degrees of the girth, or for a ball of
    the widest angle between two touching places, that skin within HOLD of the surface covers; the skin points and which of them touch)."""
    ax = b - a
    L = np.maximum(np.linalg.norm(ax, axis=-1, keepdims=True), 1e-6)
    ax = ax / L
    y = lat - ax * (lat * ax).sum(-1, keepdims=True)
    y = y / np.maximum(np.linalg.norm(y, axis=-1, keepdims=True), 1e-9)
    z = np.cross(ax, y)
    r, w = ra[:, None] + (rb - ra)[:, None] * _h, wa[:, None] + (wb - wa)[:, None] * _h  # K, 6
    mid = a[..., None, :] + (b - a)[..., None, :] * _h[:, None]
    skin = mid[..., None, :] + (r * w)[..., None, None] * np.cos(_q)[:, None] * y[..., None, None, :] + r[..., None, None] * np.sin(_q)[:, None] * z[..., None, None, :]
    c, u = c[..., None, None, :], along[..., None, None, :]
    v = mid - c
    v = v - u * (v * u).sum(-1, keepdims=True)
    d = np.linalg.norm(v, axis=-1)
    n = v / np.maximum(d, 1e-9)[..., None]
    deep = radius + r * np.sqrt((n * ax[..., None, :]).sum(-1)**2 + (w * (n * y[..., None, :]).sum(-1))**2 + (n * z[..., None, :]).sum(-1)**2) - d
    v = (skin - c[..., None, :])
    v = v - u[..., None, :] * (v * u[..., None, :]).sum(-1, keepdims=True)
    d = np.linalg.norm(v, axis=-1)
    on = np.abs(d - radius) < HOLD
    lead = on.shape[:-3]
    v, on, skin = v.reshape(*lead, -1, 3), on.reshape(*lead, -1), skin.reshape(*lead, -1, 3)
    gap = np.where(deep.max((-1, -2)) > 0, -deep.max((-1, -2)), np.abs(d - radius).min((-1, -2, -3)))
    n = v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)
    if not np.any(along):
        def widest(n, on):
            return np.degrees(np.arccos(np.clip((n[on] @ n[on].T).min(), -1, 1))) if on.any() else 0.
        cover = np.array([widest(x, k) for x, k in zip(n.reshape(-1, *n.shape[-2:]), on.reshape(-1, on.shape[-1]))]).reshape(lead)
        return gap, cover, skin, on
    e = np.where(np.abs(along[..., 2:]) < .9, [0, 0, 1.], [1., 0, 0])
    e = np.cross(along, e)
    e /= np.linalg.norm(e, axis=-1, keepdims=True)
    f = np.cross(along, e)
    k = (np.degrees(np.arctan2((n * f[..., None, :]).sum(-1), (n * e[..., None, :]).sum(-1))) // 5).astype(int) % 72
    seen = np.zeros((*lead, 72), bool)
    for i in range(72):
        seen[..., i] = (on & (k == i)).any(-1)
    twice, run, best = np.concatenate([seen, seen], -1), np.zeros(lead), np.zeros(lead)
    for i in range(144):  # longest stretch without skin
        run = np.where(twice[..., i], 0, run + 1)
        best = np.maximum(best, run)
    return gap, np.where(seen.any(-1), 360 - 5 * np.minimum(best, 72), 0.), skin, on


def grip_hand(s,''')
sub("OPEN, SHUT = ","HOLD = .01  # m between skin and what it holds that still counts as lying on it\nOPEN, SHUT = ")
sub("    back = min(radius * .9 + .3 * z['r'][1, 0], z['palm'] * .55) if how != 'hook' else -.15 * radius\n","    back = min(radius * BACK[0], z['palm'] * .55) if how != 'hook' else -max(z['fingers'][1, 0] - radius * BACK[1], .15 * radius)\n")
sub("def grip_hand(s,","BACK = .9, .9\n\n\ndef grip_hand(s,")
sub("        cone(m, j('wrist'), r['fore'][0], r['fore'][1], group=side + 'arm', part=side + 'arm', seg='fore')\n        hl =","        cone(m, j('wrist'), r['fore'][0], r['fore'][1] * (.80 if grips else 1), group=side + 'arm', part=side + 'arm', seg='fore')\n        hl =")
sub("J, extra)), r['fore'][1]):","J, extra)), r['fore'][1] * .80):")
open(p,'w').write(t)
