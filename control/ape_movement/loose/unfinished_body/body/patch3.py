p='control/wbc/worldmodel/plain_ape.py'; t=open(p).read()
def sub(a,b,n=1):
    global t
    assert t.count(a)==n,(t.count(a),a[:70]); t=t.replace(a,b)
sub("W, M = K + F @ [-.62 * s['foot'], 0, z['thick']], K","W, M = K + F @ [-.62 * s['foot'], 0, .10 * s['foot']], K")
sub("        q0 = M + d * z['root'][0] + t * z['root'][1]\n        th, sp","        q0 = root_of(z, M, d, n, t)\n        th, sp")
sub("z['tr'][[j]] * (.62 if j == 0 else 1), ","z['tr'][[j]], ")
sub("    q = M + d * z['root'][0] + t * z['root'][1]\n","    q = root_of(z, M, d, n, t)\n")
sub("def paw_pose(s,",'''def root_of(z, M, d, n, t):
    """Where the thumb or big toe begins, no deeper towards the held thing than the palm's own skin."""
    return M + d * z['root'][0] + t * z['root'][1] - n * max(z['tr'][0] - z['thick'], 0)


def paw_pose(s,''')
sub('''        out.append((W + d * .02 * s['foot'], W + d * length * .55 - n * thick * .25, .100 * s['foot'], thick * 1.30, t, 1.05, half * .78 / thick / 1.30))
        out.append((W + d * length * .55 - n * thick * .25, M - d * thick * .4, thick * 1.30, thick, t, half * .78 / thick / 1.30, half / thick))
        out.append((W + d * length * .2 - t * half * .4, M - d * length * .2 - t * half * .6, thick * .9, thick * .85, t, 1., 1.))''',
'''        e = (M - W) / length
        out.append((W, W + e * length * .55, .100 * s['foot'], thick * 1.27, t, 1.05, half * .78 / thick / 1.27))
        out.append((W + e * length * .55, M - d * thick * .4, thick * 1.27, thick, t, half * .78 / thick / 1.27, half / thick))
        out.append((W + e * length * .25 - t * half * .4, M - d * length * .2 - t * half * .6, thick * .9, thick * .85, t, 1., 1.))''')
sub("BACK = .9, .9\n\n\n",'''@functools.lru_cache(None)
def best_place(name, limb, how, ratio):
    """How far behind the knuckles (or the ball of the foot) the middle of a pole of this radius lies for the firmest grip, all in hand or foot lengths: most of the girth without cutting in."""
    s, at, y = SPECIES[name], np.zeros(3), np.array([0, 1., 0])
    rad, best = ratio * s[limb], (-1, 0)
    for back in np.linspace(-.30, .30, 25):
        a, b = (grip_hand if limb == 'hand' else grip_foot)(s, at, y, rad, (-1, 0, 0), (0, 0, 1), how=how, back=back)
        J = {'l_hand': a, 'l_wrist': b, 'l_toe': a, 'l_ankle': b}
        C = paw_cones(s, 'l', limb, paw_pose(s, 'l', limb, J, np.eye(3), dict(how=how, at=at, along=y, radius=rad), np.eye(3)), s['r']['fore'][1] * .8)
        c = [np.array([x[i] for x in C]) for i in range(7)]
        gap, cover, *_ = lying(c[0], c[1], c[4], c[2], c[3], c[5], c[6], at, y, rad)
        score = cover + 1e4 * min(gap + .003, 0) - 60 * abs(back)
        best = max(best, (score, back))
    return best[1]


''')
sub("fingers, how='hold'):\n    \"\"\"Knuckles and wrist","fingers, how='hold', back=None):\n    \"\"\"Knuckles and wrist")
sub('''    # a hold lies across the palm just below the knuckles; a hook hangs in the roots of the fingers
    back = min(radius * BACK[0], z['palm'] * .55) if how != 'hook' else -max(z['fingers'][1, 0] - radius * BACK[1], .15 * radius)
    M = np.asarray(at, float) + e * (radius + z['thick'] * (1.04 if how != 'hook' else 1.02)) + d * back
''','''    back = (best_place(s['name'], 'hand', how, round(radius / s['hand'], 2)) if back is None else back) * s['hand']
    M = np.asarray(at, float) + e * (radius + z['thick'] * 1.02) + d * back
''')
sub("def grip_foot(s, at, along, radius, sole, toes):","def grip_foot(s, at, along, radius, sole, toes, how='hold', back=None):")
sub("    back = min(radius * .8, .16 * s['foot'])\n","    back = (best_place(s['name'], 'foot', how, round(radius / s['foot'], 2)) if back is None else back) * s['foot']\n")
sub("import copy\nimport json\n","import copy\nimport functools\nimport json\n")
open(p,'w').write(t)
g='.cache/work/worldmodel/body/girth.py'; t=open(g).read()
t=t[:t.index("if __name__")].replace("    if back is not None: A.BACK=back\n","")+'''if __name__=='__main__':
    fr=(.06,.1,.14,.18,.22,.28,.35)
    for sp in A.SPECIES:
        for how,limb in (('hold','hand'),('hook','hand'),('hold','foot')): print(sp,how,limb,*(f'{cover(sp,how,f,limb=limb)[0]:.0f}/{cover(sp,how,f,limb=limb)[1]:.0f}@{A.best_place(sp,limb,how,f):.2f}' for f in fr))
'''
open(g,'w').write(t)
