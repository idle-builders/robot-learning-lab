from pathlib import Path
p = Path('control/wbc/worldmodel/plain_ape.py')
t = p.read_text()
def sub(a, b, n=1):
    global t
    assert t.count(a) == n, (t.count(a), a[:80])
    t = t.replace(a, b)

sub('''same walk as a film layout for painters that take pictures, not depth: clay.npy (grey), key.npy (green screen, one colour per body
part) and natural.npy (rough true colours). Marks on the ground and a hedge stand still in the world, so the forward movement shows.
"""''', '''same walk as a film layout for painters that take pictures, not depth: clay.npy (grey), key.npy (green screen, one colour per body
part) and natural.npy (rough true colours). Marks on the ground and a hedge stand still in the world, so the forward movement shows.

HANDS, FEET, BACK AND SPECIES: how a movement states them. The 18 joints stay as they are; everything here is optional, and a movement that says nothing keeps the old closed fists, flat
feet and stiff trunk.

Species (SPECIES): chimp, bonobo, gorilla, orangutan, gibbon (white-handed), siamang, baboon (olive, with tail). Entry files use the names in NAMES. Only the first three have a fitted walk.

A movement made of functions, as in moves.py, adds to the second item of its skeleton (extra), in every picture or in none:
    extra['grip'] = {limb: what it does}     limb: lhand rhand lfoot rfoot. {} is enough to get real hands: a limb that is not named stands as its species does when it is on the ground (chimp,
                                             bonobo, gorilla on knuckles, orangutan on its fist, the others on the flat hand; feet flat) and hangs loose when it is not.
    extra['bend'] = (forward, side, twist)   degrees between hips and shoulders: rounded forward +, towards its left +, shoulders turned to its left +. Leave twist out and it is read from the line of
                                             the hips against the line of the shoulders. The back keeps its length, so hips and shoulders come closer: chord(s, bend) is their distance.
What a limb does is one small dictionary:
    how='hold'      fingers and thumb close around a pole, branch or rope, or toes and big toe: at (any point of its middle line), along (direction), radius
    how='hook'      the same with four fingers and the thumb out of the way, for hanging
    how='press'     lies against something too thick to close around, such as a trunk (same keys). It carries by friction only.
    how='pinch'     a small thing between fingers and thumb: at (its middle), radius
    how='flat'      open hand or sole resting on a surface; normal (default straight up)
    how='knuckles', 'fist'                   on a surface, as for flat; facing: the way the back of the hand points (default: where the ape looks)
    how='open'      loose in the air; closed 0 to 1 (default .25); palm: the way the palm faces (default: towards the body)
    closed          0 to 1 for hold, hook, press and pinch: half-open hands (default 1)
    how='blend'     a, b (two such dictionaries), w (0 = a, 1 = b): on the way from one to the other
Fingers have fixed lengths and close until they touch, so where wrist and knuckles lie decides whether a grip works. These give places that do:
    knuckles, wrist = grip_hand(s, at, along, radius, palm, fingers, how='hold')      palm: from the middle line towards the palm; fingers: roughly the way the fingers point before they curl
    ball, ankle = grip_foot(s, at, along, radius, sole, toes)                         the same for a foot
    at = held_at(s, side, knuckles, wrist, radius, palm)                              middle of a small round thing in a hand that is already placed
In a grip the hand joint lies inside the palm; for knuckles, fist and flat, and for feet always, hand and toe joints lie on the surface that is touched.

A movement made of files (see moves_page/export.py) says the same: `species`, and `grips`: [{limb: left hand ..., how, object: name of one of its objects, pictures: [first, last], and closed, palm, facing, normal if
needed, ease: pictures in which it closes before and opens after (default 3)}]; at, along and radius come from the object. `bend` is an array of the npz, (pictures, 2 or 3). moves_physics.py --entry FILE judges it.
"""''')
sub("import argparse\nimport json\n", "import argparse\nimport copy\nimport json\n")
sub("R = np.radians\n\n", '''R = np.radians
NAMES = dict(chimpanzee='chimp', bonobo='bonobo', gorilla='gorilla', orangutan='orangutan', gibbon='gibbon', siamang='siamang', baboon='baboon')
# Bodies without a fitted walk. Measured: lengths of the limb bones, weights (MASS in moves_physics.py) and what is named here; ASSUMED everywhere: trunk (hips to shoulders), breadth of hips and hand, all radii, head.
# orangutan: flanged males, bones Kralick 2023 Table 4 (n 37-44, doi 10.1093/icb/icad015); hand and foot from their share of the limb, Zihlman 2011 Table 5 (doi 10.1002/ar.21449), shoulders 38 cm there (one male); arms twice
#   the trunk, body 97 cm (San Diego Zoo fact sheet). gibbon: thigh, shank, foot without toes: 3 H. lar in Channon 2009 (PMC2766056); arm and forearm from the published ratios of the bones (Jungers and own data in Zihlman 2011,
#   Int J Primatol, Table III: arm to leg 1.26, forearm to arm 1.12). siamang: the same two papers (4 animals; 1.41, 1.09). baboon: olive baboon males, regressions of Druelle 2017 Table 2 (PMC5442150) at 7 years, tail included.
SPECIES.update(
    orangutan=dict(arm=.371, fore=.372, hand=.298, grip=.60, thigh=.291, shank=.254, foot=.300, trunk=.58, shoulders=.38, hips=.21, track=(.25, .13), lift=(.1, .1), trunk_deg=32, on='fist',
                   r=dict(arm=(.090, .076), fore=(.086, .050), thigh=(.108, .080), shank=(.072, .050), chest=(.205, .185), belly=(.215, .205), pelvis=(.170, .160), neck=.135),
                   head=dict(size=1.36, crest=0., ear=.28, at=(.105, .07), flange=1., muzzle=1.12, brow=.7)),
    gibbon=dict(arm=.233, fore=.261, hand=.165, grip=.60, thigh=.209, shank=.183, foot=.126, trunk=.30, shoulders=.165, hips=.092, track=(.09, .05), lift=(.1, .1), trunk_deg=52, on='flat',
                r=dict(arm=(.036, .030), fore=(.031, .019), thigh=(.046, .034), shank=(.032, .021), chest=(.088, .076), belly=(.080, .074), pelvis=(.068, .064), neck=.050),
                head=dict(size=.66, crest=0., ear=.6, at=(.07, .075), muzzle=.72, ring=1.)),
    siamang=dict(arm=.279, fore=.303, hand=.190, grip=.60, thigh=.206, shank=.206, foot=.144, trunk=.34, shoulders=.20, hips=.105, track=(.11, .06), lift=(.1, .1), trunk_deg=55, on='flat',
                 r=dict(arm=(.046, .038), fore=(.040, .024), thigh=(.053, .040), shank=(.037, .025), chest=(.107, .094), belly=(.098, .092), pelvis=(.080, .076), neck=.064),
                 head=dict(size=.76, crest=0., ear=.55, at=(.07, .07), muzzle=.85, sac=1.)),
    baboon=dict(arm=.243, fore=.255, hand=.152, grip=.62, thigh=.243, shank=.248, foot=.226, trunk=.526, tail=.517, shoulders=.165, hips=.125, track=(.08, .075), lift=(.1, .1), trunk_deg=6, on='flat',
                r=dict(arm=(.062, .044), fore=(.043, .026), thigh=(.078, .050), shank=(.043, .026), chest=(.105, .135), belly=(.095, .108), pelvis=(.092, .098), neck=.088),
                head=dict(size=.92, crest=0., ear=.7, at=(.14, .055), muzzle=1.0, snout=1.)))
# Lengths of the index and thumb bones as shares of one another: palm bone of index, of thumb, two thumb bones, three index bones: Feix's data (4-10 animals a species) in Table 1 of arXiv 2612.15985. siamang as gibbon
# (assumed); baboon: P. hamadryas. Wrist 12 % of the hand, the other fingers 1.06, 1.02 and .82 of the index: assumed. wide: breadth of the hand at the knuckles in hand lengths; toe, big: length of the free toes and of the
# big toe from its root in foot lengths: assumed.
DIGITS = dict(chimp=((.3229, .1428, .0960, .0708, .1878, .1181, .0616), .36, .31, .42), bonobo=((.3267, .1514, .0987, .0654, .1787, .1159, .0637), .34, .32, .43), gorilla=((.3105, .1606, .1028, .0677, .1815, .1152, .0616), .46, .28, .44),
              orangutan=((.3259, .1484, .0854, .0406, .2179, .1217, .0608), .33, .42, .27), gibbon=((.2963, .1654, .0958, .0471, .2021, .1345, .0587), .27, .34, .50), siamang=((.2963, .1654, .0958, .0471, .2021, .1345, .0587), .30, .34, .48),
              baboon=((.3093, .2005, .1067, .0614, .1593, .0947, .0680), .38, .26, .34))
for _k, _s in SPECIES.items():
    _s['name'] = _k
WALKERS = [k for k, s in SPECIES.items() if 'thigh_deg' in s]

''')
sub('''def fit(s):
    leg, arm''', '''def fit(s):
    if 'thigh_deg' not in s:  # no measured walk: only how it stands, for whoever builds on q[0] (height of the hips) and q[1] (slope of the trunk)
        h = .93 * (s['thigh'] + s['shank']) + s.get('ankle', .30) * s['foot']
        return np.array([h, R(s['trunk_deg']), s['thigh'] * 3, .05, -.05, R(40), 0, 0, 0, 0]), dict(hip_height=round(h, 3), trunk_pitch=s['trunk_deg'], walk=None)
    leg, arm''')
# body
a = t.index('def body(s, J, extra, B, mid, top):'); b = t.index("PARTS = 'trunk head larm")
new = Path('.cache/work/worldmodel/body/newbody.py').read_text()
t = t[:a] + new + '\n\n' + t[b:]
sub('''gorilla=dict(coat=(40, 40, 42), back=(118, 116, 112), skin=(38, 35, 35)))  # rough true colours; the gorilla is a silverback''',
'''gorilla=dict(coat=(40, 40, 42), back=(118, 116, 112), skin=(38, 35, 35)),  # rough true colours; the gorilla is a silverback
            orangutan=dict(coat=(150, 72, 30), back=(142, 66, 28), skin=(78, 62, 56)), gibbon=dict(coat=(176, 142, 98), back=(170, 136, 92), skin=(40, 34, 32), paw=(226, 218, 202), ring=(232, 226, 214)),
            siamang=dict(coat=(30, 28, 28), back=(30, 28, 28), skin=(46, 40, 38)), baboon=dict(coat=(122, 112, 80), back=(116, 106, 76), skin=(52, 46, 44)))''')
sub("return {k: c['skin'] if k in ('lhand', 'rhand', 'lfoot', 'rfoot', 'face')", "return {k: c.get('paw', c['skin']) if k in ('lhand', 'rhand', 'lfoot', 'rfoot') else c['skin'] if k == 'face'")
sub('''        self.k = blend
''', '''        self.k = blend
        self.paws = torch.tensor([g.startswith('paw') for g in dict.fromkeys(names)], device=dev)  # fingers stay apart: they blend with nothing
''')
sub('''        return -self.k * torch.logsumexp(-d / self.k, 1)
''', '''        whole = -self.k * torch.logsumexp(-d[:, ~self.paws] / self.k, 1)
        return torch.minimum(whole, d[:, self.paws].amin(1)) if self.paws.any() else whole
''')
sub("ap.add_argument('--species', nargs='+', choices=sorted(SPECIES), default=sorted(SPECIES))", "ap.add_argument('--species', nargs='+', choices=sorted(WALKERS), default=sorted(WALKERS))")
p.write_text(t)
