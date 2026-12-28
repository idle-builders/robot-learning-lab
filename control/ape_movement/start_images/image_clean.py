"""Downloaded photographs written anew, locked in, so that only our own copies are opened outside: locked.sh start_images/image_clean.py clean DIR reads DIR/original.<ext>, turns it the way the camera was
held, and writes DIR/out/start.png (no camera data, long side at most 2400) and DIR/out/facts.json (size, camera, date taken, and any sign of an image maker in the file).

    ... clean DIR X0 Y0 X1 Y1   the same, cut to this rectangle (pictures points of the turned original)
    ... sheet DIR               DIR/in/* to DIR/out/sheet-NN.jpg, 20 small pictures each, with their file names, to choose from
"""
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

Image.MAX_IMAGE_PIXELS = 120_000_000
KINDS = ('JPEG', 'PNG', 'WEBP')
what, d = sys.argv[1], Path(sys.argv[2])
if what == 'clean':
    src, = d.glob('original.*')
    raw = src.read_bytes()
    im = Image.open(src, formats=KINDS)
    exif = im.getexif()
    more = exif.get_ifd(0x8769)
    im = ImageOps.exif_transpose(im).convert('RGB')
    full = im.size
    if len(sys.argv) > 3:
        im = im.crop(tuple(map(int, sys.argv[3:7])))
    im.thumbnail((2400, 2400), Image.Resampling.LANCZOS)
    im.save(d / 'out/start.png')
    text = lambda x: None if x is None else str(x).strip('\0 ')[:80]
    signs = [s for s in ('trainedAlgorithmicMedia', 'c2pa', 'Midjourney', 'Stable Diffusion', 'DALL-E', 'Firefly', 'Made with Google AI') if s.lower().encode() in raw.lower()]
    facts = dict(original_size=full, size=im.size, cut=sys.argv[3:7] or None, camera=[text(exif.get(271)), text(exif.get(272))], taken=text(more.get(36867)), exposure=text(more.get(33434)), software=text(exif.get(305)), ai_signs=signs)
    json.dump(facts, open(d / 'out/facts.json', 'w'), indent=1)
    print(json.dumps(facts))
else:
    side = 330
    names = sorted(p for p in (d / 'in').iterdir() if p.is_file())
    for s in range(0, len(names), 20):
        page = Image.new('RGB', (5 * side, 4 * (side + 16)), 'black')
        for k, p in enumerate(names[s:s + 20]):
            x, y = k % 5 * side, k // 5 * (side + 16)
            try:
                t = Image.open(p, formats=KINDS).convert('RGB')
                t.thumbnail((side - 4, side))
                page.paste(t, (x, y + 16))
            except Exception as e:
                print(p.name, 'unreadable', type(e).__name__)
            ImageDraw.Draw(page).text((x + 3, y + 2), p.stem, fill='yellow')
        page.save(d / f'out/sheet-{s // 20:02d}.jpg', quality=88)
    print(len(names), 'pictures')
