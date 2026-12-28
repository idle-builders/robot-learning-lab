cd /root; P="$(cat p2.txt)"; Q="$P Deep detail, sharp photographic detail in fur and grass, natural grain, high resolution footage."
# Use videos/ltx.sh, not the earlier trials/ltx.sh. Join its continued command for strict.sh and nopic.sh.
python3 - <<'PYTHON' || exit 1
from pathlib import Path
base = Path('ltx.sh').read_text().replace('\\' + '\n    ', '')
base = base.replace('"${HOLD:-0.3}"', '1.0')
assert '--image "$first" -1 1.0 0 --output' in base
Path('ltx0.sh').write_text(base)
Path('ltx1.sh').write_text(base.replace('--stage-2-ic-lora', ''))
PYTHON
bash ltx0.sh paint x_crf0 flb_natural.mp4 flow_b.png "$P" --seed 2
bash ltx1.sh paint x_free2 flb_natural.mp4 flow_b.png "$P" --seed 2
bash ltx0.sh paint x_crf0q flb_natural.mp4 flow_b.png "$Q" --seed 2
echo ALL
