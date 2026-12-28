cd /root; P="$(cat p2.txt)"; Q="$P Deep detail, sharp photographic detail in fur and grass, natural grain, high resolution footage."
sed 's/ -1 1.0 --output/ -1 1.0 0 --output/' ltx.sh > ltx0.sh; sed 's/--stage-2-ic-lora//' ltx0.sh > ltx1.sh
bash ltx0.sh paint x_crf0 flb_natural.mp4 flow_b.png "$P" --seed 2
bash ltx1.sh paint x_free2 flb_natural.mp4 flow_b.png "$P" --seed 2
bash ltx0.sh paint x_crf0q flb_natural.mp4 flow_b.png "$Q" --seed 2
echo ALL
