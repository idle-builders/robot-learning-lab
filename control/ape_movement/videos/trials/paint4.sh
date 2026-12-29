cd /root; eval "$(grep '^[TGB]=' paint3.sh)"; C="$(cat p2.txt)"
for s in 1 2; do
bash ltx.sh paint c4_$s data/chimp.mp4 flow_b.png "$C" --seed $s
bash ltx.sh paint b4_$s data/bonobo.mp4 first_bonobo.png "$B" --seed $s
bash ltx.sh paint g4_$s data/gorilla.mp4 first_gorilla.png "$G" --seed $s
done; echo ALL
