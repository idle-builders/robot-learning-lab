cd /root; export HF_TOKEN=$(tr '\0' '\n' < /proc/1/environ | sed -n 's/^HF_TOKEN=//p')
hf download -q Lightricks/LTX-2.5-22b-IC-LoRA-Refine-Details --local-dir refine --exclude 'examples/*' >/dev/null; ls -l refine | tail -2
eval "$(grep '^[TGB]=' paint3.sh)"
sed 's/--image "$first" -1 1.0 0 //' ltx0.sh > ltxn.sh
sed 's/--image "$first" -1 1.0 0 /--image "$first" -1 0.3 0 /' ltx0.sh > ltx3.sh
bash ltxn.sh paint gorilla_n data/gorilla.mp4 x "$G" --seed 1
bash ltxn.sh paint bonobo_n data/bonobo.mp4 x "$B" --seed 2
bash ltx3.sh paint gorilla_3 data/gorilla.mp4 first_gorilla.png "$G" --seed 1
bash ltx3.sh paint bonobo_3 data/bonobo.mp4 first_bonobo.png "$B" --seed 2
echo ALL
