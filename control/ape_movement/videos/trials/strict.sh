cd /root; eval "$(grep '^[TGB]=' paint3.sh)"
bash ltx0.sh paint gorilla_s data/gorilla.mp4 first_gorilla.png "$G" --seed 1
bash ltx0.sh paint bonobo_s data/bonobo.mp4 first_bonobo.png "$B" --seed 2
# weaker hold on the first picture, so the body can take our proportions sooner
sed 's/ -1 1.0 0 --output/ -1 0.7 0 --output/' ltx0.sh > ltx7.sh
bash ltx7.sh paint gorilla_w data/gorilla.mp4 first_gorilla.png "$G" --seed 1
bash ltx7.sh paint bonobo_w data/bonobo.mp4 first_bonobo.png "$B" --seed 2
echo ALL
