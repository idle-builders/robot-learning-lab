cd /root
T="Real wildlife documentary footage, 600 mm telephoto lens following the animal, seen from the side, sharp photographic detail in fur and grass. Soft hazy daylight, muted true-to-life colours. Bushes and tree trunks behind are softly out of focus."
G="An adult male western lowland gorilla, a silverback with a high crested rusty crown, black face, long black hair on massive arms and silver-grey hair on back and thighs, walks on its knuckles from right to left across short dry grass, looking straight ahead. $T"
B="An adult bonobo, a slim long-legged ape like a small chimpanzee, with a black face, pink lips and jet-black hair all over, walks on its knuckles from right to left across short dry grass, looking straight ahead. $T"
for s in 1 2; do bash ltx1.sh paint gorilla$s data/gorilla.mp4 first_gorilla.png "$G" --seed $s; bash ltx1.sh paint bonobo$s data/bonobo.mp4 first_bonobo.png "$B" --seed $s; done
echo ALL
