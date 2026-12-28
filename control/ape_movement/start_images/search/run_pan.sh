cd "$(dirname "$0")" || exit 1
work=../../../../.cache/work/ape-image-search
mkdir -p "$work" || exit 1
(python3 ov.py chi "chimpanzee climbing" "chimpanzee walking" "chimpanzee running" "chimpanzee rope" "chimpanzee jumping" "chimpanzee hanging" "chimpanzee swinging" "chimpanzee standing upright" "chimpanzee tree" "chimpanzee sitting eating" "young chimpanzee playing" "chimp branch" "chimp climbing" "chimp walking" "chimp hanging" "chimp swinging" "chimpanzee uganda kibale" "chimpanzee gombe" "chimpanzee mahale" "chimpanzee sanctuary" "pan troglodytes" "chimp rope" "Schimpanse" "chimpanzé"
python3 ov.py bon "bonobo" "bonobo walking" "bonobo climbing" "bonobo rope" "bonobo running" "pan paniscus" "bonobo zoo" "bonobo hanging" "lola ya bonobo" "bonobo standing" "bonobos wuppertal" "bonobo planckendael" "bonobo eating" "bonobo san diego" "bonobo apenheul" "bonobo jumping") > "$work/run_pan.log" 2>&1
