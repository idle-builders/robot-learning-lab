set -e
cd "$(dirname "$0")" || exit 1
work=../../../../.cache/work/ape-image-search
mkdir -p "$work" || exit 1
(python3 ov.py gib "gibbon swinging" "gibbon brachiating" "siamang rope" "siamang swinging" "gibbon hanging" "gibbon walking"
python3 ov.py chi "chimpanzee climbing" "chimpanzee walking" "chimpanzee running" "chimpanzee rope" "chimpanzee jumping" "chimpanzee tree hanging" 
python3 ov.py bon "bonobo" "bonobo walking" "bonobo climbing" "bonobo rope" "bonobo running" "pan paniscus"
python3 ov.py ora "orangutan rope" "orangutan climbing" "orangutan swinging" "orangutan walking" "orangutan hanging tree"
python3 ov.py gor "gorilla walking" "gorilla climbing" "gorilla running" "gorilla rope" "gorilla standing" "young gorilla playing"
python3 ov.py mon "macaque jumping" "langur jumping" "baboon running" "spider monkey hanging" "monkey leaping" "baboon walking" "spider monkey swinging" "langur running") > "$work/run.log" 2>&1
