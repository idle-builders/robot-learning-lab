cd /root
T="Wide full-body shot: the whole animal from head to feet is in the frame with plenty of space around it, hands and feet clearly visible on very short dry grass. Bushes and tree trunks in the background, softly out of focus. Soft hazy daylight, muted true-to-life colours. Real BBC wildlife documentary footage, 600 mm telephoto lens, the camera pans with the animal, tack sharp fur, fast shutter."
G="An adult male western lowland gorilla, a silverback, seen exactly from the side, walks on its knuckles from right to left across a grass clearing at the edge of a forest, head in profile facing left. Massive arms and shoulders, high crested head with a rusty crown, black face, thick charcoal hair that turns silver-grey on the back and thighs."
B="A pygmy chimpanzee, a slim long-legged relative of the common chimpanzee, seen exactly from the side, walks on its knuckles from right to left across a grass clearing at the edge of a forest, head in profile facing left. Slender chimpanzee body, narrow shoulders, long thin limbs, small round head with a black chimpanzee face, large ears half hidden by long black hair parted in the middle and tufts on the cheeks, pink lips. All its hair is jet black from head to foot."
for s in 1 2; do bash t2v.sh gorw$s $s "$G $T"; done
for s in 1 2 3; do bash t2v.sh bonw$s $s "$B $T"; done
echo ALL
