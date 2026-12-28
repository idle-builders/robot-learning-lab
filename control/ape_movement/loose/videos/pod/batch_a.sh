cd /root
T="in soft hazy daylight, muted true-to-life colours. Real BBC wildlife documentary footage, 600 mm telephoto lens, camera pans with the animal, tack sharp fur, fast shutter."
G="An adult male western lowland gorilla, a silverback, seen exactly from the side, walks on its knuckles from right to left across a grass clearing at the edge of a rainforest, head in profile facing left. Massive arms and shoulders, high crested head, black face, thick charcoal coat with a silver-grey saddle. Its whole body is in the frame, "
B="An adult bonobo, seen exactly from the side, walks on its knuckles from right to left across a grass clearing at the edge of a rainforest, head in profile facing left. Slender body with long legs, small head with a black face, pink lips and long black hair parted in the middle and sticking out at the cheeks, evenly black silky coat, no pale rump. Its whole body is in the frame, "
for s in 1 2 3; do bash t2v.sh gor$s $s "$G$T"; bash t2v.sh bon$s $s "$B$T"; done
echo ALL
