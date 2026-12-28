cd /root
pip install -q --break-system-packages imageio imageio-ffmpeg opencv-python-headless scipy diffusers==0.43.0 transformers accelerate safetensors sentencepiece huggingface_hub
(bash render.sh > render.log 2>&1) &
(bash ltx.sh setup > ltx.log 2>&1) &
HF_XET_HIGH_PERFORMANCE=1 python first_picture.py paint --data data --out pictures > pictures.log 2>&1
echo "PICTURES exit $?"
wait
echo SETUP DONE
