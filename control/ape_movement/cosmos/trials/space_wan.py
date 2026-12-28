from pathlib import Path
import sys,time,shutil,json
from gradio_client import Client,handle_file
Path('.cache').mkdir(exist_ok=True)
c=Client('zerogpu-aoti/wan2-2-fp8da-aoti-faster',verbose=False)
if sys.argv[1]=='api': c.view_api(); sys.exit()
W={'biped-hops':'A young chimpanzee stands upright on its hind legs and does quick two-legged hops in place with its arms raised, both feet leaving the ground on each hop. Static camera, side view, real-time wildlife documentary footage.','knuckle-walk':'A young chimpanzee knuckle-walks from left to right on all fours at a steady pace, weight on its feet and the knuckles of both hands. Static camera, side view, real-time wildlife documentary footage.'}
t=time.time()
try: r=c.predict(input_image=handle_file(f'artifacts/runs/ape0-ape-clips-20261228/super-fast/data/{sys.argv[1]}.png'),prompt=W[sys.argv[1]],steps=6,duration_seconds=3.5,seed=0,randomize_seed=False,api_name='/generate_video')
except Exception as e: sys.exit(f'{type(e).__name__}: {str(e)[:500]}')
v=r[0]; v=v['video'] if isinstance(v,dict) else v; shutil.copy(v,f'.cache/wan14-{sys.argv[1]}.mp4'); print(round(time.time()-t),'s saved')
