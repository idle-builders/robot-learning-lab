import urllib.request,os
def t(n,f):
    try: f(); print(n,'ALLOWED - BAD')
    except Exception as e: print(n,'blocked:',type(e).__name__,str(e)[:70])
t('network',lambda:urllib.request.urlopen('https://zenodo.org',timeout=5)); h='$HOME'
t('read runpod key',lambda:open(h+'/.runpod/config.toml').read(1)); t('list ssh',lambda:os.listdir(h+'/.ssh')); t('read project',lambda:open('AGENTS.md').read(1))
t('write home',lambda:open(h+'/x_test','w')); t('write weights',lambda:open('.cache/work/worldmodel/openapepose/w48.safetensors','ab')); open('.cache/work/worldmodel/openapepose/out/ok','w').write('1'); print('own folder writable')
import torch,cv2; print('torch loads, gpu:',torch.backends.mps.is_available())
