import json,os; from net import get
os.makedirs("th/com/in",exist_ok=True)
m=json.load(open('man_com.json'))
for k,v in m.items():
    f=f'th/com/in/{k}.jpg'
    if os.path.exists(f): continue
    try: open(f,'wb').write(get(v['thumb'],1.2))
    except Exception as e: print(k,e,flush=True)
print('done')
