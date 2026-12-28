import json,os
from net import get
M='man_inat.json'; man={}
os.makedirs('th/ina/in',exist_ok=True); n=0
for sp,t in (('Pan troglodytes','chimp'),('Pan paniscus','bonobo')):
  for pg in (1,2,3):
    r=json.loads(get('https://api.inaturalist.org/v1/observations?taxon_name=%s&photo_license=cc0,cc-by,cc-by-sa&photos=true&per_page=200&page=%d'%(sp.replace(' ','%20'),pg),2))
    print(sp,pg,r['total_results'],len(r['results']),flush=True)
    for o in r['results']:
        if (o['taxon'] or {}).get('name','')[:len(sp)]!=sp: continue
        for p in o['photos'][:4]:
            if p['license_code'] not in('cc0','cc-by','cc-by-sa'): continue
            k=f'ina{n:03d}'; n+=1
            d=p.get('original_dimensions') or {}
            man[k]=dict(title=t+' '+str(o['place_guess']),page=o['uri'],url=p['url'].replace('square','original'),lic=p['license_code'],maker=o['user']['name'] or o['user']['login'],src='inaturalist',date=o['observed_on'],size=[d.get('width'),d.get('height')])
            try: open(f'th/ina/in/{k}.jpg','wb').write(get(p['url'].replace('square','small'),.4))
            except Exception as e: print(k,e)
    json.dump(man,open(M,'w'))
    if len(r['results'])<200: break
print('done',n)
