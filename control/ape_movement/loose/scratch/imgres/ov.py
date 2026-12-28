import json,sys,urllib.parse,os,re
from net import get
G=sys.argv[1]; Q=sys.argv[2:]
M='man.json'; man=json.load(open(M)) if os.path.exists(M) else {}
seen={v['page'] for v in man.values()}
os.makedirs(f'th/{G}/in',exist_ok=True)
n=sum(k.startswith(G) for k in man)
for q in Q:
    try: r=json.loads(get('https://api.openverse.org/v1/images/?'+urllib.parse.urlencode(dict(q=q,license='by,by-sa,cc0,pdm',page_size=20)),4))
    except Exception as e: print(q,e); continue
    c=0
    for x in r['results']:
        if x['foreign_landing_url'] in seen or max(x['width'] or 0,x['height'] or 0)<1000: continue
        seen.add(x['foreign_landing_url']); k=f'{G}{n:03d}'; n+=1; c+=1
        man[k]=dict(title=x['title'],page=x['foreign_landing_url'],url=x['url'],lic=x['license']+' '+str(x['license_version']),maker=x['creator'],src=x['source'],size=[x['width'],x['height']],id=x['id'])
        u=x['url']
        t=u.replace('_b.jpg','_n.jpg') if 'staticflickr' in u and '_b.jpg' in u else x['thumbnail']
        try: open(f'th/{G}/in/{k}.jpg','wb').write(get(t,.7))
        except Exception as e: print(k,e)
    print(q,r['result_count'],c,flush=True); json.dump(man,open(M,'w'))
