import json,os,sys,re
from net import commons,get
M='man_com.json'; man=json.load(open(M)) if os.path.exists(M) else {}
seen={v['page'] for v in man.values()}; os.makedirs('th/com/in',exist_ok=True); n=len(man)
done=set()
todo=[(c,0) for c in sys.argv[2:]] ; mode=sys.argv[1]
SKIP=re.compile('illustr|anatom|Genetic|protein|articles|Audio|stamp|acting|Bubbles|sculpt|statue|skelet|skull|in art|logo|taxiderm|map',re.I)
while todo:
    c,dep=todo.pop(0)
    if c in done: continue
    done.add(c)
    p=dict(generator='categorymembers',gcmtitle='Category:'+c,gcmtype='file|subcat',gcmlimit=300) if mode=='cat' else dict(generator='search',gsrsearch=c+' filetype:bitmap',gsrnamespace=6,gsrlimit=100)
    p.update(prop='imageinfo',iiprop='size|url|extmetadata|timestamp|mime',iiurlwidth=330,iiextmetadatafilter='LicenseShortName|Artist|DateTimeOriginal')
    cont={}; new=0; tot=0
    while True:
        r=commons(**p,**cont)
        for x in r.get('query',{}).get('pages',{}).values():
            t=x['title']
            if 'imageinfo' not in x:
                if t.startswith('Category:') and dep<2 and not SKIP.search(t): todo.append((t[9:],dep+1))
                continue
            i=x['imageinfo'][0]; tot+=1
            if i['descriptionurl'] in seen or i.get('mime') not in('image/jpeg','image/png','image/webp') or max(i['width'],i['height'])<1000: continue
            e=i['extmetadata']; L=e.get('LicenseShortName',{}).get('value','')
            if not re.match(r'CC0|CC BY|Public|CC-BY|No restr',L): continue
            seen.add(i['descriptionurl']); k=f'com{n:04d}'; n+=1; new+=1
            man[k]=dict(title=t[5:],page=i['descriptionurl'],url=i['url'].split('?')[0],thumb=i['thumburl'],lic=L,maker=re.sub('<[^>]+>','',e.get('Artist',{}).get('value','')).strip()[:80],src='wikimedia',date=e.get('DateTimeOriginal',{}).get('value','')[:30],uploaded=i['timestamp'],size=[i['width'],i['height']],cat=c)
        json.dump(man,open(M,'w'))
        if 'continue' in r: cont=r['continue']
        else: break
    print(c,tot,new,flush=True)
