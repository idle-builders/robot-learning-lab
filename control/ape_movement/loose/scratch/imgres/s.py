import sys,json,urllib.request,urllib.parse,time,re
UA={'User-Agent':'image-research-script/1.0 (generic)'}
def api(**p):
    p.update(format='json',action='query')
    return json.load(urllib.request.urlopen(urllib.request.Request('https://commons.wikimedia.org/w/api.php?'+urllib.parse.urlencode(p),headers=UA),timeout=60))
kind=sys.argv[1]
for q in sys.argv[2:]:
    if kind=='cat': p=dict(generator='categorymembers',gcmtitle='Category:'+q,gcmtype='file',gcmlimit=200)
    else: p=dict(generator='search',gsrsearch=q+(' filetype:video' if kind=='vid' else ' filetype:bitmap'),gsrnamespace=6,gsrlimit=50)
    try: r=api(prop='imageinfo',iiprop='size|extmetadata|mediatype|timestamp',iiextmetadatafilter='LicenseShortName',**p)
    except Exception as e: print('ERR',q,e); print(getattr(e,'headers',{}).get('Retry-After')); sys.exit()
    if 'error' in r or 'warnings' in r: print('MSG',str(r.get('error'))[:300],str(r.get('warnings'))[:200])
    ps=sorted(r.get('query',{}).get('pages',{}).values(),key=lambda x:x.get('index',0))
    print('##',q,len(ps))
    for x in ps:
        i=x['imageinfo'][0]
        if max(i['width'],i['height'])<1000: continue
        print(' ',x['title'][5:][:120],'|',i['width'],i['height'],i.get('duration') and round(i['duration']) or '',i['extmetadata'].get('LicenseShortName',{}).get('value'),i['timestamp'][:4])
    time.sleep(5)
