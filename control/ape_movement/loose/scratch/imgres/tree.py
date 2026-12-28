import sys,json,urllib.request,urllib.parse,time
UA={'User-Agent':'image-research-script/1.0 (generic)'}
def sub(c):
    p=dict(format='json',action='query',generator='categorymembers',gcmtitle='Category:'+c,gcmtype='subcat',gcmlimit=300,prop='categoryinfo')
    r=json.load(urllib.request.urlopen(urllib.request.Request('https://commons.wikimedia.org/w/api.php?'+urllib.parse.urlencode(p),headers=UA),timeout=60))
    if 'error' in r: print(r['error'])
    return [(x['title'][9:],x.get('categoryinfo',{}).get('files',0),x.get('categoryinfo',{}).get('subcats',0)) for x in r.get('query',{}).get('pages',{}).values()]
for c in sys.argv[1:]:
    print('##',c); print('; '.join(f'{a} ({f},{s})' for a,f,s in sorted(sub(c)))); time.sleep(3)
