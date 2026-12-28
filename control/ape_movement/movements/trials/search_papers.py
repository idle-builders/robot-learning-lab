from pathlib import Path
import sys,urllib.request,urllib.parse,json,re,html
B='https://www.ebi.ac.uk/europepmc/webservices/rest/'
def get(u): return urllib.request.urlopen(urllib.request.Request(u,headers={'User-Agent':'research-reader/1.0'}),timeout=60).read().decode('utf8','replace')
if sys.argv[1]=='s':
  for q in sys.argv[2:]:
    print('##',q)
    try: d=json.loads(get(B+'search?format=json&resultType=core&pageSize=6&query='+urllib.parse.quote(q)))
    except Exception as e: print(e); continue
    for r in d['resultList']['result']:
      print('-',r.get('pubYear'),r.get('authorString','')[:50],'|',r['title'],'|',r.get('doi'),r.get('pmcid'),r.get('isOpenAccess')); print('   ',re.sub('<[^>]+>','',r.get('abstractText','') or '')[:1500])
else:
  out=Path('.cache/work/ape-papers'); out.mkdir(parents=True,exist_ok=True)
  for p in sys.argv[2:]:
    try: x=get(B+p+'/fullTextXML')
    except Exception as e: print(p,e); continue
    x=re.sub(r'<ref-list.*?</ref-list>','',x,flags=re.S)
    x=re.sub(r'</t[dh]>',' | ',x); x=re.sub(r'</(tr|p|title|table)>','\n',x); x=html.unescape(re.sub('<[^>]+>','',x))
    open(out/f'{p}.txt','w').write(x); print(p,len(x),x[:80].strip().replace('\n',' '))
