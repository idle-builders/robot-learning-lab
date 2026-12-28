# names and ids of a public Drive folder tree, nothing downloaded
import re,sys,json,html,time,urllib.request
from concurrent.futures import ThreadPoolExecutor
def ls(i):
    for k in range(4):
        try:
            h=urllib.request.urlopen(urllib.request.Request('https://drive.google.com/embeddedfolderview?id='+i+'#list',headers={'User-Agent':'Mozilla/5.0'}),timeout=40).read().decode(); break
        except Exception as e: time.sleep(3*(k+1)); h=''
    if not h: print('FAILED',i)
    out=[]
    for u,n in re.findall(r'href="(https://[^"]+)"[^>]*>.*?flip-entry-title">([^<]*)',h,re.S):
        m=re.search(r'/folders/([\w-]+)|/d/([\w-]+)|id=([\w-]+)',u); out.append((html.unescape(n),[g for g in m.groups() if g][0],'/folders/' in u))
    return out
files=[];level=[('',sys.argv[1])]
with ThreadPoolExecutor(4) as ex:
    while level:
        nxt=[]
        for (p,_),r in zip(level,ex.map(lambda x:ls(x[1]),level)):
            for n,i,d in r: (nxt if d else files).append((p+'/'+n,i))
        level=nxt; print(len(files),'files',len(level),'folders next',flush=True)
json.dump(files,open(sys.argv[2],'w'),indent=0)
