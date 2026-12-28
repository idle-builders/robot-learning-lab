import zipfile,json,collections,numpy as np
z=zipfile.ZipFile('dl/sample.zip')
for n in z.namelist():
    if n.endswith('.json'):
        d=json.loads(z.read(n)); print('==',n.split('/')[-1],type(d).__name__,list(d)[:12] if isinstance(d,dict) else len(d))
        for k,v in (d.items() if isinstance(d,dict) else []):
            print('  ',k,type(v).__name__,len(v) if hasattr(v,'__len__') else v, json.dumps(v[0] if isinstance(v,list) and v else v)[:700])
        if n==[m for m in z.namelist() if m.endswith('.json')][0]: pass
