import sys; from net import commons
for q in sys.argv[2:]:
    p=dict(generator='categorymembers',gcmtitle='Category:'+q,gcmtype='file|subcat',gcmlimit=500) if sys.argv[1]=='cat' else dict(generator='search',gsrsearch=q,gsrnamespace=6,gsrlimit=60)
    r=commons(prop='imageinfo|categoryinfo',iiprop='size|extmetadata|timestamp',iiextmetadatafilter='LicenseShortName',**p)
    ps=sorted(r.get('query',{}).get('pages',{}).values(),key=lambda x:x.get('index',0)); print('##',q,len(ps),flush=True)
    for x in ps:
        if 'imageinfo' not in x: print('  SUB',x['title'][9:],x.get('categoryinfo',{}).get('files'),x.get('categoryinfo',{}).get('subcats')); continue
        i=x['imageinfo'][0]
        if max(i['width'],i['height'])>=1200: print('  ',x['title'][5:][:110],'|',i['width'],i['height'],(str(round(i['duration']))+'s') if i.get('duration') else '',i['extmetadata'].get('LicenseShortName',{}).get('value'),i['timestamp'][:4])
