import sys,json,urllib.request,urllib.parse
for d in sys.argv[1:]:
  try:
    u='https://api.openalex.org/works?per-page=4&'+('filter=doi:'+d if d.startswith('10.') else 'search='+urllib.parse.quote(d))
    for w in json.loads(urllib.request.urlopen(u,timeout=60).read())['results']:
      a=w.get('abstract_inverted_index') or {}; t=sorted((p,k) for k,v in a.items() for p in v)
      print('##',w['publication_year'],w['title'],w['doi'],(w.get('open_access')or{}).get('oa_url')); print('  ',' '.join(k for _,k in t)[:2000])
  except Exception as e: print(d,e)
