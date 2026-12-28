while read doi n; do
r=$(curl -s -m 25 -G https://www.ebi.ac.uk/europepmc/webservices/rest/search --data-urlencode "query=DOI:\"$doi\"" -d format=json -d resultType=core)
id=$(echo "$r" | python3 -I -c "
import json,sys
r=json.load(sys.stdin)['resultList']['result']
if r:
  open('epmc/$n.abs','w').write(r[0]['title']+'\n'+r[0].get('abstractText','')); print(r[0].get('pmcid',''))")
w=0; if [ -n "$id" ]; then curl -s -m 25 "https://www.ebi.ac.uk/europepmc/webservices/rest/$id/fullTextXML" > epmc/$n.xml
python3 -I -c "
import re,html
s=open('epmc/$n.xml').read(); s=re.sub(r'</(p|title|tr|sec|label)>','\n',s); s=re.sub(r'</t[dh]>',' | ',s); s=html.unescape(re.sub(r'<[^>]+>','',s)); open('epmc/$n.txt','w').write(s); print(len(s.split()))"; fi
echo "$n $id"; done
