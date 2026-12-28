import re,sys
t=re.sub(r'\s+',' ',re.sub('<[^>]+>',' ',open(sys.argv[1],errors='ignore').read()))
for m in re.finditer(sys.argv[2],t,re.I): print('*',t[max(0,m.start()-200):m.end()+200])
