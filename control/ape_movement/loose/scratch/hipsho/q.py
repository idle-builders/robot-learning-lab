import xml.etree.ElementTree as E,sys,math,re
def d(a,b,i=(0,1,2)): return math.sqrt(sum((a[k]-b[k])**2 for k in i))
for f in sys.argv[1:]:
    r=E.parse(f).getroot(); print("=====",f)
    J={}
    M={m.get('ID'):m for m in r.iter('MARKER')}
    n=0
    for j in r.iter('JOINT'):
        if n<1: print({k:v[:90] for k,v in j.attrib.items()}); n+=1
        p=None
        for k in('WorldPosition','ConstructionPosition','HingeAnchor','BallAnchor','UniversalAnchor','Position'):
            if j.get(k): p=j.get(k);break
        if not p and j.get('Body1MarkerID') in M:
            m=M[j.get('Body1MarkerID')]
            p=m.get('WorldPosition') or m.get('Position')
        nums=[float(x) for x in re.findall(r'-?\d+\.?\d*(?:e[-+]?\d+)?',p or '')]
        J[j.get('ID')]=nums; print(j.get('ID'),j.get('Type'),j.get('Body1ID'),j.get('Body2ID'),nums)
