import xml.etree.ElementTree as E,sys
for f in sys.argv[1:]:
    r=E.parse(f).getroot(); print("=====",f,r.tag)
    for e in r.iter():
        if e.tag in("BODY","JOINT") or (e.tag=="MARKER" and "oint" in str(e.attrib)):
            print(e.tag,{k:v[:110] for k,v in e.attrib.items() if any(s in k for s in("ID","Position","Quaternion","Mass","Axis","Stop"))})
