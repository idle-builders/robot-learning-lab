import xml.etree.ElementTree as E,math,sys
for f in sys.argv[1:]:
    r=E.parse(f).getroot();M={m.get('ID'):m for m in r.iter('MARKER')};P={}
    for j in r.iter('JOINT'):
        m=M[j.get('Body1MarkerID')]
        if f==sys.argv[1] and 'LeftHip' in j.get('ID'): print(dict(m.attrib))
        P[j.get('ID')[:-5]]=[float(x) for x in (m.get('WorldPosition') or m.get('Position')).split()][-3:]
    for s in('Left','Right'):
        g=lambda a,b:(math.dist(P[s+a],P[s+b]))
        t,k,h=g('Hip','Knee'),g('Knee','Ankle'),g('Hip','Shoulder')
        a=P[s+'Hip'];b=P[s+'Shoulder'];mid=math.dist([(P['Left'+'Hip'][i]+P['RightHip'][i])/2 for i in range(3)],[(P['LeftShoulder'][i]+P['RightShoulder'][i])/2 for i in range(3)])
        print(f,s,'thigh %.4f shank %.4f hipsh3D %.4f mid %.4f ratio %.3f hum %.4f fore %.4f'%(t,k,h,mid,mid/(t+k),g('Shoulder','Elbow'),g('Elbow','Wrist')))
