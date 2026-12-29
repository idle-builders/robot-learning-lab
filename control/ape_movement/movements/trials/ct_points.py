# Historical GLB inspection, only inside the download sandbox.
import bpy,sys,numpy as np
from pathlib import Path
R=str(Path(sys.argv[sys.argv.index('--')+1]).resolve())+'/'
for n,f in dict(chimp='ce2e42392cca4c4c8a45412a683e9859',bonobo='4f39586c99d544c7a7b7e4cabe14cc0b',gorilla='fee2fd28c0464477b26fb471d26fa04c').items():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=R+'apes/'+f+'.glb')
    P=[]
    for o in bpy.data.objects:
        if o.type!='MESH': continue
        a=np.empty(len(o.data.vertices)*3); o.data.vertices.foreach_get('co',a); M=np.array(o.matrix_world); P.append(a.reshape(-1,3)@M[:3,:3].T+M[:3,3])
    P=np.concatenate(P); print(n,len(bpy.data.objects),P.shape,P.min(0),P.max(0)); np.save(R+f'ct-{n}.npy',P[np.random.default_rng(0).permutation(len(P))[:400000]])
