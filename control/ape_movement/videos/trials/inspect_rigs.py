# Historical GLB inspection, only inside the download sandbox.
import bpy,sys,math,json
from mathutils import Vector
from pathlib import Path
out=Path(sys.argv[sys.argv.index('--')+1]); fs=sys.argv[sys.argv.index('--')+2:]
for f in fs:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    try: bpy.ops.import_scene.gltf(filepath=f)
    except Exception as e: print('ERR',f,e); continue
    sc=bpy.context.scene
    arms=[o for o in sc.objects if o.type=='ARMATURE']; ms=[o for o in sc.objects if o.type=='MESH' and not o.name.startswith('Icosphere')]
    for o in sc.objects:
        if o.name.startswith('Icosphere'): o.hide_render=True
    dg=bpy.context.evaluated_depsgraph_get()
    P=[]
    for m in ms:
        e=m.evaluated_get(dg); me=e.to_mesh(); P+=[e.matrix_world@v.co for v in me.vertices][::7]; e.to_mesh_clear()
    lo=Vector([min(p[i] for p in P) for i in range(3)]); hi=Vector([max(p[i] for p in P) for i in range(3)]); c=(lo+hi)/2; r=(hi-lo).length
    n=Path(f).stem[:8]
    print('##',n,'size',[round(x,3) for x in hi-lo],'acts',[(a.name,[round(x) for x in a.frame_range]) for a in bpy.data.actions][:30])
    for a in arms:
        print('  bones',len(a.data.bones),' '.join(f"{b.name}<{b.parent.name if b.parent else '-'}" for b in a.data.bones)[:2600])
    sc.render.engine='BLENDER_EEVEE'; sc.render.resolution_x=sc.render.resolution_y=360
    w=bpy.data.worlds.new('w'); sc.world=w; w.use_nodes=True; w.node_tree.nodes['Background'].inputs[0].default_value=(.8,.8,.8,1)
    l=bpy.data.objects.new('s',bpy.data.lights.new('s','SUN')); l.data.energy=3; l.rotation_euler=(.6,.3,0); sc.collection.objects.link(l)
    cam=bpy.data.objects.new('c',bpy.data.cameras.new('c')); cam.data.type='ORTHO'; cam.data.ortho_scale=r*.95; cam.data.clip_end=r*20; sc.collection.objects.link(cam); sc.camera=cam
    for k,d in enumerate([(0,-1,0.1),(1,0,.1)]):
        d=Vector(d).normalized(); cam.location=c+d*r*3; cam.rotation_euler=(-d).to_track_quat('-Z','Y').to_euler(); cam.data.clip_start=r*.01
        sc.render.filepath=str(out/f'{n}-{k}.png'); bpy.ops.render.render(write_still=True)
