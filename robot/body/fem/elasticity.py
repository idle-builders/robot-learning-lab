"""Source-bound linear tetra elasticity API. No import-time loaded solve."""
from pathlib import Path
import ast, json
import numpy as np
from scipy.sparse import coo_matrix,csr_matrix
ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'artifacts/cove50-engineering-competition/waist-pelvis-20261021/B/compact-shin-fem-r1'
ASSEMBLER=ROOT/'robot/body/loads/rs00-cup-elasticity/solve.py'

def write(p,v):Path(p).write_text(json.dumps(v,indent=2)+'\n')

def reference_namespace(D=None):
 source=ASSEMBLER.read_text();tree=ast.parse(source);selected=ast.Module(body=[n for n in tree.body if isinstance(n,ast.FunctionDef)and n.name in['elasticity_matrix','assemble','von_mises']],type_ignores=[])
 ns={'np':np,'coo_matrix':coo_matrix,'E':68300.,'NU':.33};exec(compile(selected,str(ASSEMBLER),'exec'),ns)
 if D is not None:ns['elasticity_matrix']=lambda:np.asarray(D,float)
 return ns

def isotropic(E,nu):return reference_namespace()['elasticity_matrix'](float(E),float(nu))

def wrench(points,forces,origin):
 f=np.asarray(forces).reshape(-1,3);return np.r_[f.sum(axis=0),np.cross(points-np.asarray(origin),f).sum(axis=0)]
def minimum_weight_wrench(points,nodal_area,target,origin):
 nodes=np.flatnonzero(nodal_area>0);A=np.zeros((6,3*len(nodes)))
 for i,node in enumerate(nodes):
  x,y,z=points[node]-np.asarray(origin);A[:3,3*i:3*i+3]=np.eye(3);A[3:,3*i:3*i+3]=[[0,-z,y],[z,0,-x],[-y,x,0]]
 weights=np.repeat(nodal_area[nodes],3);normal=(A*weights)@A.T;u,s,v=np.linalg.svd(normal);result=np.zeros((len(points),3))
 result[nodes]=(weights*(A.T@np.linalg.solve(normal,np.asarray(target,float)))).reshape(-1,3)
 return result,dict(nodes=len(nodes),normal_singular_values=s.tolist(),target_wrench_N_Nmm=list(target),actual_wrench_N_Nmm=wrench(points,result,origin).tolist())
