from __future__ import annotations
import json, struct, math, hashlib
from pathlib import Path
import numpy as np
import trimesh
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

COMP={5120:np.int8,5121:np.uint8,5122:np.int16,5123:np.uint16,5125:np.uint32,5126:np.float32}
NCOMP={'SCALAR':1,'VEC2':2,'VEC3':3,'VEC4':4,'MAT2':4,'MAT3':9,'MAT4':16}

class GLB:
    def __init__(self,path):
        self.path=str(path); b=Path(path).read_bytes(); magic,version,length=struct.unpack_from('<4sII',b,0)
        if magic!=b'glTF': raise ValueError(path)
        self.version=version; off=12; chunks=[]
        while off<length:
            clen,ctype=struct.unpack_from('<II',b,off); off+=8; data=b[off:off+clen]; off+=clen; chunks.append((ctype,data))
        self.js=json.loads(chunks[0][1].decode('utf8').rstrip('\x00 ')); self.bin=bytearray(next(d for t,d in chunks if t==0x004E4942))
        self._mesh_nodes={}
        for ni,n in enumerate(self.js.get('nodes',[])):
            if 'mesh' in n:self._mesh_nodes[n['mesh']]=ni
    def accessor(self,i,copy=True):
        a=self.js['accessors'][i]; bv=self.js['bufferViews'][a['bufferView']]; dt=np.dtype(COMP[a['componentType']]).newbyteorder('<'); nc=NCOMP[a['type']]
        off=bv.get('byteOffset',0)+a.get('byteOffset',0); stride=bv.get('byteStride',dt.itemsize*nc)
        arr=np.ndarray((a['count'],nc),dtype=dt,buffer=self.bin,offset=off,strides=(stride,dt.itemsize))
        return arr.copy() if copy else arr
    def primitive(self,name):
        for mi,m in enumerate(self.js['meshes']):
            if m.get('name')==name:return mi,m['primitives'][0]
        raise KeyError(name)
    def mesh_names(self):return [m.get('name') for m in self.js.get('meshes',[])]
    def material_name(self,p):
        i=p.get('material'); return '' if i is None else self.js.get('materials',[{}])[i].get('name','')
    def data(self,name):
        mi,p=self.primitive(name); a=p['attributes']; V=self.accessor(a['POSITION']).astype(np.float64); F=self.accessor(p['indices']).reshape(-1,3).astype(np.int64)
        UV=self.accessor(a['TEXCOORD_0']).astype(np.float64) if 'TEXCOORD_0' in a else None
        N=self.accessor(a['NORMAL']).astype(np.float64) if 'NORMAL' in a else None
        node=self.js['nodes'][self._mesh_nodes[mi]]; skin=self.js['skins'][node['skin']]
        names=[self.js['nodes'][ni].get('name','') for ni in skin['joints']]
        W=np.zeros((len(V),len(names)),np.float64)
        for suf in ['0','1']:
            jk='JOINTS_'+suf; wk='WEIGHTS_'+suf
            if jk not in a:continue
            J=self.accessor(a[jk]).astype(np.int64); WW=self.accessor(a[wk]).astype(np.float64)
            for c in range(J.shape[1]): W[np.arange(len(V)),J[:,c]]+=WW[:,c]
        sw=W.sum(1); good=sw>1e-12; W[good]/=sw[good,None]
        return {'name':name,'mi':mi,'p':p,'V':V,'F':F,'UV':UV,'N':N,'W':W,'joint_names':names,'material':self.material_name(p)}
    def write_accessor(self,i,values):
        arr=self.accessor(i,False); v=np.asarray(values,dtype=arr.dtype)
        if arr.shape!=v.shape:raise ValueError((i,arr.shape,v.shape));arr[:]=v
    def save(self,path):
        jsb=json.dumps(self.js,separators=(',',':'),ensure_ascii=False).encode();jsb+=b' '*((4-len(jsb)%4)%4);bb=bytes(self.bin);bb+=b'\0'*((4-len(bb)%4)%4)
        out=bytearray(struct.pack('<4sII',b'glTF',self.version,12+8+len(jsb)+8+len(bb)));out+=struct.pack('<II',len(jsb),0x4E4F534A)+jsb;out+=struct.pack('<II',len(bb),0x004E4942)+bb;Path(path).write_bytes(out)


def skeleton_global_positions(glb, joint_names):
    parents={}
    for i,n in enumerate(glb.js.get('nodes',[])):
        for c in n.get('children',[]):parents[c]=i
    def local(n):
        if 'matrix' in n:return np.array(n['matrix'],float).reshape(4,4).T
        t=np.array(n.get('translation',[0,0,0]),float);q=np.array(n.get('rotation',[0,0,0,1]),float);sc=np.array(n.get('scale',[1,1,1]),float);x,y,z,w=q
        R=np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],[2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],[2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]],float);M=np.eye(4);M[:3,:3]=R@np.diag(sc);M[:3,3]=t;return M
    cache={}
    def glob(i):
        if i in cache:return cache[i]
        M=local(glb.js['nodes'][i]);M=glob(parents[i])@M if i in parents else M;cache[i]=M;return M
    # Resolve first skin whose joint-name order matches.
    nodes_by_name={n.get('name',''):i for i,n in enumerate(glb.js.get('nodes',[]))}
    pos=np.zeros((len(joint_names),3),float);nodeids=[]
    for k,nm in enumerate(joint_names):
        ni=nodes_by_name.get(nm);nodeids.append(ni);pos[k]=glob(ni)[:3,3] if ni is not None else 0
    return pos,nodeids,parents
