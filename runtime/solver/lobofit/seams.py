"""Source-authored geometric edge joins, independent of material or equipment labels.

Only a unique, reversed boundary edge with coincident endpoints is joined.
Unrelated touching surfaces, open hems, overlapping shells and disconnected
vertex fans retain their authored separation. The solver may share position
degrees of freedom while export retains every original vertex and attribute.
"""
from collections import defaultdict
import numpy as np


def joined_layout(vertices, faces, ranges, weights=None):
    v=np.asarray(vertices)
    f=np.asarray(faces)
    edge_uses=defaultdict(list)
    for part,(lo,hi) in enumerate(ranges):
        pf=f[((f>=lo)&(f<hi)).all(axis=1)]
        e=np.vstack((pf[:,[0,1]],pf[:,[1,2]],pf[:,[2,0]]))
        _,first,counts=np.unique(np.sort(e,axis=1),axis=0,return_index=True,return_counts=True)
        for a,b in e[first[counts==1]]:
            x,y=tuple(v[a]),tuple(v[b])
            if x!=y:
                edge_uses[tuple(sorted((x,y)))].append((part,int(a),int(b),x<y))
    parent=np.arange(len(v))
    def find(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]];i=parent[i]
        return i
    pairs=[]
    for uses in edge_uses.values():
        if len(uses)!=2:continue
        (p,a,b,d),(q,c,e,r)=uses
        if p==q or d==r:continue
        if weights is not None:
            w=np.asarray(weights)[[a,b,e,c]]
            if not np.isfinite(w).all() or np.abs(w[:2]-w[2:]).sum(1).max()>2/255+1e-6:continue
        for i,j in ((a,e),(b,c)):
            u,w=find(i),find(j)
            if u!=w:parent[max(u,w)]=min(u,w)
        pairs.append(((a,b),(e,c)))
    if not pairs:
        return v,f,None,0
    roots=np.array([find(i) for i in range(len(v))])
    keep,inverse=np.unique(roots,return_inverse=True)
    inverse=inverse.reshape(-1)
    welded=f.copy()
    welded[:]=inverse[f]
    # The construction should never collapse a triangle because it joins only
    # exact positions on distinct authored domains. Preserve this as a guard.
    if np.any(np.diff(np.sort(welded,axis=1),axis=1)==0):
        raise ValueError("Authored seam merge collapsed garment topology")
    return v[keep],welded,inverse,len(pairs)


def boundary_edges(data):
    """Physical open edges after eliminating unique chart splits."""
    v=np.asarray(data["V"]); f=np.asarray(data["F"])
    e=np.vstack((f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]))
    _,first,counts=np.unique(np.sort(e,axis=1),axis=0,return_index=True,return_counts=True)
    raw=e[first[counts==1]]
    groups=defaultdict(list)
    for i,j in raw:
        a,b=tuple(v[i]),tuple(v[j])
        if a!=b:groups[tuple(sorted((a,b)))].append((i,j))
    return np.array([rows[0] for rows in groups.values() if len(rows)==1],dtype=np.int64).reshape(-1,2)


def cross_domain_edges(meshes, tolerance=1e-4):
    """Match unique reversed edge pairs with coincident original endpoints.

    Input is keyed by (model, mesh). Same-model edges are included, so the
    caller can also validate a topology seam across separate solver layers.
    The tolerance covers float32 export rounding, not gaps in the source.
    """
    from scipy.spatial import cKDTree
    owners=[]; ids=[]; coords=[]
    for key,d in meshes.items():
        e=boundary_edges(d)
        owners.extend([key]*len(e));ids.extend(e);coords.extend(d["V"][e])
    if not coords:return []
    coords=np.asarray(coords); ids=np.asarray(ids);mid=coords.mean(1)
    tree=cKDTree(mid); matches=[[] for _ in coords]
    for i,j in tree.query_pairs(tolerance):
        if owners[i]==owners[j]:continue
        if np.linalg.norm(coords[i]-coords[j,::-1],axis=1).max()>tolerance:continue
        # Authored weights must agree by name. Do not join a contact seam
        # whose original animation deliberately has different influences.
        a,b=meshes[owners[i]],meshes[owners[j]]
        if "W" in a and "W" in b:
            names=list(set(a["joint_names"])|set(b["joint_names"]))
            aw=np.zeros((2,len(names)));bw=aw.copy()
            aw[:,[names.index(n) for n in a["joint_names"]]]=a["W"][ids[i]]
            bw[:,[names.index(n) for n in b["joint_names"]]]=b["W"][ids[j,::-1]]
            if np.abs(aw-bw).sum(1).max()>2/255+1e-6:continue
        matches[i].append(j);matches[j].append(i)
    return [(owners[i],int(ids[i][0]),owners[j],int(ids[j][1]))
            for i,m in enumerate(matches) if len(m)==1
            for j in m if i<j and matches[j]==[i]]+[
            (owners[i],int(ids[i][1]),owners[j],int(ids[j][0]))
            for i,m in enumerate(matches) if len(m)==1
            for j in m if i<j and matches[j]==[i]]


def seam_groups(pairs, meshes=None):
    parent={}
    def find(k):
        parent.setdefault(k,k)
        while parent[k]!=k:
            parent[k]=parent[parent[k]];k=parent[k]
        return k
    for a,i,b,j in pairs:
        x,y=find((a,i)),find((b,j))
        if x!=y:parent[y]=x
    if meshes is not None:
        coincident={}
        for k in list(parent):
            mesh,index=k
            coord=(mesh,tuple(meshes[mesh]["V"][index]))
            if coord in coincident:
                a,b=find(k),find(coincident[coord])
                if a!=b:parent[b]=a
            else:coincident[coord]=k
    groups=defaultdict(list)
    for k in parent:groups[find(k)].append(k)
    return list(groups.values())


def relax_boundary(data, fitted, anchors, radius=.04):
    """Diffuse corrections only through the original cloth's connected graph.

    Coincident chart vertices with identical positions are coalesced so a
    correction cannot create a crack at another UV split. The exact constrained
    vertices remain fixed; the outer boundary of the local patch stays fixed.
    """
    from scipy.sparse import coo_matrix, diags
    from scipy.sparse.csgraph import dijkstra
    from scipy.sparse.linalg import spsolve
    v=np.asarray(fitted,dtype=np.float64)
    source=np.asarray(data["V"],dtype=np.float32)
    faces=np.asarray(data["F"],dtype=np.int64)
    e=np.vstack((faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]))
    _,first,counts=np.unique(np.sort(e,axis=1),axis=0,return_index=True,return_counts=True)
    paired=defaultdict(list)
    for i,j in e[first[counts==1]]:
        a,b=tuple(source[i]),tuple(source[j])
        if a!=b:paired[tuple(sorted((a,b)))].append((i,j,a<b))
    parent=np.arange(len(v))
    def find(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]];i=parent[i]
        return i
    for rows in paired.values():
        if len(rows)!=2:continue
        (a,b,d),(c,e,d2)=rows
        if d==d2:continue
        for i,j in ((a,e),(b,c)):
            x,y=find(i),find(j)
            if x!=y:parent[max(x,y)]=min(x,y)
    idx,raw=np.unique([find(i) for i in range(len(v))],return_inverse=True)
    raw=raw.reshape(-1);nodes=v[idx];f=raw[faces]
    edges=np.unique(np.sort(np.vstack((f[:,[0,1]],f[:,[1,2]],f[:,[2,0]])),axis=1),axis=0)
    edges=edges[edges[:,0]!=edges[:,1]]
    edge_len=np.maximum(np.linalg.norm(nodes[edges[:,0]]-nodes[edges[:,1]],axis=1),1e-6)
    i,j=edges.T
    graph=coo_matrix((np.r_[edge_len,edge_len],(np.r_[i,j],np.r_[j,i])),shape=(len(nodes),len(nodes))).tocsr()
    fixed={}
    for k,p in anchors.items():
        key=int(raw[k])
        if key in fixed and np.linalg.norm(fixed[key]-(np.asarray(p)-nodes[key]))>1e-6:
            raise ValueError("Conflicting authored join targets")
        fixed[key]=np.asarray(p)-nodes[key]
    ki=np.array(sorted(fixed),dtype=int)
    dist=dijkstra(graph,directed=False,indices=ki,min_only=True,limit=radius)
    free=np.flatnonzero((dist<radius)&(~np.isin(np.arange(len(nodes)),ki)))
    delta=np.zeros_like(nodes);delta[ki]=np.array([fixed[k] for k in ki])
    if len(free):
        affinity=coo_matrix((np.r_[1/edge_len,1/edge_len],(np.r_[i,j],np.r_[j,i])),shape=graph.shape).tocsr()
        # Screened Laplacian: smoothly decays away from the seam.
        lap=diags(np.asarray(affinity.sum(1)).ravel())-affinity
        screen=diags(np.asarray(affinity.sum(1)).ravel()[free]*.03)
        delta[free]=spsolve(lap[free][:,free]+screen,-lap[free][:,ki]@delta[ki])
    result=v+delta[raw]
    # Map every split at a constrained original point to precisely the same
    # output; the fit inputs may already have a tiny float32 discrepancy.
    for k in ki:result[raw==k]=nodes[k]+delta[k]
    return result.astype(np.float32)


def reconcile_local(original,positions,body):
    """Enforce evidenced joins between separately solved layers, if needed."""
    from surface_distance import closest_surface
    from .batch_seams import _check, _no_new_layer_contacts
    data={n:original.data(n) for n in positions}
    pairs=cross_domain_edges(data)
    if not pairs:return positions,{"joined_edges":0,"reconciled_vertices":0}
    groups=seam_groups(pairs,data)
    gaps=lambda p:max(np.linalg.norm(p[a][i]-p[b][j]) for a,i,b,j in pairs)
    gap=gaps(positions)
    if gap<=1e-6:return positions,{"joined_edges":len(pairs)//2,"max_gap_mm":float(gap*1000),"reconciled_vertices":0}
    for push in (0.,.0005,.001,.002,.004):
        anchors={}
        for group in groups:
            if max(np.linalg.norm(positions[k][i]-positions[group[0][0]][group[0][1]]) for k,i in group)<=1e-6:continue
            p=np.mean([positions[k][i] for k,i in group],axis=0)
            _,normal,signed,_,_=closest_surface(p[None],body)
            if signed[0]<push:p=p+normal[0]*(push-signed[0])
            for k,i in group:anchors.setdefault(k,{})[i]=p.astype(np.float32)
        changed={k:relax_boundary(data[k],positions[k],a) for k,a in anchors.items()}
        corrected={**positions,**changed}
        if (gaps(corrected)<=1e-6 and all(_check(positions[k],p,data[k]["F"],body) for k,p in changed.items())
                and _no_new_layer_contacts(data,positions,changed)):
            return corrected,{"joined_edges":len(pairs)//2,"reconciled_vertices":sum(len(a) for a in anchors.values()),
                              "before_gap_mm":float(gap*1000),"max_gap_mm":float(gaps(corrected)*1000)}
    raise ValueError("Cannot preserve source garment joins across fitting layers without new intersections")
