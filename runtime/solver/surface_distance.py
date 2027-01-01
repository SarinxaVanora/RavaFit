"""Closest points on complete triangle surfaces for fitting and clearance.

Centroids partition the search tree but never exclude a face. Each node
bounds the corners of all its triangles. Distances are in model units.
"""
from __future__ import annotations
from functools import lru_cache
from collections import OrderedDict
from threading import RLock

import numpy as np
from numba import njit, prange, get_num_threads
from scipy.spatial import cKDTree


def _build_index(packed):
    # Value keys let an edited surface invalidate its own index. Never hold
    # solver arrays alive, or assume that a worker won't recycle a buffer.
    triangles = np.frombuffer(packed, dtype=np.float64).reshape(-1, 3, 3)
    tree = cKDTree(triangles.mean(axis=1), leafsize=8)
    nodes = np.empty((tree.size, 4), dtype=np.int64)
    depth = 0

    def visit(node, i):
        nonlocal depth
        depth = max(depth, node.level)
        nodes[i] = (-1, -1, node.start_idx, node.end_idx)
        if node.split_dim < 0:
            return i + 1
        left = i + 1
        right = visit(node.lesser, left)
        end = visit(node.greater, right)
        nodes[i, :2] = left, right
        return end

    visit(tree.tree, 0)
    # Same centroid partition and exact complete-triangle bounds, but avoid
    # thousands of Python/NumPy calls per rapidly changing posed surface.
    bounds = _refit_bounds(triangles, nodes, tree.indices)
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    length = np.linalg.norm(normals, axis=1)
    if not length.any():
        raise ValueError("Surface contains no usable triangles.")
    normals /= np.where(length > 0, length, 1)[:, None]
    return triangles, normals, nodes, bounds, tree.indices, depth + 1


_index_entries=OrderedDict()
_index_lock=RLock()
_index_bytes=0
def _index(packed):
    global _index_bytes
    with _index_lock:
        if packed in _index_entries:
            _index_entries.move_to_end(packed)
            return _index_entries[packed][0]
    value=_build_index(packed)
    size=sum(x.nbytes for x in value[:-1])
    if size>48*1024*1024:return value
    with _index_lock:
        if packed in _index_entries:return _index_entries[packed][0]
        while _index_entries and (len(_index_entries)>=64 or _index_bytes+size>48*1024*1024):
            _,(_,n)=_index_entries.popitem(last=False);_index_bytes-=n
        _index_entries[packed]=(value,size);_index_bytes+=size
    return value
def _clear_index():
    global _index_bytes
    with _index_lock:
        _index_entries.clear();_index_bytes=0
_index.cache_clear=_clear_index
_index.__wrapped__=_build_index


# Only face-set and nearest queries can use a refitted topology. Pair
# enumeration retains the original centroid-tree order, including first=True.
# A triangle's position is never assumed to be near its old position: every
# leaf and internal bound is reconstructed from the new, complete triangles.
@njit(cache=True,nogil=True)
def _refit_bounds(triangles, nodes, indices):
    bounds = np.empty((len(nodes), 2, 3), dtype=np.float64)
    for i in range(len(nodes) - 1, -1, -1):
        left, right, start, stop = nodes[i]
        if left >= 0:
            for axis in range(3):
                bounds[i, 0, axis] = min(bounds[left, 0, axis], bounds[right, 0, axis])
                bounds[i, 1, axis] = max(bounds[left, 1, axis], bounds[right, 1, axis])
        else:
            for axis in range(3):
                lo, hi = np.inf, -np.inf
                for k in range(start, stop):
                    for corner in range(3):
                        value = triangles[indices[k], corner, axis]
                        lo, hi = min(lo, value), max(hi, value)
                bounds[i, 0, axis], bounds[i, 1, axis] = lo, hi
    return bounds


_refit_lock = RLock()
_refit_templates = OrderedDict()
_refit_values = OrderedDict()
_REFIT_TEMPLATE_BYTES = 8 * 1024 * 1024
_REFIT_VALUE_BYTES = 32 * 1024 * 1024


def _bounded_put(cache, key, value, size, max_bytes, max_entries):
    cache[key] = (value, size)
    cache.move_to_end(key)
    while len(cache) > max_entries or sum(row[1] for row in cache.values()) > max_bytes:
        cache.popitem(last=False)


def _leaf_area(nodes, bounds):
    extent = bounds[nodes[:, 0] < 0, 1] - bounds[nodes[:, 0] < 0, 0]
    return float(np.sum(extent[:, 0] * extent[:, 1] + extent[:, 1] * extent[:, 2]
                        + extent[:, 0] * extent[:, 2]))


def _build_refitted(packed):
    triangles = np.frombuffer(packed, dtype=np.float64).reshape(-1, 3, 3)
    key = len(triangles)
    with _refit_lock:
        row = _refit_templates.get(key)
        if row is not None:
            _refit_templates.move_to_end(key)
    if row is not None:
        nodes, indices, depth, proxy = row[0]
        bounds = _refit_bounds(triangles, nodes, indices)
        # A poor partition is still geometrically valid, but rebuilding a
        # substantially less compact tree avoids adversarial traversal cost.
        if _leaf_area(nodes, bounds) <= 2.0 * max(proxy, 1e-12):
            normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
            length = np.linalg.norm(normals, axis=1)
            if not length.any():
                raise ValueError("Surface contains no usable triangles.")
            normals /= np.where(length > 0, length, 1)[:, None]
            return triangles, normals, nodes, bounds, indices, depth
    result = _index(packed)
    _, _, nodes, bounds, indices, depth = result
    template = (nodes, indices, depth, _leaf_area(nodes, bounds))
    with _refit_lock:
        _bounded_put(_refit_templates, key, template, nodes.nbytes + indices.nbytes,
                     _REFIT_TEMPLATE_BYTES, 8)
    return result


def _refit_index(packed):
    # Unlike an unbounded per-pose cache, this has a fixed byte budget even
    # for modded meshes with hundreds of thousands of triangles.
    with _refit_lock:
        row = _refit_values.get(packed)
        if row is not None:
            _refit_values.move_to_end(packed)
            return row[0]
    result = _build_refitted(packed)
    size = sum(value.nbytes for value in result[:-1])
    with _refit_lock:
        _bounded_put(_refit_values, packed, result, size, _REFIT_VALUE_BYTES, 6)
    return result


@njit(inline="always")
def _box_distance(p, box):
    d = 0.
    for j in range(3):
        gap = max(box[0, j] - p[j], p[j] - box[1, j], 0.)
        d += gap * gap
    return d


@njit(inline="always")
def _point_on_triangle(p, tri, normal):
    # The orthogonal projection is inside iff it lies on the interior
    # side of all three edges. Otherwise the closest point is on an edge.
    best = np.inf
    x = y = z = 0.
    for j in range(3):
        k = (j + 1) % 3
        ax, ay, az = tri[j,0], tri[j,1], tri[j,2]
        u, v, w = tri[k,0]-ax, tri[k,1]-ay, tri[k,2]-az
        dx, dy, dz = p[0]-ax, p[1]-ay, p[2]-az
        side = (v * dz - w * dy) * normal[0] + (w * dx - u * dz) * normal[1] + (u * dy - v * dx) * normal[2]
        if side >= 0.:
            continue
        t = min(1., max(0., (dx * u + dy * v + dz * w) / (u*u + v*v + w*w)))
        d = (dx - t*u)**2 + (dy - t*v)**2 + (dz - t*w)**2
        if d < best:
            best = d
            x, y, z = ax + t*u, ay + t*v, az + t*w
    if best < np.inf:
        return best, x, y, z
    h = (p[0]-tri[0, 0])*normal[0] + (p[1]-tri[0, 1])*normal[1] + (p[2]-tri[0, 2])*normal[2]
    return h*h, p[0]-h*normal[0], p[1]-h*normal[1], p[2]-h*normal[2]


@njit(cache=True, nogil=True)
def _query(points, triangles, normals, nodes, bounds, indices, depth, maximum2=np.inf):
    cp = np.empty_like(points)
    faces = np.empty(len(points), dtype=np.int64)
    stack = np.empty(depth, dtype=np.int64)
    for i in range(len(points)):
        p = points[i]
        best = maximum2
        winner = -1
        stack[0] = 0
        count = 1
        while count:
            count -= 1
            node = stack[count]
            if _box_distance(p, bounds[node]) > best:
                continue
            left, right, start, stop = nodes[node]
            if left >= 0:
                dl = _box_distance(p, bounds[left])
                dr = _box_distance(p, bounds[right])
                if dl < dr:
                    left, right, dl, dr = right, left, dr, dl
                if dl <= best:
                    stack[count] = left
                    count += 1
                if dr <= best:
                    stack[count] = right
                    count += 1
                continue
            for j in range(start, stop):
                face = indices[j]
                n = normals[face]
                if n[0] == n[1] == n[2] == 0.:
                    continue
                d, x, y, z = _point_on_triangle(p, triangles[face], n)
                if d < best or (d == best and (winner < 0 or face < winner)):
                    best, winner = d, face
                    cp[i, 0], cp[i, 1], cp[i, 2] = x, y, z
        faces[i] = winner
    return cp, faces


@njit(cache=True, nogil=True, parallel=True)
def _query_parallel(points, triangles, normals, nodes, bounds, indices, depth, maximum2=np.inf):
    cp = np.empty_like(points)
    faces = np.empty(len(points), dtype=np.int64)
    for chunk in prange(16):
        stack=np.empty(depth,dtype=np.int64)
        for i in range(len(points)*chunk//16,len(points)*(chunk+1)//16):
            p = points[i]
            best = maximum2
            winner = -1
            stack[0] = 0
            count = 1
            while count:
                count -= 1
                node = stack[count]
                if _box_distance(p, bounds[node]) > best:
                    continue
                left, right, start, stop = nodes[node]
                if left >= 0:
                    dl = _box_distance(p, bounds[left])
                    dr = _box_distance(p, bounds[right])
                    if dl < dr:
                        left, right, dl, dr = right, left, dr, dl
                    if dl <= best:
                        stack[count] = left
                        count += 1
                    if dr <= best:
                        stack[count] = right
                        count += 1
                    continue
                for j in range(start, stop):
                    face = indices[j]
                    n = normals[face]
                    if n[0] == n[1] == n[2] == 0.:
                        continue
                    d, x, y, z = _point_on_triangle(p, triangles[face], n)
                    if d < best or (d == best and (winner < 0 or face < winner)):
                        best, winner = d, face
                        cp[i, 0], cp[i, 1], cp[i, 2] = x, y, z
            faces[i] = winner
    return cp, faces



def closest_surface(points, triangles, *, max_distance=None):
    """Return closest point, face normal, signed projection, distance and original face id."""
    points = np.ascontiguousarray(points, dtype=np.float64)
    triangles = np.asarray(triangles, dtype=np.float64)
    if (points.ndim != 2 or points.shape[1:] != (3,) or
            triangles.ndim != 3 or triangles.shape[1:] != (3, 3) or not len(triangles)):
        raise ValueError("Expected Nx3 points and a nonempty Mx3x3 surface.")
    if not np.all(np.isfinite(points)) or not np.all(np.isfinite(triangles)):
        raise ValueError("Non-finite surface query.")
    index = _refit_index(triangles.tobytes())
    query = _query_parallel if len(points)>=1024 and get_num_threads()>1 else _query
    if max_distance is None:
        cp, faces = query(points, *index)
        if (faces < 0).any():
            raise ValueError("Could not find a finite surface witness.")
        normals = index[1][faces]
        delta = points - cp
        signed = np.einsum("ij,ij->i", delta, normals)
        return cp, normals, signed, np.linalg.norm(delta, axis=1), faces
    if not np.isfinite(max_distance) or max_distance < 0:
        raise ValueError("Invalid bounded surface query radius.")
    # Conservative rounding margin beyond the caller's strict cutoff.
    # Every face that can pass that cutoff is still searched; far-away
    # queries need not locate an irrelevant nearest face.
    cp, faces = query(points, *index, (float(max_distance)+1e-9)**2)
    valid=faces>=0
    cp[~valid]=points[~valid]
    normals=np.zeros_like(points)
    normals[valid]=index[1][faces[valid]]
    delta=points-cp
    signed=np.einsum("ij,ij->i",delta,normals)
    dist=np.linalg.norm(delta,axis=1)
    dist[~valid]=np.inf
    return cp,normals,signed,dist,faces


@njit(inline="always")
def _point_triangle_distance_squared_xyz(px, py, pz, tri, normal):
    # Scalar equivalent of _point_on_triangle for the intersection predicate.
    # No temporary arrays, no tolerance changes, no relaxed arithmetic.
    best = np.inf
    for j in range(3):
        k = (j + 1) % 3
        ax, ay, az = tri[j, 0], tri[j, 1], tri[j, 2]
        u, v, w = tri[k, 0] - ax, tri[k, 1] - ay, tri[k, 2] - az
        dx, dy, dz = px - ax, py - ay, pz - az
        side = (v * dz - w * dy) * normal[0] + (w * dx - u * dz) * normal[1] + (u * dy - v * dx) * normal[2]
        if side >= 0.:
            continue
        t = min(1., max(0., (dx*u + dy*v + dz*w) / (u*u + v*v + w*w)))
        d = (dx-t*u)**2 + (dy-t*v)**2 + (dz-t*w)**2
        if d < best:
            best = d
    if best < np.inf:
        return best
    h = (px-tri[0,0])*normal[0] + (py-tri[0,1])*normal[1] + (pz-tri[0,2])*normal[2]
    return h*h


@njit(inline="always")
def _cuts(a, b, n):
    # Same proper transverse edge test, but avoid three heap allocations
    # for every candidate crossing edge. Exact same arithmetic order.
    for i in range(3):
        j = (i + 1) % 3
        ux,uy,uz = a[i,0],a[i,1],a[i,2]
        vx,vy,vz = a[j,0],a[j,1],a[j,2]
        d = (ux-b[0,0])*n[0] + (uy-b[0,1])*n[1] + (uz-b[0,2])*n[2]
        e = (vx-b[0,0])*n[0] + (vy-b[0,1])*n[1] + (vz-b[0,2])*n[2]
        if min(d,e) >= -1e-10 or max(d,e) <= 1e-10:
            continue
        t=d/(d-e)
        x,y,z = ux+t*(vx-ux),uy+t*(vy-uy),uz+t*(vz-uz)
        if _point_triangle_distance_squared_xyz(x,y,z,b,n) < 1e-20:
            return True
    return False


@njit(cache=True)
def _intersections_reference(a, normals_a, b, normals_b, nodes, bounds, indices, depth, first):
    result = []
    stack = np.empty(depth, dtype=np.int64)
    for i in range(len(a)):
        low = np.minimum(np.minimum(a[i, 0], a[i, 1]), a[i, 2])
        high = np.maximum(np.maximum(a[i, 0], a[i, 1]), a[i, 2])
        stack[0] = 0
        count = 1
        while count:
            count -= 1
            node = stack[count]
            if np.any(low > bounds[node, 1]) or np.any(high < bounds[node, 0]):
                continue
            left, right, start, stop = nodes[node]
            if left >= 0:
                stack[count] = left
                stack[count + 1] = right
                count += 2
                continue
            for k in range(start, stop):
                j = indices[k]
                if _cuts(a[i], b[j], normals_b[j]) or _cuts(b[j], a[i], normals_a[i]):
                    result.append((i, j))
                    if first:
                        return result
    return result


@njit(cache=True,nogil=True)
def _intersections(a, normals_a, b, normals_b, nodes, bounds, indices, depth, first):
    result = []
    stack = np.empty(depth, dtype=np.int64)
    bmin = np.empty((len(b),3),dtype=np.float64)
    bmax = np.empty((len(b),3),dtype=np.float64)
    for j in range(len(b)):
        for k in range(3):
            bmin[j,k]=min(b[j,0,k],b[j,1,k],b[j,2,k])-1e-9
            bmax[j,k]=max(b[j,0,k],b[j,1,k],b[j,2,k])+1e-9
    for i in range(len(a)):
        lx=min(a[i,0,0],a[i,1,0],a[i,2,0]);hx=max(a[i,0,0],a[i,1,0],a[i,2,0])
        ly=min(a[i,0,1],a[i,1,1],a[i,2,1]);hy=max(a[i,0,1],a[i,1,1],a[i,2,1])
        lz=min(a[i,0,2],a[i,1,2],a[i,2,2]);hz=max(a[i,0,2],a[i,1,2],a[i,2,2])
        stack[0]=0;count=1
        while count:
            count-=1;node=stack[count]
            if lx>bounds[node,1,0] or ly>bounds[node,1,1] or lz>bounds[node,1,2] or hx<bounds[node,0,0] or hy<bounds[node,0,1] or hz<bounds[node,0,2]:continue
            left,right,start,stop=nodes[node]
            if left>=0:
                stack[count]=left;stack[count+1]=right;count+=2;continue
            for k in range(start,stop):
                j=indices[k]
                if lx>bmax[j,0] or ly>bmax[j,1] or lz>bmax[j,2] or hx<bmin[j,0] or hy<bmin[j,1] or hz<bmin[j,2]:continue
                if _cuts(a[i],b[j],normals_b[j]) or _cuts(b[j],a[i],normals_a[i]):
                    result.append((i,j))
                    if first:return result
    return result

def crossings(a, b, *, first=False, stable_order=True):
    """Return face pairs with transverse intersections, ignoring mere touches."""
    a, b = (np.asarray(t, dtype=np.float64) for t in (a, b))
    if not len(a) or not len(b) or (a.max((0, 1)) < b.min((0, 1))).any() or (b.max((0, 1)) < a.min((0, 1))).any():
        return np.empty((0, 2), dtype=np.int64)
    na=np.cross(a[:,1]-a[:,0],a[:,2]-a[:,0])
    length=np.linalg.norm(na,axis=1)
    if not length.any():raise ValueError("Surface contains no usable triangles.")
    na/=np.where(length>0,length,1)[:,None]
    index = _index(b.tobytes()) if stable_order or first else _refit_index(b.tobytes())
    pairs = _intersections(a, na, *index, first)
    return np.asarray(pairs, dtype=np.int64).reshape(-1, 2)


def crossings_selected(a, b, face_ids):
    """Exact subset of crossings(a,b), retaining original face indices.

    Preserve the complete query's bounding-box test and target index, so
    selecting a witness never alters the intersection predicate or its
    numerical edge cases. Unselected A faces cannot change selected pairs.
    """
    a,b=(np.asarray(t,dtype=np.float64) for t in (a,b))
    ids=np.asarray(face_ids,dtype=np.int64)
    if not len(a) or not len(b) or not len(ids) or (a.max((0,1))<b.min((0,1))).any() or (b.max((0,1))<a.min((0,1))).any():
        return np.empty((0,2),dtype=np.int64)
    q=a[ids]
    na=np.cross(q[:,1]-q[:,0],q[:,2]-q[:,0])
    length=np.linalg.norm(na,axis=1)
    if not length.any():
        # A selected patch may consist partly/entirely of degenerate faces;
        # retain the whole query's original error contract.
        all_n=np.cross(a[:,1]-a[:,0],a[:,2]-a[:,0])
        if not np.linalg.norm(all_n,axis=1).any():
            raise ValueError("Surface contains no usable triangles.")
    na/=np.where(length>0,length,1)[:,None]
    pairs=np.asarray(_intersections(q,na,*_index(b.tobytes()),False),dtype=np.int64).reshape(-1,2)
    pairs[:,0]=ids[pairs[:,0]]
    return pairs


@njit(cache=True,nogil=True)
def _crossed_faces(a, normals_a, b, normals_b, nodes, bounds, indices, depth,bmin,bmax):
    """Same transverse intersection predicate, stop once each face is witnessed."""
    result = np.empty(len(a),dtype=np.int64)
    n_results=0
    stack=np.empty(depth,dtype=np.int64)
    for i in range(len(a)):
        # Scalar AABB tests avoid allocating tiny temporary arrays at every
        # tree node. The per-triangle box check is an exact rejection, not
        # an approximation or a different intersection predicate.
        lx=min(a[i,0,0],a[i,1,0],a[i,2,0]);hx=max(a[i,0,0],a[i,1,0],a[i,2,0])
        ly=min(a[i,0,1],a[i,1,1],a[i,2,1]);hy=max(a[i,0,1],a[i,1,1],a[i,2,1])
        lz=min(a[i,0,2],a[i,1,2],a[i,2,2]);hz=max(a[i,0,2],a[i,1,2],a[i,2,2])
        stack[0]=0;count=1;found=False
        while count and not found:
            count-=1;node=stack[count]
            if (lx>bounds[node,1,0] or ly>bounds[node,1,1] or lz>bounds[node,1,2] or
                hx<bounds[node,0,0] or hy<bounds[node,0,1] or hz<bounds[node,0,2]):continue
            left,right,start,stop=nodes[node]
            if left>=0:
                stack[count]=left;stack[count+1]=right;count+=2;continue
            for k in range(start,stop):
                j=indices[k]
                if (lx>bmax[j,0] or ly>bmax[j,1] or lz>bmax[j,2] or
                    hx<bmin[j,0] or hy<bmin[j,1] or hz<bmin[j,2]):continue
                if _cuts(a[i],b[j],normals_b[j]) or _cuts(b[j],a[i],normals_a[i]):
                    result[n_results]=i;n_results+=1;found=True;break
    return result[:n_results]


@njit(cache=True, nogil=True, parallel=True)
def _crossed_faces_parallel(a, normals_a, b, normals_b, nodes, bounds, indices, depth,bmin,bmax):
    """Same transverse intersection predicate, stop once each face is witnessed."""
    result = np.zeros(len(a),dtype=np.uint8)
    for chunk in prange(16):
        stack=np.empty(depth,dtype=np.int64)
        for i in range(len(a)*chunk//16,len(a)*(chunk+1)//16):
            # Scalar AABB tests avoid allocating tiny temporary arrays at every
            # tree node. The per-triangle box check is an exact rejection, not
            # an approximation or a different intersection predicate.
            lx=min(a[i,0,0],a[i,1,0],a[i,2,0]);hx=max(a[i,0,0],a[i,1,0],a[i,2,0])
            ly=min(a[i,0,1],a[i,1,1],a[i,2,1]);hy=max(a[i,0,1],a[i,1,1],a[i,2,1])
            lz=min(a[i,0,2],a[i,1,2],a[i,2,2]);hz=max(a[i,0,2],a[i,1,2],a[i,2,2])
            stack[0]=0;count=1;found=False
            while count and not found:
                count-=1;node=stack[count]
                if (lx>bounds[node,1,0] or ly>bounds[node,1,1] or lz>bounds[node,1,2] or
                    hx<bounds[node,0,0] or hy<bounds[node,0,1] or hz<bounds[node,0,2]):continue
                left,right,start,stop=nodes[node]
                if left>=0:
                    stack[count]=left;stack[count+1]=right;count+=2;continue
                for k in range(start,stop):
                    j=indices[k]
                    if (lx>bmax[j,0] or ly>bmax[j,1] or lz>bmax[j,2] or
                        hx<bmin[j,0] or hy<bmin[j,1] or hz<bmin[j,2]):continue
                    if _cuts(a[i],b[j],normals_b[j]) or _cuts(b[j],a[i],normals_a[i]):
                        result[i]=1;found=True;break
    return np.flatnonzero(result)



def crossed_faces(a,b):
    """Return unique first-surface crossing face IDs, exactly as crossings(...)."""
    a,b=(np.asarray(t,dtype=np.float64) for t in (a,b))
    if not len(a) or not len(b) or (a.max((0,1))<b.min((0,1))).any() or (b.max((0,1))<a.min((0,1))).any():
        return np.empty(0,dtype=np.int64)
    normals=np.cross(a[:,1]-a[:,0],a[:,2]-a[:,0])
    length=np.linalg.norm(normals,axis=1)
    if not length.any():raise ValueError("Surface contains no usable triangles.")
    normals/=np.where(length>0,length,1)[:,None]
    # The original point-on-triangle predicate tolerates distances below
    # 1e-10. A conservative margin keeps near-edge numeric witnesses
    # eligible while still rejecting truly separated leaf triangles.
    query = _crossed_faces_parallel if len(a)>=1024 and get_num_threads()>1 else _crossed_faces
    return query(a,normals,*_refit_index(b.tobytes()),b.min(1)-1e-9,b.max(1)+1e-9)
