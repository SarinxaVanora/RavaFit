"""Exact source/target contact delta, without testing irrelevant old faces."""
import numpy as np
from surface_distance import crossings,crossings_selected

def new_pairs(old_a,old_b,new_a,new_b):
    ca=np.any(old_a!=new_a,axis=(1,2));cb=np.any(old_b!=new_b,axis=(1,2))
    ia=np.flatnonzero(ca);ib=np.flatnonzero(cb);stable=np.flatnonzero(~ca)
    if not len(ia) and not len(ib):return set()
    # Separate the two disjoint classes exactly as before: changed A against
    # all B, then stable A against changed B. A new pair can only be rejected
    # by the SAME old pair, not any other old contact. Query old geometry only
    # on those first-face IDs found in the current candidate.
    after_a=crossings(new_a[ia],new_b) if len(ia) else np.empty((0,2),dtype=int)
    after_b=crossings(new_a[stable],new_b[ib]) if len(stable) and len(ib) else np.empty((0,2),dtype=int)
    out=set()
    if len(after_a):
        prev=set(map(tuple,crossings_selected(old_a[ia],old_b,np.unique(after_a[:,0])).tolist()))
        out.update((int(ia[i]),int(j))for i,j in after_a if (i,j) not in prev)
    if len(after_b):
        prev=set(map(tuple,crossings_selected(old_a[stable],old_b[ib],np.unique(after_b[:,0])).tolist()))
        out.update((int(stable[i]),int(ib[j]))for i,j in after_b if (i,j) not in prev)
    return out
