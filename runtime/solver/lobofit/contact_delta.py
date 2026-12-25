import numpy as np
from surface_distance import crossings
def new_pairs(old_a,old_b,new_a,new_b):
    ca=np.any(old_a!=new_a,axis=(1,2));cb=np.any(old_b!=new_b,axis=(1,2))
    ia=np.flatnonzero(ca);ib=np.flatnonzero(cb);stable=np.flatnonzero(~ca)
    if not len(ia) and not len(ib):return set()
    def relevant(a,b):
        out=set()
        if len(ia):out.update((int(ia[i]),int(j))for i,j in crossings(a[ia],b))
        if len(stable)and len(ib):out.update((int(stable[i]),int(ib[j]))for i,j in crossings(a[stable],b[ib]))
        return out
    after=relevant(new_a,new_b)
    return after-relevant(old_a,old_b) if after else set()
