import numpy as np
from surface_distance import crossings,crossings_selected
from lobofit.contact_delta import new_pairs

def reference(a,b,c,d):
    ca=np.any(a!=c,axis=(1,2));cb=np.any(b!=d,axis=(1,2))
    ia=np.flatnonzero(ca);ib=np.flatnonzero(cb);stable=np.flatnonzero(~ca)
    def relevant(x,y):
        result=set()
        if len(ia):result.update((int(ia[i]),int(j))for i,j in crossings(x[ia],y))
        if len(stable)and len(ib):result.update((int(stable[i]),int(ib[j]))for i,j in crossings(x[stable],y[ib]))
        return result
    after=relevant(c,d)
    return after-relevant(a,b) if after else set()

def test_exact_selected_crossing_and_delta():
    rng=np.random.default_rng(992)
    for i in range(100):
        a=rng.normal(size=(30,3,3));b=rng.normal(size=(40,3,3))
        if i%4==0:a[0]=a[0,0]
        selected=np.sort(rng.choice(len(a),8,replace=False))
        pairs=crossings(a,b);exp=pairs[np.isin(pairs[:,0],selected)]
        np.testing.assert_array_equal(crossings_selected(a,b,selected),exp)
        aa=a.copy();bb=b.copy();aa[rng.choice(len(a),5,replace=False)]+=rng.normal(size=(5,1,3))*.1
        if i%2:bb[rng.choice(len(b),7,replace=False)]+=rng.normal(size=(7,1,3))*.1
        assert new_pairs(a,b,aa,bb)==reference(a,b,aa,bb)
