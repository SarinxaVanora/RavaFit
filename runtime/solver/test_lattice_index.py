import numpy as np
from lobofit.lattice_index import lattice_indices

def test_compact_lattice_indices_match_sort_and_search_exactly():
    rng=np.random.default_rng(513)
    values=rng.integers(0,50000,size=(64,10000),dtype=np.int64).T
    for keys in (values,values[:,::-1],values.astype(np.int32),values+3_000_000,values-30000,values[:0]):
        active,indices=lattice_indices(keys)
        expected=np.unique(keys)
        np.testing.assert_array_equal(active,expected)
        np.testing.assert_array_equal(indices,np.searchsorted(expected,keys))
        assert active.dtype==expected.dtype
        assert indices.dtype==np.searchsorted(expected,keys).dtype

def test_direct_csr_preserves_data_columns_empty_rows_and_duplicate_fallback():
    from scipy import sparse
    from lobofit.lattice_index import stencil_csr
    rng=np.random.default_rng(221)
    cols=np.sort(rng.choice(420,64,replace=False))[None,:]+np.arange(100)[:,None]
    w=rng.normal(size=cols.shape)
    w[:,1]=0. # explicit zeros stay present
    for a in (cols,cols[:,::-1],np.repeat(cols[:,:32],2,axis=1)):
        for rows in (np.arange(len(w)),np.arange(len(w))*2):
            shape=(201,600)
            old=sparse.csr_matrix((w.ravel(),(np.repeat(rows,64),a.ravel())),shape=shape)
            new=stencil_csr(w,a,shape,rows=rows)
            for key in ('data','indices','indptr'):
                np.testing.assert_array_equal(getattr(old,key),getattr(new,key))
                assert getattr(old,key).dtype==getattr(new,key).dtype
            values=rng.normal(size=(600,3))
            np.testing.assert_array_equal(old@values,new@values)
