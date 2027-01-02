"""Exact dense integer indexing for the compact spline lattice."""
import numpy as np

def lattice_indices(keys):
    """Return sorted global IDs and the original row order's compact IDs.

    Spline stencils repeat a small, bounded set of nonnegative integer node
    IDs for every body/garment point. An occupancy table avoids sorting that
    repeated array and binary-searching each occurrence. This is precisely
    np.unique(keys), np.searchsorted(unique, keys), not a geometry change.
    Pathological sparse or enormous coordinate ranges use the old route.
    """
    keys=np.asarray(keys)
    if keys.size and keys.dtype.kind in 'iu' and keys.min()>=0:
        limit=int(keys.max())+1
        if limit<=2_000_000:
            present=np.zeros(limit,dtype=bool)
            present[keys]=True
            active=np.flatnonzero(present).astype(keys.dtype,copy=False)
            # Use the same native index dtype as np.searchsorted. Every
            # accessed entry was marked present above and assigned here.
            lookup=np.empty(limit,dtype=np.intp)
            lookup[active]=np.arange(len(active),dtype=np.intp)
            return active,lookup[keys]
    active=np.unique(keys)
    return active,np.searchsorted(active,keys)

def stencil_csr(weights,compact,shape,rows=None):
    """Construct the same sorted CSR directly from ordered stencil columns.

    For these cubic stencils the 64 columns of every row are independent,
    strictly increasing lattice cells. Building via COO otherwise allocates
    a huge repeated array of row IDs and sorts/collapses each row. Preserve
    explicit zero weights, column order, and all floating-point values.
    """
    from scipy import sparse
    cols=np.asarray(compact)
    if rows is None:rows=np.arange(len(cols))
    rows=np.asarray(rows)
    width=cols.shape[1]
    if (width and len(rows)==len(cols) and (rows[1:]>rows[:-1]).all()
            and (cols[:,1:]>cols[:,:-1]).all()):
        counts=np.zeros(shape[0]+1,dtype=np.intp)
        counts[rows+1]=width
        np.cumsum(counts,out=counts)
        return sparse.csr_matrix((weights.ravel(),cols.ravel(),counts),shape=shape)
    return sparse.csr_matrix((weights.ravel(),(np.repeat(rows,width),cols.ravel())),shape=shape)
