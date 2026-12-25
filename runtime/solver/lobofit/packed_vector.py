import numpy as np
def _packed_chunk(weights,capacity,baseline):
    result=baseline.copy()
    finite=np.all(np.isfinite(weights),axis=1)
    rows=np.flatnonzero(finite)
    if not len(rows):return result
    w=np.maximum(weights[rows],0)
    order=np.argsort(-w,axis=1,kind='stable')[:,:capacity]
    top=np.take_along_axis(w,order,axis=1)
    totals=top.sum(1)
    valid=totals>1e-12
    rows=rows[valid];order=order[valid];top=top[valid];totals=totals[valid]
    if not len(rows):return result
    scaled=top/totals[:,None]*255.
    q=np.floor(scaled).astype(int)
    rank=np.argsort(-(scaled-q),axis=1,kind='stable')
    left=255-q.sum(1);left=np.where(left<0,np.maximum(0,q.shape[1]+left),left)
    add=np.arange(q.shape[1])[None,:]<left[:,None]
    np.put_along_axis(q,rank,np.take_along_axis(q,rank,axis=1)+add,axis=1)
    candidate=np.zeros((len(rows),weights.shape[1]))
    np.put_along_axis(candidate,order,q/255.,axis=1)
    delta=np.abs(candidate-baseline[rows]).sum(1)>2/255
    result[rows[delta]]=candidate[delta]
    return result
def packed_vector(weights,capacity,baseline):
    result=baseline.copy()
    step=max(1,min(1024,65536//max(1,weights.shape[1])))
    for start in range(0,len(weights),step):
        end=min(start+step,len(weights))
        result[start:end]=_packed_chunk(weights[start:end],capacity,baseline[start:end])
    return result
