"""Exhaustive cosine maxima using sparse queries and tiled dense references.

Zero query columns can be omitted exactly. Reference norms remain unchanged.
Every reference row is visited; no approximate search or candidate filtering.
"""
from pathlib import Path
import time
import numpy as np
import torch
from scipy import sparse


def scores(reference, labels, query, nlabels, out, event=None, reference_batch=4096, query_batch=8192):
    started=time.monotonic()
    labels=np.asarray(labels,dtype=np.int64)
    assert reference.shape[0]==len(labels) and reference.shape[1]==query.shape[1]
    assert 0<=labels.min()<=labels.max()<nlabels
    query=query.tocsr().astype(np.float32,copy=False)
    columns=np.unique(query.indices)
    q=query[:,columns].tocsr()
    result=np.lib.format.open_memmap(out,mode='w+',dtype=np.float32,shape=(q.shape[0],nlabels))
    result[:]=-1e6;result[:,np.unique(labels)]=0
    if not len(columns):result.flush();return result
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    qgpu=[]
    with torch.inference_mode():
        for lo in range(0,q.shape[0],query_batch):
            b=q[lo:lo+query_batch]
            qt=torch.sparse_csr_tensor(torch.as_tensor(b.indptr.astype(np.int64),device='cuda'),
                torch.as_tensor(b.indices.astype(np.int64),device='cuda'),
                torch.as_tensor(b.data,device='cuda'),size=b.shape,device='cuda')
            top=torch.as_tensor(np.array(result[lo:lo+b.shape[0]]),device='cuda')
            qgpu.append((lo,qt,top))
        blocks=(reference.shape[0]+reference_batch-1)//reference_batch
        for number,lo in enumerate(range(0,reference.shape[0],reference_batch),1):
            hi=min(lo+reference_batch,reference.shape[0])
            # Omitted columns have exactly zero query entries. Do not renormalize.
            dense=np.ascontiguousarray(reference[lo:hi][:,columns].toarray().T)
            bank=torch.as_tensor(dense,device='cuda')
            target=torch.as_tensor(labels[lo:hi],device='cuda')
            for qlo,qt,top in qgpu:
                product=torch.sparse.mm(qt,bank)
                assert bool(torch.isfinite(product).all())
                top.scatter_reduce_(1,target[None,:].expand(product.shape[0],-1),product,reduce='amax',include_self=True)
                del product
            del bank,target,dense
            if event and (number%25==0 or number==blocks):
                event('query_sparse_retrieval_progress',blocks=number,total_blocks=blocks,
                      reference_rows=hi,query_rows=q.shape[0],seconds=time.monotonic()-started)
        for lo,qt,top in qgpu:result[lo:lo+top.shape[0]]=top.cpu().numpy()
    result.flush()
    return result
