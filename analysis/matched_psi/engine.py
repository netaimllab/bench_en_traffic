"""Compute PSI using reference-derived bins and reproducibly subsample each endpoint."""
import hashlib
import json
import numpy as np
from .binning import legacy_edges,order_partition,order_codes,psi_counts


def id_hash(ids):
    return hashlib.sha256(('\n'.join(map(str,ids))+'\n').encode()).hexdigest()


def ordered_ids(ids):
    ids=list(ids);encoded=list(map(str,ids))
    if len(encoded)!=len(set(encoded)):
        raise ValueError('Duplicate IDs or string-encoding collision')
    return np.asarray([ids[i] for i in sorted(range(len(ids)),key=lambda i:encoded[i])],dtype=object)


def draw_indices(ids,n,key,repeats=50):
    ids=ordered_ids(ids)
    if isinstance(n,bool) or int(n)!=n or not 0<=n<=len(ids):
        raise ValueError('Invalid sample budget or insufficient pool')
    if not isinstance(repeats,int) or repeats<=0:raise ValueError('Invalid repeat count')
    if len(key)!=7:raise ValueError('Expected dataset/config/seed/model/class/pool/role key')
    draws=[];hashes=[]
    for rep in range(repeats):
        encoded=json.dumps([20261125]+list(key[:-1])+[rep,key[-1]],separators=(',',':'),ensure_ascii=True)
        seed=int.from_bytes(hashlib.sha256(encoded.encode()).digest()[:16],'big')
        draw=np.sort(np.random.Generator(np.random.PCG64(seed)).choice(len(ids),size=int(n),replace=False))
        draws.append(draw);hashes.append(id_hash(ids[draw]))
    return ids,np.asarray(draws,dtype=int),hashes


def partition(reference,rule,bins):
    if rule=='legacy':
        edges,branch=legacy_edges(reference,bins)
        return None if edges is None else dict(rule=rule,edges=edges,branch=branch)
    if rule=='order':
        p=order_partition(reference,bins)
        return None if p is None else dict(rule=rule,order=p,branch=p['kind'])
    raise ValueError('Unknown bin definition')


def count(values,p):
    v=np.asarray(values,float)
    if v.ndim!=1:raise ValueError('Expected one feature')
    v=v[np.isfinite(v)]
    if p is None:return []
    if p['rule']=='legacy':return np.histogram(v,bins=p['edges'])[0].tolist()
    codes,n=order_codes(v,p['order'])
    return np.bincount(codes,minlength=n).tolist()


def evaluate(reference,target,partitions):
    a,b=np.asarray(reference,float),np.asarray(target,float)
    if a.ndim!=2 or b.ndim!=2 or a.shape[1]!=b.shape[1] or len(partitions)!=a.shape[1]:
        raise ValueError('Feature schema mismatch')
    out=dict(psi=[],reference_counts=[],target_counts=[],finite_reference=[],finite_target=[],
             partition_defined=[],branch=[])
    for j,p in enumerate(partitions):
        ca,cb=count(a[:,j],p),count(b[:,j],p)
        out['reference_counts'].append(ca);out['target_counts'].append(cb)
        out['finite_reference'].append(int(np.isfinite(a[:,j]).sum()))
        out['finite_target'].append(int(np.isfinite(b[:,j]).sum()))
        out['partition_defined'].append(p is not None)
        out['branch'].append(p['branch'] if p is not None else 'empty_reference_partition')
        out['psi'].append(psi_counts(ca,cb) if p is not None else None)
    return out


def make_partitions(reference,rule,bins):
    a=np.asarray(reference,float)
    if a.ndim!=2:raise ValueError('Expected feature matrix')
    return [partition(a[:,j],rule,bins) for j in range(a.shape[1])]


def categories_of(scores,categories):
    a=np.asarray(scores,float)
    if a.ndim!=2 or a.shape[1]!=len(categories):raise ValueError('Category/schema mismatch')
    result={}
    for category in sorted(set(categories)):
        x=a[:,[i for i,c in enumerate(categories) if c==category]]
        n=np.isfinite(x).sum(axis=1)
        means=np.divide(np.nansum(x,axis=1),n,out=np.full(len(a),np.nan),where=n>0)
        result[category]=dict(mean=[float(v) if np.isfinite(v) else None for v in means],n_features=n.tolist())
    return result


def resample(reference,target,draws_reference,draws_target,rule,bins,policy,fixed_reference,categories):
    a,b=np.asarray(reference,float),np.asarray(target,float)
    da,db=np.asarray(draws_reference),np.asarray(draws_target)
    if da.ndim!=2 or db.ndim!=2 or len(da)!=len(db):raise ValueError('Mismatched draw shapes')
    if policy not in ('fixed_broad','reestimated'):raise ValueError('Unknown partition policy')
    for matrix,n in [(da,len(a)),(db,len(b))]:
        if not np.issubdtype(matrix.dtype,np.integer) or np.any(matrix<0) or np.any(matrix>=n):
            raise ValueError('Draw index out of bounds')
        if any(len(np.unique(row))!=len(row) for row in matrix):raise ValueError('Replacement detected')
    fixed=make_partitions(fixed_reference,rule,bins)
    scores=[];witnesses=[]
    for rep,(ia,ib) in enumerate(zip(da,db)):
        x,y=a[ia],b[ib]
        parts=fixed if policy=='fixed_broad' else make_partitions(x,rule,bins)
        score=evaluate(x,y,parts)
        scores.append(score['psi'])
        if rep in (0,len(da)-1):witnesses.append(dict(replicate=rep,**score))
    return dict(scores=scores,categories=categories_of(scores,categories),witnesses=witnesses)
