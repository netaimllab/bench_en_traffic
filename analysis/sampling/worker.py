"""Select nested samples by hashing flow IDs and compute drift at each sample size."""
import base64
import hashlib
import json
import resource
import time
import zlib
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr, wasserstein_distance


def check(ok, message):
    if not ok:
        raise ValueError(message)


def draw_indices(dataset, c, ids, reps):
    check(len(ids) >= 10 and len(set(ids)) == len(ids) and all('|' not in s for s in ids),
          'insufficient support, duplicate, or ambiguous IDs')
    ids_bytes = [s.encode() for s in ids]
    def one(r):
        prefix = f'cc2-v1|{dataset}|{c}|{r}|'.encode()
        return sorted(range(len(ids)), key=lambda i: (hashlib.sha256(prefix + ids_bytes[i]).digest(), ids[i]))[:10]
    return np.array([one(r) for r in reps])


def batch_scores(x, y, ref):
    check(x.shape == y.shape and x.ndim == 3 and x.shape[-1] >= 10 and ref > 0, 'bad score inputs')
    u, v = [np.abs(a).mean(axis=1).astype(float) for a in (x, y)]
    a, b = [np.argsort(-t, axis=-1)[:, :10] for t in (u, v)]
    tko = (a[:, :, None] == b[:, None, :]).sum(axis=(1, 2)) / 10
    ar, br = [rankdata(t, axis=1) for t in (u, v)]
    ar -= ar.mean(axis=1, keepdims=True); br -= br.mean(axis=1, keepdims=True)
    denom = np.linalg.norm(ar, axis=1) * np.linalg.norm(br, axis=1)
    rho = np.divide((ar * br).sum(axis=1), denom, out=np.zeros(len(x)), where=denom!=0).clip(-1, 1)
    su, sv = [t.mean(axis=1).astype(float) for t in (x, y)]
    active = np.maximum(abs(su), abs(sv)) >= 1e-6
    sign = np.divide(((np.sign(su) == np.sign(sv)) & active).sum(axis=1), active.sum(axis=1),
                     out=np.ones(len(x)), where=active.any(axis=1))
    # For equal sample sizes, W1 is the mean absolute difference between sorted values.
    w1 = np.abs(np.sort(x.astype(float), axis=1) - np.sort(y.astype(float), axis=1)).mean(axis=(1,2))
    rank = ((1-tko) + (1-rho)/2)/2
    edi = (2*rank + 1-sign + np.minimum(w1/ref, 1))/4
    result = np.column_stack([tko, rho, sign, w1, edi, rank])
    check(np.isfinite(result).all(), 'nonfinite score')
    return result


def scalar_witness(dataset, c, r, budget, ends, ids_selected, ref):
    samples = []
    for (ids, x), actual in zip(ends, ids_selected):
        ordered = sorted(zip(ids, x), key=lambda z: (
            hashlib.sha256('|'.join(map(str, ['cc2-v1', dataset, c, r, z[0]])).encode()).hexdigest(), z[0]))
        chosen = ordered[:budget]
        check([s for s,_ in chosen] == actual, 'sample ID disagreement')
        samples.append(np.array([a for _,a in chosen]))
    u, v = samples
    a, b = [np.mean(np.abs(t), axis=0).astype(float) for t in samples]
    top = lambda t:set(np.argsort(-t)[:10])
    tko = len(top(a) & top(b))/10
    rho = spearmanr(a, b).statistic if np.ptp(a) and np.ptp(b) else 0.
    signs = [np.sign(i)==np.sign(j) for i,j in zip(u.mean(axis=0),v.mean(axis=0)) if max(abs(float(i)),abs(float(j)))>=1e-6]
    sign = sum(signs)/len(signs) if signs else 1.
    w = float(np.mean([wasserstein_distance(i,j) for i,j in zip(u.T,v.T)]))
    rank = ((1-tko)+(1-rho)/2)/2
    return np.array([tko,rho,sign,w,(1-tko+(1-rho)/2+1-sign+min(w/ref,1))/4,rank])


def run(spec):
    start=time.monotonic(); reps=spec['reps']; mode=spec['mode']
    info={e['key']:e for e in spec['endpoints']}
    @lru_cache(maxsize=4)
    def endpoint(key):
        e=info[key]; folder=Path(e['folder']); suffix=e['suffix']
        files=[folder/('local_shap'+suffix+'.npy'), folder/('local_shap_meta'+suffix+'.csv')]
        for path, digest in zip(files,e['hashes']):
            with path.open('rb') as f: check(hashlib.file_digest(f,'sha256').hexdigest()==digest,'changed input: '+key)
        x=np.load(files[0],mmap_mode='r',allow_pickle=False); m=pd.read_csv(files[1],dtype={'sample_id':str})
        check(x.shape==(len(m),e['features']) and m.sample_id.notna().all() and m.sample_id.is_unique,'metadata shape/ID')
        correct=m.label.eq(m.y_pred).to_numpy(); y=m.label.to_numpy()
        check(np.array_equal(np.bincount(y[correct],minlength=50),e['correct']),'correct-support mismatch')
        return {c:(m.loc[correct & (y==c),'sample_id'].tolist(), x[correct & (y==c)])
                for c in spec['panel'][e['dataset']+':'+e['model']]}
    for p in spec['pairs']:
        ds=p['dataset']; classes=spec['panel'][ds+':'+p['model']]; keys=p['endpoints']
        data=[endpoint(k) for k in keys]
        ref=spec['refs'][ds]; total=np.zeros((2,len(reps),2)); err=0.; witnesses=0
        for c in classes:
            ends=[d[c] for d in data]
            draws=[draw_indices(ds,c,ids,reps) for ids,_ in ends]
            for j,budget in enumerate([5,10]):
                vals=[x[d[:,:budget]] for (_,x),d in zip(ends,draws)]
                scored=batch_scores(*vals,ref)
                total[j]+=scored[:,4:]
                if mode=='pilot' and c in (classes[0],classes[-1]):
                    for t in (0,len(reps)-1):
                        ids=[[names[i] for i in indices[t,:budget]] for (names,_),indices in zip(ends,draws)]
                        independent=scalar_witness(ds,c,reps[t],budget,ends,ids,ref)
                        err=max(err,float(np.max(abs(independent-scored[t])))); witnesses+=1
            check(err <= 1e-10,'scalar and vector scores disagree')
        means=total/len(classes)
        check(np.isfinite(means).all() and means.min()>=-1e-12 and means.max()<=1+1e-12,'invalid pair result')
        blob=means.astype('<f8').tobytes()
        rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss # Linux KiB
        check(rss<1.5*1024**2 and time.monotonic()-start<900,'resource bound')
        print(json.dumps(dict(**p,n=len(classes),witnesses=witnesses,error=err,rss_kib=rss,
                   digest=hashlib.sha256(blob).hexdigest(),values=base64.b64encode(zlib.compress(blob)).decode())),flush=True)
    print(json.dumps(dict(status='complete',pairs=len(spec['pairs']),reps=reps,seconds=time.monotonic()-start)),flush=True)
