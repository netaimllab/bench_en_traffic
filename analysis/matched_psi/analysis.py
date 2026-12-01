"""Full-grid per-class calculation, including explicit unavailable conditions."""
import numpy as np
from .engine import draw_indices,evaluate,id_hash,make_partitions,resample
from .binning import affine_diagnostic


def class_record(run,cls,cache,ids,categories,ledger,scaler=None,repeats=50):
    result=dict(class_id=cls,ledger=ledger,baselines=[],panels=[],draw_ledger=[],
                source_ids={g:{r:list(map(str,v)) for r,v in roles.items()} for g,roles in ids.items()},
                affine=[])
    n_features=len(categories);empty=np.empty((0,n_features))
    draws={};reasons={}
    for pool in ['broad','attribution']:
        reason=None
        if pool not in ids:reason='unavailable_original_broad_cohort'
        elif min(len(ids['correct'][r]) for r in ['train','test'])==0:reason='zero_correct_endpoint'
        elif any(len(ids[pool][r])<len(ids['correct'][r]) for r in ['train','test']):reason='insufficient_source_pool'
        reasons[pool]=reason
        if reason:continue
        draws[pool]={}
        for role in ['train','test']:
            key=[run['dataset'],run['config'],run['seed'],run['model'],cls,pool,role]
            ordered,indices,hashes=draw_indices(ids[pool][role],len(ids['correct'][role]),key,repeats)
            if not np.array_equal(ordered,ids[pool][role]):raise ValueError('Pool ordering mismatch')
            draws[pool][role]=indices
            result['draw_ledger'].append(dict(class_id=cls,pool=pool,role=role,key=key,n_pool=len(ordered),
                n_draw=len(ids['correct'][role]),pool_ids_sha256=id_hash(ordered),draw_ids_sha256=hashes))
    for representation in ['raw','transformed']:
        fixed=cache.get('broad',{}).get(representation,{}).get('train',empty)
        for rule in ['legacy','order']:
            for bins in [5,10]:
                partitions=make_partitions(fixed,rule,bins)
                for policy in ['fixed_broad','reestimated']:
                    common=dict(class_id=cls,representation=representation,rule=rule,bins=bins,policy=policy)
                    for cohort in ['broad','attribution','correct']:
                        reason=None
                        if cohort not in cache:reason='unavailable_original_broad_cohort'
                        elif policy=='fixed_broad' and 'broad' not in cache:reason='unavailable_fixed_reference'
                        row=dict(common,cohort=cohort,status='unavailable' if reason else 'computed',reason=reason)
                        if not reason:
                            a,b=[cache[cohort][representation][r] for r in ['train','test']]
                            parts=partitions if policy=='fixed_broad' else make_partitions(a,rule,bins)
                            row.update(n_reference=len(a),n_target=len(b),**evaluate(a,b,parts))
                        result['baselines'].append(row)
                    for pool in ['broad','attribution']:
                        reason=reasons[pool]
                        if not reason and policy=='fixed_broad' and 'broad' not in cache:reason='unavailable_fixed_reference'
                        row=dict(common,pool=pool,status='unavailable' if reason else 'computed',reason=reason)
                        if not reason:
                            a,b=[cache[pool][representation][r] for r in ['train','test']]
                            row.update(resample(a,b,draws[pool]['train'],draws[pool]['test'],rule,bins,policy,fixed,categories))
                        result['panels'].append(row)
    if scaler is not None:
        for cohort in cache:
            a,b=[cache[cohort]['imputed'][r] for r in ['train','test']]
            for bins in [5,10]:
                for j in range(n_features):
                    result['affine'].append(dict(cohort=cohort,bins=bins,feature_index=j,
                        **affine_diagnostic(a[:,j],b[:,j],scaler.mean_[j],scaler.scale_[j],bins)))
    return result
