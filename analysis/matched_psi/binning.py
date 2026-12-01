"""Histogram and bin-boundary rules for the matched-flow PSI analysis."""
from __future__ import annotations

import numpy as np


def finite(values):
    values = np.asarray(values, dtype=float)
    if values.ndim != 1:
        raise ValueError('Expected a one-dimensional feature')
    return values[np.isfinite(values)]


def check_bins(bins):
    if isinstance(bins, bool) or not isinstance(bins, (int, np.integer)) or bins < 2:
        raise ValueError('Bin budget must be an integer at least two')


def legacy_edges(reference, bins=10):
    check_bins(bins)
    ref = finite(reference)
    if not len(ref):
        return None, 'empty'
    edges = np.unique(np.quantile(ref, np.linspace(0., 1., bins+1)))
    if len(edges) < 3:
        values = np.unique(ref)
        if len(values) == 1:
            center = float(values[0])
            tolerance = max(abs(center)*1e-9, 1e-9)
            return np.array([-np.inf, center-tolerance, center+tolerance, np.inf]), 'constant_tolerance'
        return np.r_[-np.inf, (values[:-1]+values[1:])/2., np.inf], 'midpoint_fallback'
    edges[0], edges[-1] = -np.inf, np.inf
    return edges, 'linear_quantiles'


def psi_counts(reference_counts, target_counts):
    a, b = np.asarray(reference_counts, dtype=float), np.asarray(target_counts, dtype=float)
    if a.ndim!=1 or a.shape!=b.shape or np.any(a<0) or np.any(b<0):
        raise ValueError('Invalid histogram shapes or counts')
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('Nonfinite histogram counts')
    if a.sum()==0 or b.sum()==0:
        return None
    pa=np.clip(a/a.sum(),1e-8,1.)
    pb=np.clip(b/b.sum(),1e-8,1.)
    return float(np.sum((pb-pa)*np.log(pb/pa)))


def histogram(reference, target, edges):
    ref, tgt = finite(reference), finite(target)
    if edges is None or not len(ref) or not len(tgt):
        return dict(psi=None, reference_counts=[], target_counts=[])
    edges=np.asarray(edges,dtype=float)
    if len(edges)<2 or not np.isneginf(edges[0]) or not np.isposinf(edges[-1]):
        raise ValueError('Histogram must include both open tails')
    if np.isnan(edges).any() or np.any(np.diff(edges)<0):
        raise ValueError('Invalid histogram edge ordering')
    a=np.histogram(ref,bins=edges)[0]
    b=np.histogram(tgt,bins=edges)[0]
    return dict(psi=psi_counts(a,b), reference_counts=a.tolist(), target_counts=b.tolist())


def order_partition(reference, bins=10):
    check_bins(bins)
    ref=finite(reference)
    if not len(ref):
        return None
    values=np.unique(ref)
    if len(values)==1:
        return dict(kind='constant_exact', center=float(values[0]), cuts=[])
    ordered=np.sort(ref)
    indices=np.ceil(np.arange(1,bins)*len(ref)/bins).astype(int)-1
    cuts=np.unique(ordered[indices])
    cuts=cuts[cuts>values[0]]
    if not len(cuts):
        cuts=values[1:2]
    return dict(kind='observed_order_cuts', cuts=cuts.tolist())


def order_codes(values, partition):
    values=finite(values)
    if partition['kind']=='constant_exact':
        center=partition['center']
        return np.where(values<center,0,np.where(values==center,1,2)),3
    cuts=np.asarray(partition['cuts'],dtype=float)
    return np.searchsorted(cuts,values,side='right'),len(cuts)+1


def order_psi(reference, target, bins=10):
    partition=order_partition(reference,bins)
    if partition is None:
        return dict(psi=None, reference_counts=[], target_counts=[], partition=None)
    a,n=order_codes(reference,partition)
    b,m=order_codes(target,partition)
    assert n==m
    ca,cb=np.bincount(a,minlength=n),np.bincount(b,minlength=n)
    return dict(psi=psi_counts(ca,cb),reference_counts=ca.tolist(),target_counts=cb.tolist(),partition=partition)


def same_histogram(a,b):
    return a['reference_counts']==b['reference_counts'] and a['target_counts']==b['target_counts']


def affine_diagnostic(reference, target, mean, scale, bins=10):
    if not np.isfinite(mean) or not np.isfinite(scale) or scale<=0:
        raise ValueError('Expected a finite positive affine scale')
    ref,tgt=finite(reference),finite(target)
    if not len(ref) or not len(tgt):
        return dict(defined=False)
    rs,ts=(ref-mean)/scale,(tgt-mean)/scale
    if not np.isfinite(rs).all() or not np.isfinite(ts).all():
        raise ValueError('Affine transformation overflow')
    edges,branch=legacy_edges(ref,bins)
    scaled_edges,scaled_branch=legacy_edges(rs,bins)
    mapped_edges=(edges-mean)/scale
    original=histogram(ref,tgt,edges)
    recomputed=histogram(rs,ts,scaled_edges)
    mapped=histogram(rs,ts,mapped_edges)
    unique=np.unique(np.r_[ref,tgt])
    transformed_unique=(unique-mean)/scale
    collisions=int(len(unique)-len(np.unique(transformed_unique)))
    oa,ob=order_psi(ref,tgt,bins),order_psi(rs,ts,bins)
    old_codes=np.r_[np.searchsorted(edges[1:-1],ref,side='right'),
                     np.searchsorted(edges[1:-1],tgt,side='right')]
    mapped_codes=np.r_[np.searchsorted(mapped_edges[1:-1],rs,side='right'),
                        np.searchsorted(mapped_edges[1:-1],ts,side='right')]
    return dict(defined=True,branch=branch,scaled_branch=scaled_branch,
        original=original,recomputed=recomputed,mapped=mapped,
        original_order=oa,scaled_order=ob,
        legacy_histogram_equal=same_histogram(original,recomputed),
        mapped_histogram_equal=same_histogram(original,mapped),
        order_histogram_equal=same_histogram(oa,ob),
        mapped_assignment_changes=int((old_codes!=mapped_codes).sum()),
        edge_count_original=len(edges),edge_count_recomputed=len(scaled_edges),
        mapped_edge_collapses=int((np.diff(mapped_edges)==0).sum()),
        observed_value_collisions=collisions,
        n_reference=len(ref),n_target=len(tgt))
