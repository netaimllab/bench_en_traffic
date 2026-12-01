"""Summarize class-level associations between feature PSI and explanation drift."""
from collections import Counter
from itertools import product
import numpy as np
from scipy.stats import rankdata

KEYS = list(product(('raw','transformed'), ('legacy','order'), (5,10),
                    ('fixed_broad','reestimated'), ('broad','attribution','correct','draw_broad','draw_attribution')))
PRIMARY = ('transformed','legacy',10,'reestimated','correct')
THRESHOLDS = (1,10,20,50)


def pack_class(row, categories):
    cls, ledger = row['class_id'], row['ledger']
    if cls != ledger['class_id']:
        raise ValueError('class identity mismatch')
    data = {}
    unavailable = set()
    for table in ('baselines','panels'):
        for x in row[table]:
            name = x['cohort'] if table == 'baselines' else 'draw_' + x['pool']
            k = (x['representation'],x['rule'],x['bins'],x['policy'],name)
            if k in data or x['class_id'] != cls:
                raise ValueError('duplicate condition or wrong class')
            if x['status'] == 'unavailable':
                if not x['reason']: raise ValueError('missing reason')
                unavailable.add(x['reason'])
                data[k] = None
                continue
            if x['status'] != 'computed': raise ValueError('unknown status')
            values = x['psi'] if table == 'baselines' else x['scores']
            a = np.asarray(values, dtype=float)
            shape = (len(categories),) if table == 'baselines' else (50,len(categories))
            if a.shape != shape or np.isinf(a).any() or np.any(a < 0):
                raise ValueError('invalid PSI array')
            data[k] = np.atleast_2d(a)
    if set(data) != set(KEYS): raise ValueError('condition grid mismatch')
    result = {'class_id':cls, 'edi':ledger['edi'], 'support':ledger['min_correct_support'],
              'missing_conditions':sorted(unavailable), 'values':{}}
    if result['support'] != min(ledger['n_correct_train'], ledger['n_correct_test']):
        raise ValueError('inconsistent endpoint support')
    if (result['edi'] is None) != (result['support'] == 0):
        raise ValueError('undefined EDI/support mismatch')
    if result['edi'] is None: return result
    if not np.isfinite(result['edi']) or not 0 <= result['edi'] <= 1:
        raise ValueError('invalid EDI')
    for panel in ('primary','common'):
        keys = [PRIMARY] if panel == 'primary' else KEYS
        if any(data[k] is None for k in keys): continue
        mask = np.logical_and.reduce([np.isfinite(data[k]).all(axis=0) for k in keys])
        for cat in sorted(set(categories)):
            sel = mask & (np.array(categories) == cat)
            if not sel.any(): continue
            # Compute conditional percentiles for all size controls in one call.
            draws = [k for k in keys if k[-1].startswith('draw_')]
            baselines = [k for k in keys if not k[-1].startswith('draw_')]
            values = {k:(float(np.mean(data[k][0,sel])),None,None) for k in baselines}
            if draws:
                mat = np.array([np.mean(data[k][:,sel],axis=1) for k in draws])
                q = np.quantile(mat,[.5,.05,.95],axis=1)
                values.update({k:tuple(map(float,q[:,i])) for i,k in enumerate(draws)})
            result['values'][panel,cat] = (int(sel.sum()),values)
    return result


FIELDS = ('panel','category','support','condition','n','missing_edi','below_support',
          'missing_condition','no_finite_features','selected_features','possible_features',
          'rho','reason','median_psi','median_draw_p05','median_draw_p95')


def coefficients(matrix, outcome):
    if len(outcome) < 3: return [(None,'n_lt_3')] * len(matrix)
    y = rankdata(outcome)
    y -= y.mean()
    if not np.any(y): return [(None,'constant_edi')] * len(matrix)
    x = rankdata(matrix, axis=1)
    x -= x.mean(axis=1,keepdims=True)
    den = np.linalg.norm(x,axis=1)*np.linalg.norm(y)
    return [(float(np.clip(a/b,-1,1)),None) if b else (None,'constant_psi')
            for a,b in zip(x @ y,den)]


def summarize(classes, categories, expected=range(50)):
    if [x['class_id'] for x in classes] != list(expected):
        raise ValueError('incomplete or misordered class ledger')
    rows = []
    for panel,cat,threshold in product(('primary','common'),sorted(set(categories)),THRESHOLDS):
        used, omitted = [], Counter()
        for c in classes:
            if c['edi'] is None: omitted['missing_edi'] += 1
            elif c['support'] < threshold: omitted['below_support'] += 1
            elif panel == 'common' and c['missing_conditions']: omitted['missing_condition'] += 1
            elif (panel,cat) not in c['values']: omitted['no_finite_features'] += 1
            else: used.append(c)
        keys = [PRIMARY] if panel == 'primary' else KEYS
        items = [c['values'][panel,cat] for c in used]
        values = np.array([[v[k] for _,v in items] for k in keys],dtype=float).reshape(len(keys),len(items),3)
        coefs = coefficients(values[:,:,0], [c['edi'] for c in used])
        med = np.median(values[:,:,0],axis=1) if used else [None]*len(keys)
        for i,k in enumerate(keys):
            lo,hi = (np.median(values[i,:,1:],axis=0) if used and k[-1].startswith('draw_') else (None,None))
            rows.append([panel,cat,threshold,KEYS.index(k),len(used),*[omitted[s] for s in FIELDS[5:9]],
                         sum(n for n,_ in items),len(items)*categories.count(cat),*coefs[i],med[i],lo,hi])
    return rows
