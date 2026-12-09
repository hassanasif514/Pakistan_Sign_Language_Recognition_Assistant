"""Exhaustive small parameter grids using signer-disjoint folds."""
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import joblib
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import ParameterGrid
from sklearn.base import clone
from .split_data import ROOT,DATA,OUT,FEATURES,ALL,PRIMARY,GAAF,clean_label
from .evaluate import RESULTS,scores

MODELS=ROOT/'signer_models'

def xy(d):
    return d[FEATURES].to_numpy(dtype=float),d.class_id.to_numpy(dtype=int)

def old_data(m,aug,mirror):
    d=pd.read_csv(DATA/('augmented_features.csv' if aug else 'features.csv'))
    d['class_id']=d.label.map(clean_label).map(m.set_index('urdu_label').class_id)

    d=d.dropna(subset=['class_id']).copy()
    d['class_id']=d.class_id.astype(int)

    if aug:
        o=old_data(m,False,False)
        d=pd.concat([d[d.class_id.ne(GAAF)],o[o.class_id.eq(GAAF)]],ignore_index=True)

    if mirror:
        d[[f'point_{i}_x' for i in range(21)]]*=-1

    return d[FEATURES+['class_id']]

def specs():
    return {
        'knn_baseline':(make_pipeline(StandardScaler(),KNeighborsClassifier(n_neighbors=5)),[{}]),

        'knn_tuned':(make_pipeline(StandardScaler(),KNeighborsClassifier()),list(ParameterGrid({'kneighborsclassifier__n_neighbors':[1,3,5,7,11,15]}))),

        'svm':(make_pipeline(StandardScaler(),SVC(cache_size=256)),list(ParameterGrid([{'svc__kernel':['linear'],'svc__C':[.1,1]},{'svc__kernel':['rbf'],'svc__C':[1,10],'svc__gamma':['scale']}]))),

        'rf': (
    RandomForestClassifier(random_state=42, n_jobs=1),
    list(ParameterGrid({
        'n_estimators': [50, 100],
        'max_depth': [10, 15, 20, None],
        'min_samples_leaf': [2, 4, 6],
        'min_samples_split': [2, 5]
    }))
)
    }

def add_old(d,o):
    return pd.concat([d[FEATURES+['class_id']],o],ignore_index=True) if o is not None else d

def orientation_probe(orig,m):
    rows=[]
    shared=set(old_data(m,False,False).class_id)&set(PRIMARY)

    X,y=xy(orig[orig.class_id.isin(shared)])

    for mirror in (False,True):
        model=make_pipeline(StandardScaler(),SVC(kernel='rbf',C=10)).fit(*xy(old_data(m,False,mirror)))
        rows.append({'mirror_old_x':mirror,**scores(y,model.predict(X),sorted(shared))})

    pd.DataFrame(rows).to_csv(RESULTS/'orientation_probe.csv',index=False)

    return max(rows,key=lambda r:r['f1'])['mirror_old_x']

def run_arm(args):
    arm,mirror=args

    train=pd.read_csv(OUT/'train_augmented.csv')
    orig=pd.read_csv(OUT/'train_original.csv')
    val=pd.read_csv(OUT/'validation.csv')
    m=pd.read_csv(OUT/'class_id_mapping.csv')
    folds=json.loads((OUT/'cv_folds.json').read_text())

    aug=arm.endswith('augmented')
    combined=arm.startswith('combined')
    d=train if aug else orig

    old=old_data(m,aug,mirror) if combined else None

    X,y=xy(add_old(d,old))
    Xv,yv=xy(val)
    Xt,yt=xy(orig[orig.class_id.ne(GAAF)])

    fold_arrays=[]

    for f in folds:
        t=d[d.group_id.isin(f['fit_groups'])]
        v=orig[orig.group_id.isin(f['hold_groups']) & orig.class_id.ne(GAAF)]

        assert not set(t.group_id)&set(v.group_id)

        fold_arrays.append((*xy(add_old(t,old)),*xy(v)))

    log=[]
    grid=[]

    for key,(est,params_list) in specs().items():
        started=time.time()
        best=None

        for params in params_list:
            rows=[]

            for a,b,c,e in fold_arrays:
                model=clone(est).set_params(**params).fit(a,b)
                rows.append(scores(e,model.predict(c)))

            f1=float(np.mean([r['f1'] for r in rows]))
            acc=float(np.mean([r['accuracy'] for r in rows]))

            item={'name':f'{key}_{arm}','params':json.dumps(params,sort_keys=True),'cv_f1':f1,'cv_accuracy':acc}
            grid.append(item)

            if best is None or f1>best['cv_f1']:
                best=item|{'parameters':params}

        model=clone(est).set_params(**best['parameters']).fit(X,y)
        name=f'{key}_{arm}'

        joblib.dump(model,MODELS/f'{name}.joblib',compress=3)

        v=scores(yv,model.predict(Xv))
        tr=scores(yt,model.predict(Xt))

        row={'name':name,'model':key,'arm':arm,'train_rows':len(X),'old_rows':len(old) if old is not None else 0,'old_x_reflected':mirror if combined else False,'parameters':best['params'],'cv_f1':best['cv_f1'],'cv_accuracy':best['cv_accuracy'],'train_accuracy':tr['accuracy'],**v,'elapsed_seconds':round(time.time()-started,2)}

        log.append(row)
        print(name,'CV',round(best['cv_f1'],4),'val',round(v['f1'],4),'seconds',row['elapsed_seconds'],flush=True)

        pd.DataFrame(log).to_csv(RESULTS/f'{arm}_progress.csv',index=False)
        pd.DataFrame(grid).to_csv(RESULTS/f'{arm}_grid.csv',index=False)

    return log,grid

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--include-combined',action='store_true')
    ap.add_argument('--workers',type=int,default=2)
    a=ap.parse_args()

    RESULTS.mkdir(exist_ok=True)
    MODELS.mkdir(exist_ok=True)

    orig=pd.read_csv(OUT/'train_original.csv')
    m=pd.read_csv(OUT/'class_id_mapping.csv')

    mirror=orientation_probe(orig,m) if a.include_combined else False

    arms=['ualpha_original','ualpha_augmented']+(['combined_original','combined_augmented'] if a.include_combined else [])

    log=[]
    grid=[]

    if a.workers>1:
        with ProcessPoolExecutor(max_workers=min(a.workers,len(arms))) as pool:
            for l,g in pool.map(run_arm,[(arm,mirror) for arm in arms]):
                log.extend(l)
                grid.extend(g)

    else:
        for arm in arms:
            l,g=run_arm((arm,mirror))
            log.extend(l)
            grid.extend(g)

    table=pd.DataFrame(log).sort_values(['arm','model'])
    table.to_csv(RESULTS/'validation_comparison.csv',index=False)
    pd.DataFrame(grid).to_csv(RESULTS/'grid_search.csv',index=False)

    primary=table[table.arm.str.startswith('ualpha')].sort_values(['f1','cv_f1'],ascending=False).iloc[0]
    best_all=table.sort_values(['f1','cv_f1'],ascending=False).iloc[0]

    selection={'selected':primary['name'],'best_exploratory':best_all['name'],'selection_rule':'highest validation macro F1 among UAlpha-only candidates; combined exploratory pending orientation and cross-dataset signer verification','all_class_ids':ALL,'primary_eval_classes':PRIMARY,'old_x_reflected':mirror if a.include_combined else None}

    (MODELS/'selection.json').write_text(json.dumps(selection,indent=2))
    print(selection,flush=True)

if __name__=='__main__':
    main()