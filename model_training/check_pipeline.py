"""Sanity checks for the supplied data, partitions and deployed model."""
import json,hashlib
import numpy as np
import pandas as pd
import joblib
from .split_data import DATA,OUT,ALL,GAAF,PRIMARY
from .train_models import MODELS,xy

def main():
    info=json.loads((OUT/'split_info.json').read_text())
    assert info['source_sha256']==hashlib.sha256((DATA/'ualpha/new_augmented_features.csv').read_bytes()).hexdigest()

    m=pd.read_csv(OUT/'split_manifest.csv')
    assert m.row_id.is_unique and len(m)==info['deduplicated_rows']
    assert m.groupby('group_id').split.nunique().max()==1

    t=pd.read_csv(OUT/'train_original.csv')
    a=pd.read_csv(OUT/'train_augmented.csv')
    v=pd.read_csv(OUT/'validation.csv')
    e=pd.read_csv(OUT/'test.csv')

    assert set(t.row_id)<=set(a.row_id) and set(t.class_id)==set(ALL)==set(a.class_id)
    assert set(t[t.class_id.eq(GAAF)].row_id)==set(a[a.class_id.eq(GAAF)].row_id)

    for d in (v,e):
        assert d.is_original.all() and set(d.class_id)==set(PRIMARY)

    for d,n in [(a,'train'),(v,'validation'),(e,'test')]:
        assert set(d.row_id)<=set(m[m.split.eq(n)].row_id)

    for f in json.loads((OUT/'cv_folds.json').read_text()):
        fit,hold=set(f['fit_groups']),set(f['hold_groups'])
        assert not fit&hold and fit|hold==set(a.group_id)
        assert set(a[a.group_id.isin(fit)].class_id)==set(ALL)
        assert set(t[t.group_id.isin(hold)&t.class_id.ne(GAAF)].class_id)==set(PRIMARY)

    model=joblib.load(MODELS/'psl_model.joblib')
    assert list(model.classes_)==ALL and model.n_features_in_==57

    x,y=xy(e.head(1))
    assert x.shape==(1,57) and int(model.predict(x)[0]) in ALL

    print('PASS: source fingerprint, disjoint signer groups, original-only primary evaluation, Gaaf policy, fold class coverage, 57 inputs, 36 outputs, saved-model prediction')

if __name__=='__main__':
    main()