"""Build signer-disjoint splits with explicit Gaaf metadata quarantine."""
from pathlib import Path
import json
import hashlib
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, GroupKFold

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'processed_dataset'
OUT=DATA/'signer_splits'
FEATURES=[f'point_{i}_{a}' for i in range(21) for a in 'xy']+[f'{f}_angle_{i}' for f in ('thumb','index','middle','ring','pinky') for i in range(1,4)]

ALL=list(range(36))
GAAF=26
PRIMARY=[x for x in ALL if x!=GAAF]

def clean_label(s):
    import unicodedata
    return ''.join(c for c in str(s) if unicodedata.category(c)!='Cf').strip()

def main():
    OUT.mkdir(parents=True,exist_ok=True)

    d=pd.read_csv(DATA/'ualpha/new_augmented_features.csv')
    m=pd.read_csv(DATA/'ualpha/class_id_mapping.csv')

    assert m.class_id.tolist()==ALL and m.urdu_label.is_unique
    assert set(d.class_id)==set(ALL) and list(d.columns[5:])==FEATURES
    assert not d.isna().any().any() and np.isfinite(d[FEATURES]).all().all()
    assert d.is_original.dtype==bool
    assert d.english_label.eq(d.class_id.map(m.set_index('class_id').english_label)).all()
    assert d.groupby(FEATURES,sort=False).group_id.nunique().max()==1, 'Cross-signer duplicate vectors'

    d['row_id']=np.arange(len(d))
    d=d.drop_duplicates(subset=[c for c in d if c!='row_id']).copy()

    for seed in range(42,1042):
        a,b=next(GroupShuffleSplit(n_splits=1,test_size=26,random_state=seed).split(d,groups=d.group_id))
        dev,rest=d.iloc[a],d.iloc[b]

        c,e=next(GroupShuffleSplit(n_splits=1,test_size=.5,random_state=seed).split(rest,groups=rest.group_id))
        val,test=rest.iloc[c],rest.iloc[e]

        if not all(set(s[s.is_original & s.class_id.ne(GAAF)].class_id)==set(PRIMARY) and set(s.class_id)==set(ALL) for s in (dev,val,test)):
            continue

        folds=[]

        for fit,hold in GroupKFold(n_splits=3).split(dev,groups=dev.group_id):
            tr,va=dev.iloc[fit],dev.iloc[hold]

            if set(tr.class_id)!=set(ALL) or set(va[va.is_original & va.class_id.ne(GAAF)].class_id)!=set(PRIMARY):
                break

            folds.append({'fit_groups':sorted(map(int,tr.group_id.unique())), 'hold_groups':sorted(map(int,va.group_id.unique()))})

        if len(folds)==3:
            break

    else:
        raise RuntimeError('No feasible group split')

    for x,y in [(dev,val),(dev,test),(val,test)]:
        assert not set(x.group_id)&set(y.group_id)

    splits={'train_original':dev[dev.is_original | dev.class_id.eq(GAAF)],'train_augmented':dev,
        'validation':val[val.is_original & val.class_id.ne(GAAF)],'test':test[test.is_original & test.class_id.ne(GAAF)],
        'validation_gaaf_mixed':val[val.class_id.eq(GAAF)],'test_gaaf_mixed':test[test.class_id.eq(GAAF)]}

    for name,frame in splits.items():
        frame.to_csv(OUT/f'{name}.csv',index=False)
        print(name,len(frame),frame.group_id.nunique(),'groups',frame.class_id.nunique(),'classes')

    manifest=pd.concat([s[['row_id','group_id','class_id','is_original']].assign(split=name) for name,s in [('train',dev),('validation',val),('test',test)]])

    manifest.to_csv(OUT/'split_manifest.csv',index=False)

    (OUT/'cv_folds.json').write_text(json.dumps(folds,indent=2))
    (OUT/'feature_columns.json').write_text(json.dumps(FEATURES,indent=2))

    m.to_csv(OUT/'class_id_mapping.csv',index=False,encoding='utf-8-sig')

    summary={'seed':seed,'deduplicated_rows':len(d),'groups':{k:int(s.group_id.nunique()) for k,s in [('train',dev),('validation',val),('test',test)]},'gaaf_policy':'all Gaaf training rows shared across both arms; excluded from primary evaluation; separate mixed-image holdout','primary_classes':PRIMARY,'source_sha256':hashlib.sha256((DATA/'ualpha/new_augmented_features.csv').read_bytes()).hexdigest()}

    (OUT/'split_info.json').write_text(json.dumps(summary,indent=2))

    for k,f in enumerate(folds):
        print('CV',k+1,len(f['fit_groups']),len(f['hold_groups']))

if __name__=='__main__':
    main()