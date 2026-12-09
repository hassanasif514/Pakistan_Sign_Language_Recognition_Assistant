"""Development-only ablation and audit. Never accesses the final test data."""
import json
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from .split_data import DATA,OUT,FEATURES,GAAF
from .train_models import MODELS
from .evaluate import RESULTS,scores

def main():
    RESULTS.mkdir(exist_ok=True)

    raw=pd.read_csv(DATA/'ualpha/new_augmented_features.csv')
    clean=raw.drop_duplicates()

    audit=raw.groupby(['class_id','is_original']).size().unstack(fill_value=0).rename(columns={False:'raw_marked_augmented',True:'raw_marked_original'})
    c=clean.groupby(['class_id','is_original']).size().unstack(fill_value=0).rename(columns={False:'dedup_marked_augmented',True:'dedup_marked_original'})

    audit.join(c).to_csv(RESULTS/'data_audit.csv')

    orig=pd.read_csv(OUT/'train_original.csv')
    aug=pd.read_csv(OUT/'train_augmented.csv')
    folds=json.loads((OUT/'cv_folds.json').read_text())

    log=pd.read_csv(RESULTS/'validation_comparison.csv')
    selected=json.loads((MODELS/'selection.json').read_text())['selected']
    row=log[log.name.eq(selected)].iloc[0]

    # Use the selected UAlpha SVM configuration if selected, else the tuned augmented SVM.
    if row.model!='svm':
        row=log[log.name.eq('svm_ualpha_augmented')].iloc[0]

    d=aug if row.arm.endswith('augmented') else orig

    model=make_pipeline(StandardScaler(),SVC()).set_params(**json.loads(row.parameters))

    out=[]

    for name,cols in [('coordinates',FEATURES[:42]),('angles',FEATURES[42:]),('all',FEATURES)]:
        fold_scores=[]

        for f in folds:
            t=d[d.group_id.isin(f['fit_groups'])]
            v=orig[orig.group_id.isin(f['hold_groups'])&orig.class_id.ne(GAAF)]

            assert not set(t.group_id)&set(v.group_id)

            est=clone(model).fit(t[cols].to_numpy(),t.class_id)
            fold_scores.append(scores(v.class_id,est.predict(v[cols].to_numpy())))

        out.append({'features':name,'feature_count':len(cols),'mean_cv_accuracy':np.mean([s['accuracy'] for s in fold_scores]),'mean_cv_f1':np.mean([s['f1'] for s in fold_scores]),'note':'exploratory, fixed SVM hyperparameters, 35 classes, no test access'})

    pd.DataFrame(out).to_csv(RESULTS/'feature_ablation.csv',index=False)
    print(pd.DataFrame(out).to_string(index=False))

if __name__=='__main__':
    main()