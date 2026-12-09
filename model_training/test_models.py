"""Evaluate frozen candidates on held-out signer groups. Never selects a model."""
import json
import joblib
import numpy as np
import pandas as pd
from .split_data import OUT,ALL,GAAF,PRIMARY
from .train_models import MODELS,xy
from .evaluate import RESULTS,evaluate_predictions,scores

def main():
    selection=json.loads((MODELS/'selection.json').read_text())
    table=pd.read_csv(RESULTS/'validation_comparison.csv')

    rows=[]
    gaaf_rows=[]
    signer_rows=[]

    for split in ['validation','test']:
        data=pd.read_csv(OUT/f'{split}.csv')
        g=pd.read_csv(OUT/f'{split}_gaaf_mixed.csv')

        X,y=xy(data)
        Xg,yg=xy(g)

        for r in table.itertuples(index=False):
            model=joblib.load(MODELS/f'{r.name}.joblib')
            p=model.predict(X)
            pg=model.predict(Xg)

            met=evaluate_predictions(y,p,r.name,split)

            if split=='test':
                rows.append({'name':r.name,'model':r.model,'arm':r.arm,**met,'train_accuracy':r.train_accuracy,'train_test_gap':r.train_accuracy-met['accuracy']})

            gaaf_rows.append({'name':r.name,'split':split,'samples':len(g),'groups':g.group_id.nunique(),'gaaf_recall':float(np.mean(pg==GAAF))})

            for group,inds in data.groupby('group_id').indices.items():
                signer_rows.append({'name':r.name,'split':split,'group_id':group,'samples':len(inds),'accuracy':float(np.mean(p[inds]==y[inds]))})

            pred=data[['row_id','group_id','class_id']].copy()
            pred['prediction']=p
            pred.to_csv(RESULTS/split/f'{r.name}_predictions.csv',index=False)

    pd.DataFrame(rows).to_csv(RESULTS/'test_comparison.csv',index=False)
    pd.DataFrame(gaaf_rows).to_csv(RESULTS/'gaaf_mixed_results.csv',index=False)
    pd.DataFrame(signer_rows).to_csv(RESULTS/'per_signer.csv',index=False)

    print(pd.DataFrame(rows)[['name','accuracy','f1']].to_string(index=False))
    print('Frozen selected model:',selection['selected'])

if __name__=='__main__':
    main()