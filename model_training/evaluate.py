"""Common evaluator, including MLP prediction CSV interface."""
import argparse
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, classification_report
from .split_data import OUT, ROOT, PRIMARY, ALL

RESULTS=ROOT/'signer_results'

def scores(y,p,labels=PRIMARY):
    a,b,c,_=precision_recall_fscore_support(y,p,labels=labels,average='macro',zero_division=0)
    return dict(accuracy=float(accuracy_score(y,p)),precision=float(a),recall=float(b),f1=float(c),samples=len(y),evaluated_classes=len(set(y)))

def evaluate_predictions(y,p,name,split,labels=PRIMARY):
    y=np.asarray(y,dtype=int)
    p=np.asarray(p,dtype=int)

    if len(y)!=len(p) or not len(y) or not set(p)<=set(ALL):
        raise ValueError('Invalid predictions')

    folder=RESULTS/split
    folder.mkdir(parents=True,exist_ok=True)

    cm=confusion_matrix(y,p,labels=ALL)
    pd.DataFrame(cm,index=ALL,columns=ALL).to_csv(folder/f'{name}_confusion.csv',index_label='actual_class_id')

    report=pd.DataFrame(classification_report(y,p,labels=ALL,output_dict=True,zero_division=0)).T
    report.loc[[str(i) for i in ALL]].to_csv(folder/f'{name}_class_report.csv',index_label='class_id')

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig,ax=plt.subplots(figsize=(12,10))
    im=ax.imshow(cm,cmap='Blues')
    fig.colorbar(im,ax=ax)

    ax.set(xticks=ALL,yticks=ALL,xlabel='Predicted class ID',ylabel='Actual class ID',title=f'{name} — {split}')
    ax.tick_params(labelsize=7)

    fig.tight_layout()
    fig.savefig(folder/f'{name}_confusion.png',dpi=110)
    plt.close(fig)

    return scores(y,p,labels)

def evaluate(model,X_test,y_test,name='model',split='validation'):
    return evaluate_predictions(y_test,model.predict(X_test),name,split)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--predictions',required=True)
    ap.add_argument('--split',choices=['validation','test'],required=True)
    ap.add_argument('--name',required=True)
    a=ap.parse_args()

    if not a.name.replace('_','').isalnum():
        raise ValueError('Invalid name')

    truth=pd.read_csv(OUT/f'{a.split}.csv')
    pred=pd.read_csv(a.predictions)

    assert pred.row_id.is_unique and set(pred.row_id)==set(truth.row_id)

    pred=truth[['row_id','class_id']].merge(pred[['row_id','prediction']],on='row_id',validate='one_to_one')

    assert np.isfinite(pred.prediction).all() and (pred.prediction%1==0).all()

    row={'name':a.name,**evaluate_predictions(pred.class_id,pred.prediction,a.name,a.split)}

    dest=RESULTS/f'{a.split}_mlp.csv'
    old=pd.read_csv(dest) if dest.exists() else pd.DataFrame()

    pd.concat([old,pd.DataFrame([row])]).drop_duplicates('name',keep='last').to_csv(dest,index=False)
    print(row)

    classical=RESULTS/f'{a.split}_comparison.csv'

    if classical.exists():
        c=pd.read_csv(classical)
        mlp=pd.read_csv(dest)
        pd.concat([c,mlp],ignore_index=True).to_csv(RESULTS/f'{a.split}_all_models.csv',index=False)

if __name__=='__main__':
    main()