"""Export validation-selected UAlpha model without changing the fitted model."""
import json
import shutil
import platform
import joblib
import sklearn
from .split_data import OUT,ALL,FEATURES
from .train_models import MODELS

def main():
    s=json.loads((MODELS/'selection.json').read_text())
    name=s['selected']

    model=joblib.load(MODELS/f'{name}.joblib')

    assert list(model.classes_)==ALL and model.n_features_in_==len(FEATURES)

    shutil.copyfile(MODELS/f'{name}.joblib',MODELS/'psl_model.joblib')

    for file in ['feature_columns.json','class_id_mapping.csv']:
        shutil.copyfile(OUT/file,MODELS/file)

    (MODELS/'labels.json').write_text(json.dumps(ALL))

    (MODELS/'export_info.json').write_text(json.dumps({'model':name,'python':platform.python_version(),'scikit_learn':sklearn.__version__,'inputs':'57 raw geometrically normalised UAlpha feature values, same handedness convention; scaler included when applicable','confidence':'SVC uses decision_function, not calibrated probabilities; do not interpret scores as probabilities'},indent=2))

    print('Exported',name)

if __name__=='__main__':
    main()