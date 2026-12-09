import json
from pathlib import Path
import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

def main():
    models = ROOT / 'signer_models'
    results = ROOT / 'signer_results'

    results.mkdir(exist_ok=True)

    features = json.loads(
        (models / 'feature_columns.json').read_text()
    )

    tables = []

    for path in sorted(models.glob('rf_*.joblib')):
        forest = joblib.load(path)

        if forest.n_features_in_ != len(features):
            raise ValueError(f'Feature count mismatch: {path.name}')

        table = pd.DataFrame({
            'feature': features,
            'importance': forest.feature_importances_
        })

        table = table.sort_values(
            'importance',
            ascending=False,
            kind='stable'
        ).reset_index(drop=True)

        table.insert(0, 'rank', table.index + 1)
        table.insert(0, 'model', path.stem)

        table['importance_pct'] = table.importance * 100

        table.to_csv(
            results / f'{path.stem}_feature_importance.csv',
            index=False
        )

        tables.append(table)

        print(f'\n{path.stem}: top 10 features')

        print(
            table[['rank', 'feature', 'importance_pct']]
            .head(10)
            .to_string(index=False, float_format=lambda n: f'{n:.3f}')
        )

        coordinates = table.loc[
            table.feature.str.startswith('point_'),
            'importance_pct'
        ].sum()

        angles = table.loc[
            table.feature.str.contains('_angle_'),
            'importance_pct'
        ].sum()

        print(f'Coordinates: {coordinates:.2f}% | Angles: {angles:.2f}%')

    if not tables:
        raise FileNotFoundError(
            'No rf_*.joblib files found in signer_models/'
        )

    pd.concat(tables, ignore_index=True).to_csv(
        results / 'rf_feature_importance.csv',
        index=False
    )

if __name__ == '__main__':
    main()