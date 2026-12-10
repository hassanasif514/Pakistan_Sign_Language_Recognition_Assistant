# made to evaluate fairly against hassans models.
import json, pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier

D = "processed_dataset/signer_splits/"
cols = json.load(open(D + "feature_columns.json"))
train = pd.read_csv(D + "train_augmented.csv")
test = pd.read_csv(D + "test.csv")

mlp = Pipeline([("scaler", StandardScaler()),
                ("mlp", MLPClassifier(hidden_layer_sizes=(256, 128), alpha=0.01,
                                      max_iter=1000, early_stopping=True, random_state=42))])
mlp.fit(train[cols], train["class_id"])
pd.DataFrame({"row_id": test["row_id"], "prediction": mlp.predict(test[cols])}) \
  .to_csv("signer_results/mlp_test_predictions.csv", index=False)
