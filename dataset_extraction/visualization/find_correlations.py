
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# load the original feature dataset
df = pd.read_csv("../features.csv")

# exclude the alphabet label
features = df.drop(columns=["label"])

# calculate pearson correlation between all features
correlation_matrix = features.corr(method="pearson")

# save the complete correlation matrix
# correlation_matrix.to_csv("correlation_matrix.csv")

# find highly correlated feature pairs
threshold = 0.90

correlated_pairs = []

for i in range(len(correlation_matrix.columns)):
    for j in range(i + 1, len(correlation_matrix.columns)):
        correlation = correlation_matrix.iloc[i, j]

        if abs(correlation) >= threshold:
            correlated_pairs.append({
                "feature_1": correlation_matrix.columns[i],
                "feature_2": correlation_matrix.columns[j],
                "correlation": correlation
            })

# sort by correlation strength
correlated_df = pd.DataFrame(correlated_pairs)

if not correlated_df.empty:
    correlated_df["absolute_correlation"] = (
        correlated_df["correlation"].abs()
    )

    correlated_df = correlated_df.sort_values(
        by="absolute_correlation",
        ascending=False
    )

    correlated_df.to_csv("highly_correlated_pairs.csv", index=False)

    print("\nhighly correlated feature pairs:")
    print(correlated_df.to_string(index=False))
else:
    print("\nno highly correlated pairs found.")

# plot correlation heatmap
plt.figure(figsize=(20, 16))

sns.heatmap(
    correlation_matrix,
    cmap="coolwarm",
    center=0,
    vmin=-1,
    vmax=1
)

plt.title("feature correlation heatmap")
plt.tight_layout()
# plt.savefig("correlation_heatmap.png", dpi=300)
plt.show()
