"""Which features separate "dry within 3 hours" from "not dry"? ANOVA F-test and PCA on the training split.

    backend\\.venv\\Scripts\\python ml\\analyze_features.py
"""
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.feature_selection import f_classif
from sklearn.preprocessing import StandardScaler

from train import CLASSIFIER_FEATURES, DATA, add_features, build_classification_set

df = add_features(pd.read_csv(DATA)).sort_values("ts").reset_index(drop=True)
data = build_classification_set(df)
train = data[data.ts < df.ts.quantile(0.8)]  # same split as train.py; the test days stay unseen
X, y = train[CLASSIFIER_FEATURES], train.label

f, p = f_classif(X, y)
print("ANOVA (p-values are optimistic: neighbouring readings are not independent)")
print(pd.DataFrame({"F": f.round(1), "p": p}, index=CLASSIFIER_FEATURES).sort_values("F", ascending=False))

share = PCA().fit(StandardScaler().fit_transform(X)).explained_variance_ratio_
print("\nPCA, cumulative share of variance:", share.cumsum().round(3).tolist())
