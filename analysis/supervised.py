"""Supervised reference for the obesity task: one logistic regression per element, trained on the 1,278 development and confirmation records
and evaluated on the 308 test records (data/obesity.json)."""
import json

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

from common import RESULTS
from tcmtools.paths import DATA

raw = json.loads((DATA / "obesity.json").read_text(encoding="utf-8"))
X, Y = (np.array([s[k] for s in raw["train_samples"]], dtype=float) for k in ("features", "labels"))
Xt, Yt = (np.array([s[k] for s in raw["test_samples"]], dtype=float) for k in ("features", "labels"))
pred = np.stack([LogisticRegression(max_iter=2000).fit(X, y).predict(Xt) for y in Y.T], 1)
result = {"macro_f1_test": float(f1_score(Yt, pred, average="macro", zero_division=0)), "n_train": len(X), "n_test": len(Xt)}
(RESULTS / "supervised_obesity.json").write_text(json.dumps(result) + "\n", encoding="utf-8", newline="\n")
print(result)
