"""Which import order / environment setting lets the CNN training code run without a segfault?"""
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

BODY = r'''
import faulthandler; faulthandler.enable()
import numpy as np
def mark(m): print(m, flush=True)
IMPORTS
mark("imports ok")
from src.cnn_v2 import CNNClassifier, CNNConfig
rng = np.random.default_rng(0)
y = np.repeat(np.arange(3), 80)
X = (rng.random((len(y), 10, 20)) * 0.2).astype(np.float32)
for c in range(3):
    X[y == c, c, :] += 1.0
cfg = CNNConfig(pretrain_epochs=2, finetune_epochs=1, batch_size=64, device="cpu")
model = CNNClassifier(3, cfg).fit(X, y, np.ones(len(y), dtype=np.float32))
mark("fit ok")
child = model.adapt(X[:40], y[:40])
mark("adapt ok")
child.predict_proba(X)
mark("predict ok")
'''

ORDERS = {
    "torch first": "import torch\nimport sklearn.ensemble, sklearn.metrics",
    "sklearn first": "import sklearn.ensemble, sklearn.metrics\nimport torch",
}
ENVS = [
    ("no setting", {}),
    ("KMP_DUPLICATE_LIB_OK=TRUE", {"KMP_DUPLICATE_LIB_OK": "TRUE"}),
    ("OMP_NUM_THREADS=1", {"OMP_NUM_THREADS": "1"}),
    ("both", {"KMP_DUPLICATE_LIB_OK": "TRUE", "OMP_NUM_THREADS": "1"}),
]

for order, imports in ORDERS.items():
    for label, extra in ENVS:
        r = subprocess.run([sys.executable, "-c", BODY.replace("IMPORTS", imports)],
                           capture_output=True, text=True, cwd=ROOT, env={**os.environ, **extra})
        lines = [l for l in r.stdout.splitlines() if l.strip()]
        print(f"[{order} | {label}] exit {r.returncode}; last step: {lines[-1] if lines else 'none'}")
        if r.returncode != 0:
            print("    stderr:", " | ".join(r.stderr.strip().splitlines()[-3:]))
