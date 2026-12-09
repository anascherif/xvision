"""Recompute the training windows from data/raw and retrain both models. Run with the server stopped."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from app.hub import Hub
from app.trainer import KINDS, Trainer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
tr = Trainer(Hub({}), os.path.join(ROOT, "data"))
print("windows:", tr.rebuild(os.path.join(ROOT, "data", "raw")), "links:", tr.ids)
for k in KINDS:
    r = tr.train(k)
    print(f"{k}: {r['test_round']} accuracy {r['acc_test']:.2f} (simple baseline {r['acc_test_knn']:.2f})")
    print("   per class:", {c: round(v, 2) for c, v in r["per_class"].items()})
