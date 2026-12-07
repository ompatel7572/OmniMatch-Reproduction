"""Lightweight tests: config/metric plumbing, not scientific model execution."""
import sys, ast
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
import common as c
import numpy as np

for path in (c.PROJECT/'patches').glob('*.py'):
    ast.parse(path.read_text(),filename=str(path))
assert str(c.PILOT_RF_DIR) in c.MLP_TEMPLATE
assert str(c.PILOT_MLP_DIR) in c.MLP_TEMPLATE
for benchmark,(total,pos) in c.EXPECTED_TEST.items():
    labels=np.r_[np.ones(pos),np.zeros(total-pos)]
    metrics=c.evaluate_predictions(labels,labels,benchmark)
    assert metrics['average_precision']==1 and metrics['best_f1']==1
    paths=c.create_experiment_configs(benchmark,42)
    ast.parse(paths['mlp_script'].read_text())
print('Metric, adapter syntax and config smoke tests passed.')
