from paths import *
import configparser, pickle, shutil, hashlib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import average_precision_score, precision_recall_curve, auc


def load_pickle_array(path):
    with open(path,'rb') as f:
        return np.asarray(pickle.load(f)).ravel()

import configparser

BENCHMARK = 'culture_recreation'
SEED = 42

EXPERIMENT = 'E02_culture_rgcn_margin_k3_seed42'

FEATURE_DIR = (
    EXTRACT_DIR / 'assets/features' / BENCHMARK
)

SAMPLE_DIR = (
    EXTRACT_DIR / 'assets/samples' / BENCHMARK
)

TRAIN_DIR = (
    EXTRACT_DIR / 'datasets'
    / BENCHMARK / 'train_tables'
)

RESULT_DIR = PROJECT / 'templates' / EXPERIMENT
RESULT_DIR.mkdir(parents=True, exist_ok=True)

SAMPLE_FILE = SAMPLE_DIR / 'samples_2_20.txt'

config = configparser.ConfigParser()

config['PATHS'] = {
    'train_datasets_path': str(TRAIN_DIR),
    'train_features_path': str(
        FEATURE_DIR / 'train_tables'
    ),
    'train_node_features': str(
        FEATURE_DIR / 'train_tables/individual_features.pickle'
    ),
    'test_features_path': str(
        FEATURE_DIR / 'test_tables'
    ),
    'test_node_features': str(
        FEATURE_DIR / 'test_tables/individual_features.pickle'
    ),
    'results_path': str(RESULT_DIR),
    'samples_path': str(SAMPLE_DIR),
    'sampled_datasets': str(SAMPLE_FILE)
}

config['PARAMETERS'] = {
    'benchmark': BENCHMARK,
    'graph_construction': 'topk',
    'model_loss': 'rgcn_margin',
    'k': '3',
    'number_of_datasets': '2',
    'number_of_sources': '20',
    'dimension': '256',
    'epochs': '30',
    'learning_rate': '0.001',
    'margin': '0.5',
    'norm': '2'
}

config['FEATURES'] = {
    'jaccard_frequent': 'True',
    'value_embeddings': 'True',
    'value_distribution': 'True',
    'jaccard_containment': 'True'
}

config['SAVEFILES'] = {
    'write_embeddings': 'True',
    'write_results': 'True'
}

CONFIG_PATH = PROJECT / 'configs' / f'{EXPERIMENT}.ini'

with open(CONFIG_PATH, 'w') as f:
    config.write(f)

print(CONFIG_PATH.read_text())
wrapper = """
import os
import sys
import random
import runpy

import numpy as np
import torch
import dgl

seed = int(sys.argv[1])
script = sys.argv[2]
script_args = sys.argv[3:]

random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
dgl.seed(seed)

torch.set_num_threads(
    min(2, os.cpu_count() or 1)
)

print("Random seed:", seed, flush=True)

sys.path.insert(0, os.path.dirname(script))
sys.argv = [script] + script_args

runpy.run_path(script, run_name="__main__")
"""

WRAPPER_PATH = PROJECT / 'patches/run_seeded.py'
WRAPPER_PATH.write_text(wrapper)

print("Execution wrapper saved:", WRAPPER_PATH)
RF_EXPERIMENT = 'E03_culture_rf_seed42'

RF_DIR = PROJECT / 'templates' / RF_EXPERIMENT
RF_DIR.mkdir(parents=True, exist_ok=True)

rf_config = configparser.ConfigParser()

rf_config['PATHS'] = {
    'train_features_path': str(
        FEATURE_DIR / 'train_tables'
    ),
    'test_features_path': str(
        FEATURE_DIR / 'test_tables'
    ),
    'results_path': str(RF_DIR),
    'samples_path': str(SAMPLE_DIR),
    'sampled_datasets': str(SAMPLE_FILE)
}

rf_config['CLASSIFIER'] = {
    'benchmark': 'culture_recreation',
    'num_iterations': '1',
    'num_estimators': '100'
}

rf_config['FEATURES'] = dict(config['FEATURES'])

RF_CONFIG_PATH = (
    PROJECT / 'configs' / f'{RF_EXPERIMENT}.ini'
)

with open(RF_CONFIG_PATH, 'w') as f:
    rf_config.write(f)

print(RF_CONFIG_PATH.read_text())
rf_adapter = f"""
import sys
import numpy as np
import json
from pathlib import Path

sys.path.insert(0, {str(REPO / 'src')!r})

from tools import (
    get_features,
    prepare_data_datasets_self,
    parse_configuration
)

from rf_predictor import train_and_compute_metrics

config, features = parse_configuration()

train_path = config['PATHS']['train_features_path']
test_path = config['PATHS']['test_features_path']

result_dir = Path(config['PATHS']['results_path'])

train_pos = get_features(
    features, train_path, pair_type='pos'
)

train_neg = get_features(
    features, train_path, pair_type='neg'
)

test_pos = get_features(
    features, test_path, pair_type='pos'
)

test_neg = get_features(
    features, test_path, pair_type='neg'
)

X_train, y_train, X_test, y_test, groups = (
    prepare_data_datasets_self(
        train_pos,
        train_neg,
        test_pos,
        test_neg,
        sample_file=config['PATHS']['sampled_datasets'],
        benchmark=config['CLASSIFIER']['benchmark']
    )
)

print("Training shape:", X_train.shape, flush=True)
print("Testing shape:", X_test.shape, flush=True)

# Save common inputs for controlled baseline comparisons
np.savez_compressed(
    result_dir / 'prepared_features.npz',
    X_train=np.asarray(X_train, dtype=np.float32),
    y_train=y_train,
    X_test=np.asarray(X_test, dtype=np.float32),
    y_test=y_test
)

# Execute the authors' RF function
results = train_and_compute_metrics(
    X_train,
    X_test,
    y_train,
    y_test,
    groups,
    config['CLASSIFIER'].getint('num_estimators'),
    str(result_dir),
    write_results=True
)

results = {{
    key: float(value)
    for key, value in results.items()
}}

print(json.dumps(results, indent=4))

with open(result_dir / 'author_metrics.json', 'w') as f:
    json.dump(results, f, indent=4)
"""

RF_ADAPTER_PATH = PROJECT / 'patches/run_rf_with_export.py'
RF_ADAPTER_PATH.write_text(rf_adapter)

print("RF adapter saved.")
MLP_EXPERIMENT = 'E04_culture_mlp_paper_aligned_seed42'

MLP_DIR = PROJECT / 'templates' / MLP_EXPERIMENT
MLP_DIR.mkdir(parents=True, exist_ok=True)

mlp_script = f"""
import time
import random
import json

import numpy as np
import torch
import torch.nn as nn

from pathlib import Path
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve
)

start = time.perf_counter()

seed = {SEED}

random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.set_num_threads(2)

data = np.load(
    {str(RF_DIR / 'prepared_features.npz')!r}
)

X_train = torch.tensor(
    data['X_train'], dtype=torch.float32
)

y_train = torch.tensor(
    data['y_train'], dtype=torch.float32
)

X_test = torch.tensor(
    data['X_test'], dtype=torch.float32
)

y_test = data['y_test']

assert X_train.shape[1] == 5
assert torch.isfinite(X_train).all()
assert torch.isfinite(X_test).all()

print("Training pairs:", len(y_train))
print("Positive:", int(y_train.sum()))
print("Negative:", int((y_train == 0).sum()))

model = nn.Sequential(
    nn.Linear(5, 32),
    nn.ReLU(),
    nn.Linear(32, 1)
)

weight = (
    (y_train == 0).sum() /
    (y_train == 1).sum()
)

criterion = nn.BCEWithLogitsLoss(
    pos_weight=weight
)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)

loss_history = []

for epoch in range(30):

    model.train()
    optimizer.zero_grad()

    logits = model(X_train).squeeze(1)

    loss = criterion(logits, y_train)

    loss.backward()
    optimizer.step()

    loss_history.append(loss.item())

    if epoch % 10 == 0 or epoch == 29:
        print(
            f"Epoch {{epoch + 1}}: "
            f"Loss = {{loss.item():.6f}}"
        )

model.eval()

with torch.no_grad():
    scores = torch.sigmoid(
        model(X_test).squeeze(1)
    ).numpy()

ap = average_precision_score(y_test, scores)

p, r, thresholds = precision_recall_curve(
    y_test, scores
)

f1 = np.divide(
    2 * p * r,
    p + r,
    out=np.zeros_like(p),
    where=(p + r) > 0
)

result_dir = Path({str(MLP_DIR)!r})

results = {{
    'model': 'paper_aligned_mlp',
    'seed': seed,
    'input_dimension': 5,
    'hidden_dimension': 32,
    'epochs': 30,
    'learning_rate': 0.001,
    'positive_weight': float(weight),
    'train_pairs': len(y_train),
    'test_pairs': len(y_test),
    'average_precision': float(ap),
    'best_f1': float(f1.max()),
    'seconds': time.perf_counter() - start
}}

print(json.dumps(results, indent=4))

np.savez_compressed(
    result_dir / 'predictions.npz',
    labels=y_test,
    scores=scores
)

np.save(
    result_dir / 'training_loss.npy',
    loss_history
)

torch.save(
    model.state_dict(),
    result_dir / 'model.pt'
)

with open(result_dir / 'metrics.json', 'w') as f:
    json.dump(results, f, indent=4)
"""

MLP_SCRIPT_PATH = (
    PROJECT / 'patches/run_paper_aligned_mlp.py'
)

MLP_SCRIPT_PATH.write_text(mlp_script)

import configparser
import time
import json
import os

PILOT_CONFIG = (
    PROJECT / 'configs'
    / 'E02_culture_rgcn_margin_k3_seed42.ini'
)

PILOT_RF_CONFIG = (
    PROJECT / 'configs'
    / 'E03_culture_rf_seed42.ini'
)

PILOT_RF_DIR = (
    PROJECT / 'templates'
    / 'E03_culture_rf_seed42'
)

PILOT_MLP_DIR = (
    PROJECT / 'templates'
    / 'E04_culture_mlp_paper_aligned_seed42'
)

MLP_TEMPLATE = (
    PROJECT / 'patches/run_paper_aligned_mlp.py'
).read_text()

EXPECTED_TEST = {
    'culture_recreation': (159201, 1510),
    'city_government': (173998, 1579)
}


def create_experiment_configs(benchmark, seed):

    name = f'E05_{benchmark}_seed{seed}'

    root = PROJECT / 'results' / name

    omni_dir = root / 'omnimatch'
    rf_dir = root / 'random_forest'
    mlp_dir = root / 'paper_aligned_mlp'

    for folder in [omni_dir, rf_dir, mlp_dir]:
        folder.mkdir(parents=True, exist_ok=True)

    feature_dir = (
        EXTRACT_DIR / 'assets/features' / benchmark
    )

    sample_dir = (
        EXTRACT_DIR / 'assets/samples' / benchmark
    )

    train_dir = (
        EXTRACT_DIR / 'datasets'
        / benchmark / 'train_tables'
    )

    sample_file = sample_dir / 'samples_2_20.txt'

    assert sample_file.exists()

    # OmniMatch configuration
    cfg = configparser.ConfigParser()
    cfg.read(PILOT_CONFIG)

    cfg['PATHS'].update({
        'train_datasets_path': str(train_dir),
        'train_features_path': str(
            feature_dir / 'train_tables'
        ),
        'train_node_features': str(
            feature_dir
            / 'train_tables/individual_features.pickle'
        ),
        'test_features_path': str(
            feature_dir / 'test_tables'
        ),
        'test_node_features': str(
            feature_dir
            / 'test_tables/individual_features.pickle'
        ),
        'results_path': str(omni_dir),
        'samples_path': str(sample_dir),
        'sampled_datasets': str(sample_file)
    })

    cfg['PARAMETERS']['benchmark'] = benchmark

    omni_config = (
        PROJECT / 'configs' / f'{name}_omni.ini'
    )

    with open(omni_config, 'w') as f:
        cfg.write(f)

    # Random Forest configuration
    rf_cfg = configparser.ConfigParser()
    rf_cfg.read(PILOT_RF_CONFIG)

    rf_cfg['PATHS'].update({
        'train_features_path': str(
            feature_dir / 'train_tables'
        ),
        'test_features_path': str(
            feature_dir / 'test_tables'
        ),
        'results_path': str(rf_dir),
        'samples_path': str(sample_dir),
        'sampled_datasets': str(sample_file)
    })

    rf_cfg['CLASSIFIER']['benchmark'] = benchmark

    rf_config_path = (
        PROJECT / 'configs' / f'{name}_rf.ini'
    )

    with open(rf_config_path, 'w') as f:
        rf_cfg.write(f)

    # Reuse the validated MLP implementation.
    # Change only input/output paths and seed.

    replacements = {
        str(PILOT_RF_DIR): str(rf_dir),
        str(PILOT_MLP_DIR): str(mlp_dir),
        'seed = 42': f'seed = {seed}'
    }

    mlp_code = MLP_TEMPLATE

    for old, new in replacements.items():
        assert old in mlp_code, (
            f'MLP template does not contain {old}'
        )
        mlp_code = mlp_code.replace(old, new)

    mlp_path = root / 'run_mlp.py'
    mlp_path.write_text(mlp_code)

    return {
        'name': name,
        'root': root,
        'omni_dir': omni_dir,
        'rf_dir': rf_dir,
        'mlp_dir': mlp_dir,
        'omni_config': omni_config,
        'rf_config': rf_config_path,
        'mlp_script': mlp_path
    }


print("Configuration generator ready.")
def evaluate_predictions(labels, scores, benchmark):

    labels = np.asarray(labels).ravel()
    scores = np.asarray(scores).ravel()

    expected_total, expected_positive = (
        EXPECTED_TEST[benchmark]
    )

    assert len(labels) == len(scores)
    assert len(labels) == expected_total
    assert int(labels.sum()) == expected_positive
    assert set(np.unique(labels)) == {0, 1}
    assert np.isfinite(scores).all()

    p, r, thresholds = precision_recall_curve(
        labels, scores
    )

    f1 = np.divide(
        2 * p * r,
        p + r,
        out=np.zeros_like(p),
        where=(p + r) > 0
    )

    best = int(np.argmax(f1))

    return {
        'test_pairs': len(labels),
        'positive_pairs': int(labels.sum()),
        'average_precision': float(
            average_precision_score(labels, scores)
        ),
        'trapezoidal_pr_auc': float(auc(r, p)),
        'best_f1': float(f1[best]),
        'precision_at_best_f1': float(p[best]),
        'recall_at_best_f1': float(r[best])
    }


def load_experiment_predictions(folder, model):

    if model == 'OmniMatch':

        score_files = list(
            folder.glob('rgcn_scores*.pickle')
        )

        label_files = list(
            folder.glob('rgcn_labels*.pickle')
        )

        assert len(score_files) == 1
        assert len(label_files) == 1

        return (
            load_pickle_array(label_files[0]),
            load_pickle_array(score_files[0])
        )

    elif model == 'Random Forest':

        return (
            load_pickle_array(
                folder / 'rf_labels.pickle'
            ),
            load_pickle_array(
                folder / 'rf_scores.pickle'
            )
        )

    elif model == 'Paper-aligned MLP':

        with np.load(
            folder / 'predictions.npz'
        ) as data:

            return data['labels'], data['scores']

    raise ValueError(f'Unknown model: {model}')


def run_experiment(benchmark, seed):

    paths = create_experiment_configs(
        benchmark, seed
    )

    os.environ['PYTHONHASHSEED'] = str(seed)
    os.environ['DGLBACKEND'] = 'pytorch'
    os.environ['PYTHONUNBUFFERED'] = '1'

    jobs = [
        (
            'OmniMatch',
            paths['omni_dir'],
            [
                PYTHON, '-u',
                str(WRAPPER_PATH),
                str(seed),
                str(REPO / 'src/omnimatch_predictors.py'),
                '-cf',
                str(paths['omni_config'])
            ]
        ),
        (
            'Random Forest',
            paths['rf_dir'],
            [
                PYTHON, '-u',
                str(WRAPPER_PATH),
                str(seed),
                str(RF_ADAPTER_PATH),
                '-cf',
                str(paths['rf_config'])
            ]
        ),
        (
            'Paper-aligned MLP',
            paths['mlp_dir'],
            [
                PYTHON, '-u',
                str(paths['mlp_script'])
            ]
        )
    ]

    records = []

    for model, folder, command in jobs:

        print("\n" + "=" * 65)
        print(benchmark, "| Seed:", seed, "|", model)
        print("=" * 65)

        completion = folder / 'evaluation.json'

        if completion.exists():

            # Validate saved predictions before reuse.
            labels, scores = (
                load_experiment_predictions(
                    folder, model
                )
            )

            evaluate_predictions(
                labels, scores, benchmark
            )

            records.append(
                json.loads(completion.read_text())
            )

            print("Completed run reused.")
            continue

        start = time.perf_counter()

        log_name = (
            f"{paths['name']}_"
            f"{model.lower().replace(' ', '_')}_"
            f"{time.time_ns()}.log"
        )

        run_logged(command, log_name)

        elapsed = time.perf_counter() - start

        labels, scores = load_experiment_predictions(
            folder, model
        )

        result = evaluate_predictions(
            labels, scores, benchmark
        )

        result.update({
            'benchmark': benchmark,
            'model': model,
            'seed': seed,
            'seconds': elapsed,
            'hardware': 'CPU',
            'precomputed_features': True
        })

        # Save standardized prediction artifacts
        np.savez_compressed(
            folder / 'evaluated_predictions.npz',
            labels=labels,
            scores=scores
        )

        completion.write_text(
            json.dumps(result, indent=4)
        )

        records.append(result)

        print(json.dumps(result, indent=4))

    result_df = pd.DataFrame(records)

    result_df.to_csv(
        paths['root'] / 'summary.csv',
        index=False
    )

    return result_df


print("Experimental runner ready.")
