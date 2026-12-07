from common import *
core_results = pd.read_csv(PROJECT / "results/core_all_runs.csv")
# EX 5 — Released MLP investigation

RELEASED_MLP_SCRIPT = (
    PROJECT / 'patches/run_released_mlp.py'
)

released_mlp_code = r'''
import sys
import time
import math
import json
import copy

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from omnimatch_models import MLPClassifier
from omnimatch_predictors import get_column_ids
from tools import get_features, parse_configuration

from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    auc
)

start = time.perf_counter()

config, features = parse_configuration()

result_dir = Path(config['PATHS']['results_path'])

epochs = config['PARAMETERS'].getint('epochs')
rate = config['PARAMETERS'].getfloat('learning_rate')

CHUNK = 4096


def load_data(split):

    ids, columns, profiles = get_column_ids(
        config['PATHS'][f'{split}_node_features']
    )

    X = torch.tensor(
        profiles,
        dtype=torch.float32
    )

    assert torch.isfinite(X).all()

    pairs = {}

    for pair_type in ['pos', 'neg']:

        values = get_features(
            features,
            config['PATHS'][f'{split}_features_path'],
            pair_type=pair_type
        )

        pairs[pair_type] = torch.tensor(
            [
                (ids[a], ids[b])
                for a, b in values.keys()
            ],
            dtype=torch.long
        )

        del values

    return X, pairs, columns


def normalized_profiles(X, pairs):

    # Equivalent to column-wise L2 normalization
    # of the complete concatenated pair matrix.
    #
    # Count how often each profile occurs on
    # each side of the pair.

    squared = X.double().square()

    left_count = torch.bincount(
        pairs[:, 0],
        minlength=len(X)
    ).double()

    right_count = torch.bincount(
        pairs[:, 1],
        minlength=len(X)
    ).double()

    left_norm = (
        left_count @ squared
    ).sqrt().clamp_min(1e-12).float()

    right_norm = (
        right_count @ squared
    ).sqrt().clamp_min(1e-12).float()

    return X / left_norm, X / right_norm


def projected_profiles(model, left, right):

    d = left.shape[1]

    # Linear([a,b]) = W_left*a + W_right*b + bias
    #
    # Project each unique column once.

    L = F.linear(
        left,
        model.W1.weight[:, :d],
        model.W1.bias
    )

    R = F.linear(
        right,
        model.W1.weight[:, d:],
        None
    )

    return L, R


def accumulate_class_gradient(
    model,
    pairs,
    left,
    right,
    label,
    ratio,
    total
):

    L, R = projected_profiles(
        model, left, right
    )

    # Accumulate gradients on projected profiles
    # without retaining all pair activations.

    L_leaf = L.detach().requires_grad_(True)
    R_leaf = R.detach().requires_grad_(True)

    loss_sum = 0.0

    for batch in pairs.split(CHUNK):

        h = F.relu(
            L_leaf[batch[:, 0]]
            + R_leaf[batch[:, 1]]
        )

        logits = model.W2(h).squeeze(1)

        labels = torch.full_like(logits, label)

        loss = F.binary_cross_entropy_with_logits(
            logits,
            labels,
            pos_weight=torch.tensor(float(ratio)),
            reduction='sum'
        ) / total

        loss.backward()

        loss_sum += loss.item()

    # Propagate accumulated gradients to W1.
    torch.autograd.backward(
        (L, R),
        (L_leaf.grad, R_leaf.grad)
    )

    return loss_sum


def verify_equivalence(X, pairs):

    # Small numerical test against dense training.
    # No full experimental model is trained here.

    P = pairs['pos'][:17]
    N = pairs['neg'][:29]

    total = len(P) + len(N)
    ratio = math.floor(len(N) / len(P))

    dense_model = MLPClassifier(X.shape[1])
    chunk_model = copy.deepcopy(dense_model)

    def dense_matrix(indices):

        matrix = torch.cat(
            (
                X[indices[:, 0]],
                X[indices[:, 1]]
            ),
            dim=1
        )

        return F.normalize(matrix, 2, 0)

    p_logits = dense_model(dense_matrix(P))
    n_logits = dense_model(dense_matrix(N))

    logits = torch.cat([p_logits, n_logits])

    labels = torch.cat([
        torch.ones(len(P)),
        torch.zeros(len(N))
    ])

    dense_loss = F.binary_cross_entropy_with_logits(
        logits,
        labels,
        pos_weight=torch.tensor(float(ratio))
    )

    dense_loss.backward()

    PL, PR = normalized_profiles(X, P)
    NL, NR = normalized_profiles(X, N)

    chunk_loss = accumulate_class_gradient(
        chunk_model, P, PL, PR,
        1.0, ratio, total
    )

    chunk_loss += accumulate_class_gradient(
        chunk_model, N, NL, NR,
        0.0, ratio, total
    )

    np.testing.assert_allclose(
        dense_loss.item(),
        chunk_loss,
        rtol=1e-4,
        atol=1e-5
    )

    max_gradient_difference = 0.0

    for a, b in zip(
        dense_model.parameters(),
        chunk_model.parameters()
    ):

        torch.testing.assert_close(
            a.grad,
            b.grad,
            rtol=1e-4,
            atol=1e-5
        )

        max_gradient_difference = max(
            max_gradient_difference,
            (a.grad - b.grad).abs().max().item()
        )

    print("Dense/chunk equivalence test passed.")
    print("Dense loss:", dense_loss.item())
    print("Chunk loss:", chunk_loss)
    print(
        "Maximum gradient difference:",
        max_gradient_difference
    )

    return max_gradient_difference


# --------------------------
# TRAINING DATA
# --------------------------

X, pairs, columns = load_data('train')

P = pairs['pos']
N = pairs['neg']

total = len(P) + len(N)
ratio = math.floor(len(N) / len(P))

print("Training nodes:", len(X))
print("Profile dimension:", X.shape[1])
print("Positive pairs:", len(P))
print("Negative pairs:", len(N))
print("Positive class weight:", ratio)

# Verify gradient equivalence.
# Preserve random state so the verification does not
# change the final model's initialization.

rng_state = torch.get_rng_state()

gradient_difference = verify_equivalence(X, pairs)

torch.set_rng_state(rng_state)

# Match the original implementation:
# normalize positive and negative matrices separately.

PL, PR = normalized_profiles(X, P)
NL, NR = normalized_profiles(X, N)

model = MLPClassifier(X.shape[1])

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=rate,
    weight_decay=0
)

loss_history = []

# --------------------------
# FULL-BATCH OPTIMIZATION
# --------------------------

for epoch in range(epochs):

    model.train()
    optimizer.zero_grad()

    loss = accumulate_class_gradient(
        model, P, PL, PR,
        1.0, ratio, total
    )

    loss += accumulate_class_gradient(
        model, N, NL, NR,
        0.0, ratio, total
    )

    # One update per epoch, matching released code.
    optimizer.step()

    loss_history.append(loss)

    if epoch % 5 == 0 or epoch == epochs - 1:

        print(
            f"Epoch {epoch+1}/{epochs}: "
            f"Loss = {loss:.6f}",
            flush=True
        )

torch.save(
    model.state_dict(),
    result_dir / 'model.pt'
)

np.save(
    result_dir / 'training_loss.npy',
    loss_history
)

# Release training tensors.

del X, pairs, P, N, PL, PR, NL, NR

# --------------------------
# TESTING DATA
# --------------------------

X_test, test_pairs, test_columns = load_data('test')

# Match the original inference normalization.
X_test = F.normalize(X_test, 2, 0)

model.eval()

scores = []
labels = []

with torch.no_grad():

    L, R = projected_profiles(
        model, X_test, X_test
    )

    for pair_type, label in [
        ('pos', 1),
        ('neg', 0)
    ]:

        for batch in test_pairs[pair_type].split(CHUNK):

            h = F.relu(
                L[batch[:, 0]]
                + R[batch[:, 1]]
            )

            s = torch.sigmoid(
                model.W2(h).squeeze(1)
            ).numpy()

            scores.append(s)

            labels.append(
                np.full(len(s), label)
            )

scores = np.concatenate(scores)
labels = np.concatenate(labels)

assert np.isfinite(scores).all()

p, r, _ = precision_recall_curve(
    labels, scores
)

f1 = np.divide(
    2 * p * r,
    p + r,
    out=np.zeros_like(p),
    where=(p + r) > 0
)

metrics = {
    'model': 'released_mlp_memory_efficient',
    'training_pairs': total,
    'positive_class_weight': ratio,
    'test_pairs': len(labels),
    'positive_pairs': int(labels.sum()),
    'average_precision': float(
        average_precision_score(labels, scores)
    ),
    'trapezoidal_pr_auc': float(auc(r, p)),
    'best_f1': float(f1.max()),
    'epochs': epochs,
    'chunk_size': CHUNK,
    'optimizer_updates': epochs,
    'max_gradient_difference': gradient_difference,
    'seconds': time.perf_counter() - start
}

np.savez_compressed(
    result_dir / 'predictions.npz',
    labels=labels,
    scores=scores
)

(result_dir / 'metrics.json').write_text(
    json.dumps(metrics, indent=4)
)

print(json.dumps(metrics, indent=4))
'''

released_mlp_code = (
    "import sys\n"
    f"sys.path.insert(0, {str(REPO / 'src')!r})\n"
    + released_mlp_code
)

RELEASED_MLP_SCRIPT.write_text(released_mlp_code)

compile(
    released_mlp_code,
    str(RELEASED_MLP_SCRIPT),
    'exec'
)

print("Memory-efficient released MLP script ready.")
def run_released_mlp(benchmark):

    seed = 42

    experiment = (
        f'E08_{benchmark}_released_mlp_seed42'
    )

    result_dir = PROJECT / 'results' / experiment

    result_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    base_config = create_experiment_configs(benchmark, seed)['omni_config']

    cfg = configparser.ConfigParser()
    cfg.read(base_config)

    cfg['PATHS']['results_path'] = str(result_dir)

    cfg['PARAMETERS']['model_loss'] = (
        'mlp_cross_entropy'
    )

    config_path = (
        PROJECT / 'configs' / f'{experiment}.ini'
    )

    with open(config_path, 'w') as f:
        cfg.write(f)

    completion = result_dir / 'evaluation.json'

    if completion.exists():

        with np.load(
            result_dir / 'predictions.npz'
        ) as data:

            evaluate_predictions(
                data['labels'],
                data['scores'],
                benchmark
            )

        print("Reusing:", experiment)

        return json.loads(
            completion.read_text()
        )

    os.environ['PYTHONHASHSEED'] = str(seed)
    os.environ['DGLBACKEND'] = 'pytorch'

    run_logged(
        [
            PYTHON, '-u',
            str(WRAPPER_PATH),
            str(seed),
            str(RELEASED_MLP_SCRIPT),
            '-cf',
            str(config_path)
        ],
        f'{experiment}_{time.time_ns()}.log'
    )

    with np.load(
        result_dir / 'predictions.npz'
    ) as data:

        result = evaluate_predictions(
            data['labels'],
            data['scores'],
            benchmark
        )

    original_metrics = json.loads(
        (result_dir / 'metrics.json').read_text()
    )

    result.update(original_metrics)

    result.update({
        'benchmark': benchmark,
        'seed': seed,
        'experiment': experiment,
        'hardware': 'CPU'
    })

    completion.write_text(
        json.dumps(result, indent=4)
    )

    return result


released_mlp_results = pd.DataFrame([
    run_released_mlp('culture_recreation'),
    run_released_mlp('city_government')
])

released_mlp_results.to_csv(
    PROJECT / 'results/released_mlp_results.csv',
    index=False
)

display(
    released_mlp_results[
        [
            'benchmark',
            'training_pairs',
            'best_f1',
            'average_precision',
            'seconds'
        ]
    ].round(4)
)
paper_aligned = core_results[
    (core_results['model'] == 'Paper-aligned MLP')
    & (core_results['seed'] == 42)
][
    [
        'benchmark',
        'best_f1',
        'average_precision'
    ]
].copy()

paper_aligned['model'] = 'Paper-aligned MLP'

released = released_mlp_results[
    [
        'benchmark',
        'best_f1',
        'average_precision'
    ]
].copy()

released['model'] = 'Released MLP (adapted)'

published_mlp = pd.DataFrame([
    {
        'benchmark': 'culture_recreation',
        'best_f1': 0.755,
        'average_precision': 0.618,
        'model': 'Published MLP'
    },
    {
        'benchmark': 'city_government',
        'best_f1': 0.813,
        'average_precision': 0.788,
        'model': 'Published MLP'
    }
])

mlp_comparison = pd.concat(
    [published_mlp, paper_aligned, released],
    ignore_index=True
)

display(mlp_comparison.round(4))

mlp_comparison.to_csv(
    PROJECT / 'results/mlp_implementation_comparison.csv',
    index=False
)

for metric, ylabel in [
    ('average_precision', 'Average Precision'),
    ('best_f1', 'Best F1')
]:

    table = mlp_comparison.pivot(
        index='benchmark',
        columns='model',
        values=metric
    )

    ax = table.plot(
        kind='bar',
        figsize=(9, 5),
        rot=0,
        ylim=(0, 1.08)
    )

    for container in ax.containers:
        ax.bar_label(
            container,
            fmt='%.3f',
            padding=4
        )

    ax.set_ylabel(ylabel)
    ax.set_xlabel('Benchmark')
    ax.set_title(
        f'MLP Implementation Comparison — {ylabel}'
    )

    ax.grid(axis='y', alpha=0.2)

    plt.tight_layout()

    for extension in ['png', 'pdf']:

        plt.savefig(
            PROJECT / 'figures'
            / f'MLP_Comparison_{metric}.{extension}',
            dpi=300,
            bbox_inches='tight'
        )

    plt.close()
