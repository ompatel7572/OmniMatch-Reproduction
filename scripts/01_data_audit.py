from common import *
import ast
from tqdm.auto import tqdm

# Original development cell 7
def show_tree(path, depth=0, max_depth=4):

    if depth > max_depth:
        return

    directories = sorted(
        p for p in path.iterdir() if p.is_dir()
    )

    files = [
        p for p in path.iterdir()
        if p.is_file()
    ]

    print(
        '    ' * depth
        + f'📁 {path.name}/'
        + f' ({len(files)} files)'
    )

    for directory in directories:
        show_tree(directory, depth + 1, max_depth)


show_tree(EXTRACT_DIR)

# Original development cell 8
import pandas as pd

records = []

for path in EXTRACT_DIR.rglob('*'):

    if path.is_file():
        records.append({
            'path': str(path.relative_to(EXTRACT_DIR)),
            'extension': path.suffix,
            'size_mb': round(
                path.stat().st_size / 1024**2, 4
            )
        })

inventory = pd.DataFrame(records)

inventory.to_csv(
    PROJECT / 'metadata/dataset_inventory.csv',
    index=False
)

print("Total files:", len(inventory))

display(
    inventory.groupby('extension').agg(
        file_count=('path', 'count'),
        total_size_mb=('size_mb', 'sum')
    )
)

print("\nPickle files:")

display(
    inventory[
        inventory['extension'].isin(['.pickle', '.pkl'])
    ].reset_index(drop=True)
)

print("\nTraining sample files:")

display(
    inventory[
        inventory['extension'] == '.txt'
    ].reset_index(drop=True)
)

# Original development cell 10
for filename in [
    'omnimatch_predictors_config.ini',
    'rf_predictor_config.ini'
]:

    path = REPO / 'config_files' / filename

    print("\n" + "=" * 70)
    print(filename)
    print("=" * 70)

    if path.exists():
        print(path.read_text())
    else:
        print("Configuration file not found.")

# Original development cell 11
pd.set_option('display.max_colwidth', None)
pd.set_option('display.max_rows', 100)

for benchmark in [
    'city_government',
    'culture_recreation'
]:
    print("\n" + "=" * 70)
    print(benchmark.upper())
    print("=" * 70)

    for split in ['train_tables', 'test_tables']:

        path = (
            EXTRACT_DIR / 'assets/features'
            / benchmark / split
        )

        print(f"\n{split}:")

        for file in sorted(path.glob('*.pickle')):
            print(
                file.name,
                "|",
                round(file.stat().st_size / 1024**2, 3),
                "MB"
            )

# Original development cell 12
for benchmark in [
    'city_government',
    'culture_recreation'
]:

    print("\n" + "=" * 60)
    print(benchmark.upper())
    print("=" * 60)

    folder = (
        EXTRACT_DIR / 'assets/samples' / benchmark
    )

    for file in sorted(folder.glob('*.txt')):

        lines = [
            line.strip()
            for line in file.read_text().splitlines()
            if line.strip()
        ]

        print("\nFile:", file.name)
        print("Number of entries:", len(lines))
        print("First five entries:", lines[:5])

# Original development cell 13
audit_records = []

for benchmark in [
    'city_government',
    'culture_recreation'
]:

    for split in ['train_tables', 'test_tables']:

        folder = (
            EXTRACT_DIR / 'datasets'
            / benchmark / split
        )

        for file in sorted(folder.glob('*.csv')):

            try:
                df = pd.read_csv(
                    file,
                    low_memory=False
                )

                audit_records.append({
                    'benchmark': benchmark,
                    'split': split,
                    'table': file.name,
                    'rows': df.shape[0],
                    'columns': df.shape[1],
                    'missing_values': int(
                        df.isna().sum().sum()
                    )
                })

            except Exception as e:
                print("Error:", file.name, str(e))
                raise

table_audit = pd.DataFrame(audit_records)

summary = table_audit.groupby(
    ['benchmark', 'split']
).agg(
    tables=('table', 'count'),
    total_rows=('rows', 'sum'),
    total_columns=('columns', 'sum'),
    largest_table=('rows', 'max'),
    missing_values=('missing_values', 'sum')
)

display(summary)

table_audit.to_csv(
    PROJECT / 'metadata/table_audit.csv',
    index=False
)

summary.to_csv(
    PROJECT / 'metadata/table_audit_summary.csv'
)

# Original development cell 14
import pickle

label_records = []

for benchmark in [
    'city_government',
    'culture_recreation'
]:

    for split in ['train_pairs', 'test_pairs']:

        folder = (
            EXTRACT_DIR / 'assets/matches'
            / benchmark / split
        )

        print(f"\n{benchmark} | {split}")

        for file in sorted(folder.glob('*.pickle')):

            with open(file, 'rb') as f:
                obj = pickle.load(f)

            print("\nFilename:", file.name)
            print("Object type:", type(obj).__name__)
            print("Top-level length:", len(obj))

            if isinstance(obj, dict):
                example = next(iter(obj.items()), None)
            else:
                example = next(iter(obj), None)

            print("Example:", repr(example)[:500])

            label_records.append({
                'benchmark': benchmark,
                'split': split,
                'file': file.name,
                'object_type': type(obj).__name__,
                'top_level_length': len(obj)
            })

            del obj

label_audit = pd.DataFrame(label_records)

display(label_audit)

label_audit.to_csv(
    PROJECT / 'metadata/label_audit.csv',
    index=False
)

# Original development cell 24
for name, path in config['PATHS'].items():

    exists = Path(path).exists()

    print(f"{name:25s}: {'OK' if exists else 'MISSING'}")

    assert exists, f"Missing path: {path}"

sampled_tables = [
    line.strip()
    for line in SAMPLE_FILE.read_text().splitlines()
    if line.strip()
]

missing_tables = [
    table for table in sampled_tables
    if not (TRAIN_DIR / table).exists()
]

assert not missing_tables, missing_tables

print("\nSelected training tables:", len(sampled_tables))

print("\nRequired similarity files:")

for split in ['train_tables', 'test_tables']:

    for feature in config['FEATURES']:

        for pair_type in ['pos', 'neg']:

            file = (
                FEATURE_DIR / split
                / f'{feature}_{pair_type}.pickle'
            )

            assert file.exists(), file

print("All required similarity files are available.")

# Original development cell 25
import numpy as np
import pickle

for split in ['train_tables', 'test_tables']:

    file = (
        FEATURE_DIR / split
        / 'individual_features.pickle'
    )

    with open(file, 'rb') as f:
        node_features = pickle.load(f)

    X = np.asarray(
        list(node_features.values()),
        dtype=np.float32
    )

    print("\nSplit:", split)
    print("Number of nodes:", X.shape[0])
    print("Input feature dimension:", X.shape[1])
    print("Feature matrix shape:", X.shape)

    print("NaN values:", np.isnan(X).sum())
    print("Infinite values:", np.isinf(X).sum())

    print("First column:", next(iter(node_features)))
    print("First 15 features:", X[0, :15])

    assert np.isfinite(X).all(), (
        "Non-finite node features detected"
    )

# Original development cell 20
test_code = """
import sys
import torch
import dgl
import numpy
import pandas
import scipy
import sklearn
import torchmetrics

from dgl.nn import RelGraphConv

print("Python:", sys.version)
print("PyTorch:", torch.__version__)
print("DGL:", dgl.__version__)
print("NumPy:", numpy.__version__)
print("Pandas:", pandas.__version__)
print("SciPy:", scipy.__version__)
print("Scikit-learn:", sklearn.__version__)
print("TorchMetrics:", torchmetrics.__version__)

# Small multi-relational graph
src = torch.tensor([0, 1, 2, 0])
dst = torch.tensor([1, 2, 0, 2])

graph = dgl.graph((src, dst))

relations = torch.tensor([0, 1, 0, 1])

features = torch.randn(3, 8)

layer = RelGraphConv(
    in_feat=8,
    out_feat=16,
    num_rels=2
)

output = layer(graph, features, relations)

# Verify backward propagation as well
loss = output.square().mean()
loss.backward()

assert output.shape == (3, 16)
assert torch.isfinite(output).all()

print("\\nOutput shape:", output.shape)
print("Loss:", loss.item())
print("RGCN forward and backward passes successful.")
"""

run_logged(
    [PYTHON, '-c', test_code],
    'E01_rgcn_compatibility_test.log'
)

# Original development cell 26
source_test = f"""
import sys

sys.path.insert(0, {str(REPO / 'src')!r})

import tools
import omnimatch_models
import omnimatch_predictors
import rf_classifier
import rf_predictor

print("All prediction modules imported successfully.")
"""

run_logged(
    [PYTHON, '-c', source_test],
    'E02_source_import_test.log'
)

# Original development cell 47
# EX 3 — Source audit for transfer, ablation and MLP

import ast
import hashlib

source_files = [
    'omnimatch_predictors.py',
    'omnimatch_models.py',
    'tools.py',
    'rf_predictor.py'
]

audit_dir = PROJECT / 'metadata' / 'source_audit'
audit_dir.mkdir(parents=True, exist_ok=True)

for filename in source_files:

    path = REPO / 'src' / filename
    source = path.read_text()

    (audit_dir / filename).write_text(source)

    print("\n" + "=" * 80)
    print(filename)
    print("SHA256:", hashlib.sha256(
        path.read_bytes()
    ).hexdigest())
    print("=" * 80)

    if filename in [
        'omnimatch_predictors.py',
        'omnimatch_models.py'
    ]:
        print(source)

    else:
        tree = ast.parse(source)

        keywords = [
            'graph', 'feature', 'sample',
            'prepare', 'configuration',
            'filter', 'train', 'predict'
        ]

        for node in tree.body:

            if isinstance(node, ast.FunctionDef):

                if any(
                    keyword in node.name.lower()
                    for keyword in keywords
                ):
                    print(
                        ast.get_source_segment(
                            source, node
                        )
                    )
                    print("\n")

print("\nSource audit completed.")

for b, nt, nc in [('city_government',110,703),('culture_recreation',120,687)]:
    row=table_audit[(table_audit.benchmark==b)&(table_audit.split=='test_tables')]
    assert len(row)==nt and row['columns'].sum()==nc
print('Dataset and compatibility audit passed.')
