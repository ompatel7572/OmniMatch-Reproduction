from common import *
# EX 3 — Cross-product generalization

def run_transfer_experiment(source, target, seed):

    assert source != target

    experiment = (
        f'E06_transfer_{source}_to_{target}_seed{seed}'
    )

    result_dir = PROJECT / 'results' / experiment
    result_dir.mkdir(parents=True, exist_ok=True)

    completion = result_dir / 'evaluation.json'

    if completion.exists():

        y, s = load_experiment_predictions(
            result_dir, 'OmniMatch'
        )

        evaluate_predictions(y, s, target)

        print("Reusing:", experiment)

        return json.loads(completion.read_text())

    # Regenerate path-specific configs from the same fixed settings.
    source_config = create_experiment_configs(source, seed)['omni_config']

    assert source_config.exists(), source_config

    cfg = configparser.ConfigParser()
    cfg.read(source_config)

    assert cfg['PARAMETERS']['benchmark'] == source

    # Replace only inference inputs and output directory
    target_features = (
        EXTRACT_DIR / 'assets/features'
        / target / 'test_tables'
    )

    cfg['PATHS'].update({
        'test_features_path': str(target_features),
        'test_node_features': str(
            target_features / 'individual_features.pickle'
        ),
        'results_path': str(result_dir)
    })

    for key, path in cfg['PATHS'].items():
        assert Path(path).exists(), (key, path)

    config_path = (
        PROJECT / 'configs' / f'{experiment}.ini'
    )

    with open(config_path, 'w') as f:
        cfg.write(f)

    os.environ['PYTHONHASHSEED'] = str(seed)
    os.environ['DGLBACKEND'] = 'pytorch'
    os.environ['PYTHONUNBUFFERED'] = '1'

    print("\n" + "=" * 70)
    print("Training benchmark:", source)
    print("Testing benchmark:", target)
    print("Seed:", seed)
    print("=" * 70)

    start = time.perf_counter()

    run_logged(
        [
            PYTHON, '-u',
            str(WRAPPER_PATH),
            str(seed),
            str(REPO / 'src/omnimatch_predictors.py'),
            '-cf',
            str(config_path)
        ],
        f'{experiment}_{time.time_ns()}.log'
    )

    elapsed = time.perf_counter() - start

    labels, scores = load_experiment_predictions(
        result_dir, 'OmniMatch'
    )

    # Validate against the TARGET benchmark
    result = evaluate_predictions(
        labels, scores, target
    )

    result.update({
        'experiment': experiment,
        'train_benchmark': source,
        'test_benchmark': target,
        'model': 'OmniMatch',
        'seed': seed,
        'seconds': elapsed,
        'hardware': 'CPU',
        'precomputed_features': True
    })

    np.savez_compressed(
        result_dir / 'evaluated_predictions.npz',
        labels=labels,
        scores=scores
    )

    completion.write_text(
        json.dumps(result, indent=4)
    )

    print(json.dumps(result, indent=4))

    return result


print("Cross-product runner ready.")
transfer_records = []

directions = [
    ('culture_recreation', 'city_government'),
    ('city_government', 'culture_recreation')
]

for source, target in directions:

    for seed in [42]:

        result = run_transfer_experiment(
            source,
            target,
            seed
        )

        transfer_records.append(result)

transfer_results = pd.DataFrame(
    transfer_records
)

transfer_results.to_csv(
    PROJECT / 'results/transfer_all_runs.csv',
    index=False
)

display(
    transfer_results[
        [
            'train_benchmark',
            'test_benchmark',
            'seed',
            'best_f1',
            'average_precision',
            'seconds'
        ]
    ].round(4)
)
core_results = pd.read_csv(
    PROJECT / 'results/core_all_runs.csv'
)

within_results = core_results[
    core_results['model'] == 'OmniMatch'
][
    [
        'benchmark',
        'seed',
        'average_precision',
        'best_f1'
    ]
].copy()

within_results = within_results.rename(
    columns={
        'benchmark': 'test_benchmark',
        'average_precision': 'within_AP',
        'best_f1': 'within_F1'
    }
)

transfer_comparison = transfer_results.merge(
    within_results,
    on=['test_benchmark', 'seed'],
    validate='one_to_one'
)

transfer_comparison['AP_change_pp'] = (
    transfer_comparison['average_precision']
    - transfer_comparison['within_AP']
) * 100

transfer_comparison['F1_change_pp'] = (
    transfer_comparison['best_f1']
    - transfer_comparison['within_F1']
) * 100

display(
    transfer_comparison[
        [
            'train_benchmark',
            'test_benchmark',
            'seed',
            'within_AP',
            'average_precision',
            'AP_change_pp',
            'within_F1',
            'best_f1',
            'F1_change_pp'
        ]
    ].round(4)
)

transfer_summary = transfer_comparison.groupby(
    ['train_benchmark', 'test_benchmark']
).agg(
    runs=('seed', 'count'),
    within_AP_mean=('within_AP', 'mean'),
    transfer_AP_mean=('average_precision', 'mean'),
    transfer_AP_std=('average_precision', 'std'),
    AP_change_pp=('AP_change_pp', 'mean'),
    within_F1_mean=('within_F1', 'mean'),
    transfer_F1_mean=('best_f1', 'mean'),
    transfer_F1_std=('best_f1', 'std'),
    F1_change_pp=('F1_change_pp', 'mean')
).reset_index()

display(transfer_summary.round(4))

transfer_comparison.to_csv(
    PROJECT / 'results/transfer_comparison.csv',
    index=False
)

transfer_summary.to_csv(
    PROJECT / 'results/transfer_summary.csv',
    index=False
)

# Single-seed transfer: no fictitious standard deviations or error bars.
fig, axes = plt.subplots(
    1, 2,
    figsize=(12, 5)
)

x = np.arange(2)
width = 0.34

for ax, metric, title in zip(
    axes,
    ['AP', 'F1'],
    ['Average Precision', 'Best F1']
):

    ordered = transfer_summary.set_index(
        'test_benchmark'
    ).loc[
        ['city_government', 'culture_recreation']
    ]

    within = ordered[f'within_{metric}_mean']
    transfer = ordered[f'transfer_{metric}_mean']

    bars1 = ax.bar(
        x - width / 2,
        within,
        width,
        label='Within-product',
        color='#64748b'
    )

    bars2 = ax.bar(
        x + width / 2,
        transfer,
        width,
        label='Cross-product',
        color='#8055B7'
    )

    ax.bar_label(bars1, fmt='%.3f', padding=5)
    ax.bar_label(bars2, fmt='%.3f', padding=5)

    ax.set_xticks(x)

    ax.set_xticklabels([
        'City Government',
        'Culture Recreation'
    ])

    ax.set_ylim(0, 1.08)
    ax.set_ylabel(title)
    ax.set_title(title)
    ax.grid(axis='y', alpha=0.2)
    ax.legend(loc='lower right')

fig.suptitle(
    'OmniMatch — Generalization Across Data Products\n'
'Both within- and cross-product: seed 42',    fontsize=13
)

fig.tight_layout()

for extension in ['png', 'pdf']:

    fig.savefig(
        PROJECT / 'figures'
        / f'Figure_9_OmniMatch_transfer.{extension}',
        dpi=300,
        bbox_inches='tight'
    )

plt.close(fig)
