from common import *
# EX 4 — Leave-one-out similarity ablation

import textwrap
import hashlib

# Read the pinned original implementation
original_predictor = (
    REPO / 'src' / 'omnimatch_predictors.py'
)

original_source = original_predictor.read_text()

original_hash = hashlib.sha256(
    original_predictor.read_bytes()
).hexdigest()

print("Original SHA256:", original_hash)

# Add a controlled edge-filtering step after
# the original top-k graph construction.

original_return = "    return edge_list, edge_types"

assert original_source.count(original_return) == 1

ablation_filter = textwrap.indent(
    textwrap.dedent("""
        drop_relation = int(
            os.environ['OMNIMATCH_DROP_RELATION']
        )

        counts_before = {
            i: edge_types.count(i)
            for i in range(num_of_features)
        }

        kept = [
            (edge, relation)
            for edge, relation in zip(
                edge_list, edge_types
            )
            if relation != drop_relation
        ]

        assert len(kept) > 0

        edge_list = [edge for edge, relation in kept]

        edge_types = [
            relation for edge, relation in kept
        ]

        counts_after = {
            i: edge_types.count(i)
            for i in range(num_of_features)
        }

        assert counts_after[drop_relation] == 0

        for relation in range(num_of_features):

            if relation != drop_relation:

                assert (
                    counts_before[relation]
                    == counts_after[relation]
                )

        print("Relation removed:", drop_relation)
        print("Edges before:", counts_before)
        print("Edges after:", counts_after)
    """).strip(),
    "    "
)

ablation_source = original_source.replace(
    original_return,
    ablation_filter + "\n\n" + original_return,
    1
)

# Preserve every node, even if removing a relation
# leaves some nodes without edges.

old_graph = "graph = dgl.graph((et[0], et[1]))"

new_graph = (
    "graph = dgl.graph("
    "(et[0], et[1]), "
    "num_nodes=len(ids_to_features))"
)

assert ablation_source.count(old_graph) == 2

ablation_source = ablation_source.replace(
    old_graph,
    new_graph
)

# Ensure the modified predictor imports the
# original OmniMatch modules.

ablation_source = (
    "import sys\n"
    f"sys.path.insert(0, {str(REPO / 'src')!r})\n\n"
    + ablation_source
)

ABLATION_SCRIPT = (
    PROJECT / 'patches/omnimatch_ablation.py'
)

ABLATION_SCRIPT.write_text(ablation_source)

# Check Python syntax without executing training
compile(
    ablation_source,
    str(ABLATION_SCRIPT),
    'exec'
)

print("Ablation predictor created.")
print("Original repository remains unchanged.")
RELATIONS = {
    'rare_tokens': 0,
    'embedding': 1,
    'distribution': 2,
    'jaccard': 3,
    'containment': 4
}

def run_ablation(benchmark, removed_relation):

    seed = 42

    experiment = (
        f'E07_{benchmark}_without_'
        f'{removed_relation}_seed42'
    )

    result_dir = (
        PROJECT / 'results' / experiment
    )

    result_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    completion = result_dir / 'evaluation.json'

    if completion.exists():

        y, s = load_experiment_predictions(
            result_dir, 'OmniMatch'
        )

        evaluate_predictions(y, s, benchmark)

        print("Reusing:", experiment)

        return json.loads(
            completion.read_text()
        )

    # Load the corresponding full-model configuration
    base_config = create_experiment_configs(benchmark, seed)['omni_config']

    cfg = configparser.ConfigParser()
    cfg.read(base_config)

    actual_feature_order = [
        name
        for name, enabled in cfg['FEATURES'].items()
        if enabled == 'True'
    ]

    assert actual_feature_order == [
        'jaccard_frequent',
        'value_embeddings',
        'value_distribution',
        'jaccard_containment'
    ], actual_feature_order

    assert cfg['PARAMETERS']['graph_construction'] == 'topk'

    cfg['PATHS']['results_path'] = str(result_dir)

    # Embeddings are not required for this analysis
    cfg['SAVEFILES']['write_embeddings'] = 'False'

    config_path = (
        PROJECT / 'configs'
        / f'{experiment}.ini'
    )

    with open(config_path, 'w') as f:
        cfg.write(f)

    relation_id = RELATIONS[removed_relation]

    os.environ['PYTHONHASHSEED'] = str(seed)
    os.environ['DGLBACKEND'] = 'pytorch'
    os.environ['PYTHONUNBUFFERED'] = '1'

    os.environ['OMNIMATCH_DROP_RELATION'] = (
        str(relation_id)
    )

    print("\n" + "=" * 70)
    print("Benchmark:", benchmark)
    print("Removed relation:", removed_relation)
    print("Seed:", seed)
    print("=" * 70)

    start = time.perf_counter()

    try:

        run_logged(
            [
                PYTHON, '-u',
                str(WRAPPER_PATH),
                str(seed),
                str(ABLATION_SCRIPT),
                '-cf',
                str(config_path)
            ],
            f'{experiment}_{time.time_ns()}.log'
        )

    finally:

        os.environ.pop(
            'OMNIMATCH_DROP_RELATION',
            None
        )

    elapsed = time.perf_counter() - start

    labels, scores = load_experiment_predictions(
        result_dir,
        'OmniMatch'
    )

    result = evaluate_predictions(
        labels,
        scores,
        benchmark
    )

    result.update({
        'experiment': experiment,
        'benchmark': benchmark,
        'removed_relation': removed_relation,
        'removed_relation_id': relation_id,
        'active_relations': 4,
        'parameter_relation_slots': 5,
        'seed': seed,
        'seconds': elapsed,
        'hardware': 'CPU'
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


print("Ablation runner ready.")
ablation_records = []

for benchmark in [
    'culture_recreation',
    'city_government'
]:

    for removed_relation in RELATIONS:

        result = run_ablation(
            benchmark,
            removed_relation
        )

        ablation_records.append(result)

ablation_results = pd.DataFrame(
    ablation_records
)

ablation_results.to_csv(
    PROJECT / 'results/ablation_all_runs.csv',
    index=False
)

display(
    ablation_results[
        [
            'benchmark',
            'removed_relation',
            'best_f1',
            'average_precision',
            'seconds'
        ]
    ].round(4)
)
core_results = pd.read_csv(
    PROJECT / 'results/core_all_runs.csv'
)

full_model = core_results[
    (core_results['model'] == 'OmniMatch')
    & (core_results['seed'] == 42)
][
    [
        'benchmark',
        'average_precision',
        'best_f1'
    ]
].rename(
    columns={
        'average_precision': 'full_AP',
        'best_f1': 'full_F1'
    }
)

ablation_comparison = ablation_results.merge(
    full_model,
    on='benchmark',
    validate='many_to_one'
)

# Positive drop means the removal harmed performance.
# Negative drop means performance improved.

ablation_comparison['AP_drop_pp'] = (
    ablation_comparison['full_AP']
    - ablation_comparison['average_precision']
) * 100

ablation_comparison['F1_drop_pp'] = (
    ablation_comparison['full_F1']
    - ablation_comparison['best_f1']
) * 100

ablation_comparison['relative_F1_drop_pct'] = (
    ablation_comparison['full_F1']
    - ablation_comparison['best_f1']
) / ablation_comparison['full_F1'] * 100

display(
    ablation_comparison[
        [
            'benchmark',
            'removed_relation',
            'full_AP',
            'average_precision',
            'AP_drop_pp',
            'full_F1',
            'best_f1',
            'F1_drop_pp',
            'relative_F1_drop_pct'
        ]
    ].round(4)
)

ablation_comparison.to_csv(
    PROJECT / 'results/ablation_comparison.csv',
    index=False
)
relation_order = [
    'jaccard',
    'rare_tokens',
    'containment',
    'embedding',
    'distribution'
]

relation_names = [
    'Full-value Jaccard',
    'Rare-token Jaccard',
    'Set containment',
    'Embedding similarity',
    'Distribution similarity'
]

fig, axes = plt.subplots(
    1, 2,
    figsize=(13, 6)
)

y = np.arange(len(relation_order))
width = 0.35

for ax, metric, title in zip(
    axes,
    ['AP_drop_pp', 'F1_drop_pp'],
    ['Average Precision', 'Best F1']
):

    for benchmark, offset, color, label in [
        (
            'city_government',
            -width / 2,
            '#64748b',
            'City Government'
        ),
        (
            'culture_recreation',
            width / 2,
            '#8055B7',
            'Culture Recreation'
        )
    ]:

        values = (
            ablation_comparison[
                ablation_comparison['benchmark']
                == benchmark
            ]
            .set_index('removed_relation')
            .loc[relation_order, metric]
        )

        bars = ax.barh(
            y + offset,
            values,
            height=width,
            color=color,
            label=label
        )

        ax.bar_label(
            bars,
            fmt='%.2f',
            padding=3,
            fontsize=9
        )

    ax.set_yticks(y)
    ax.set_yticklabels(relation_names)

    ax.axvline(
        0,
        color='black',
        linewidth=1
    )

    ax.set_xlabel(
        'Performance decrease (percentage points)'
    )

    ax.set_title(title)
    ax.invert_yaxis()
    ax.grid(axis='x', alpha=0.2)
    ax.legend()

    ax.margins(x=0.15)

fig.suptitle(
    'OmniMatch — Leave-One-Relation-Out Ablation\n'
    'Comparison against full model, seed 42',
    fontsize=14
)

fig.tight_layout()

for extension in ['png', 'pdf']:

    fig.savefig(
        PROJECT / 'figures'
        / f'Leave_One_Out_Ablation.{extension}',
        dpi=300,
        bbox_inches='tight'
    )

plt.close(fig)
