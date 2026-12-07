from common import *
# Both datasets, seed 42. No tuning against the test labels.
for benchmark in ['culture_recreation','city_government']:
    display(run_experiment(benchmark,42).round(4))
    root=PROJECT/'results'/f'E05_{benchmark}_seed42'
    fig, ax=plt.subplots(figsize=(8,6))
    for name, subfolder in [('OmniMatch','omnimatch'),('Random Forest','random_forest'),('Paper-aligned MLP','paper_aligned_mlp')]:
        y,s=load_experiment_predictions(root/subfolder,name)
        p,r,_=precision_recall_curve(y,s)
        ax.plot(r,p,lw=2,label=f'{name} (AP={average_precision_score(y,s):.4f})')
    ax.set(xlabel='Recall',ylabel='Precision',xlim=(0,1.02),ylim=(0,1.02),title=f'{benchmark.replace("_"," ").title()} — seed 42 (paper-aligned MLP)')
    ax.grid(alpha=.2); ax.legend(loc='lower left'); fig.tight_layout()
    label='8a' if benchmark=='city_government' else '8b'
    for ext in ['png','pdf']: fig.savefig(PROJECT/'figures'/f'Figure_{label}_reproduction.{ext}',dpi=300,bbox_inches='tight')
    plt.close(fig)
