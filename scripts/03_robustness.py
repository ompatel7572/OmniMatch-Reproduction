from common import *
for benchmark in ['culture_recreation','city_government']:
    for seed in [42,43,44]:
        # Seed 42 is validated and reused from stage 02; the other 12 models are trained here.
        run_experiment(benchmark,seed)
frames=[pd.read_csv(PROJECT/'results'/f'E05_{benchmark}_seed{seed}'/'summary.csv') for benchmark in ['culture_recreation','city_government'] for seed in [42,43,44]]
all_results=pd.concat(frames,ignore_index=True)
assert len(all_results)==18 and not all_results.duplicated(['benchmark','model','seed']).any()
all_results.to_csv(PROJECT/'results/core_all_runs.csv',index=False)
summary=all_results.groupby(['benchmark','model']).agg(runs=('seed','count'),AP_mean=('average_precision','mean'),AP_std=('average_precision','std'),F1_mean=('best_f1','mean'),F1_std=('best_f1','std'),AP_min=('average_precision','min'),AP_max=('average_precision','max'))
assert (summary.runs==3).all()
summary.to_csv(PROJECT/'results/core_robustness_summary.csv')
display(summary.round(4))
for metric,label in [('average_precision','Average Precision'),('best_f1','Best F1')]:
    fig, axes=plt.subplots(1,2,figsize=(12,5),sharey=True)
    for ax,benchmark in zip(axes,['city_government','culture_recreation']):
        subset=all_results[all_results.benchmark==benchmark]
        for model, group in subset.groupby('model'):
            group=group.sort_values('seed'); ax.plot(group.seed,group[metric],marker='o',label=model)
        ax.set(title=benchmark.replace('_',' ').title(),xlabel='Seed',ylabel=label,xticks=[42,43,44],ylim=(0,1.02)); ax.grid(alpha=.2); ax.legend()
    fig.tight_layout()
    for ext in ['png','pdf']: fig.savefig(PROJECT/'figures'/f'Core_robustness_{metric}.{ext}',dpi=300,bbox_inches='tight')
    plt.close(fig)
