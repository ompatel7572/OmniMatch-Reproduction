from common import *
core=pd.read_csv(PROJECT/'results/core_all_runs.csv')
transfer=pd.read_csv(PROJECT/'results/transfer_all_runs.csv')
ablation=pd.read_csv(PROJECT/'results/ablation_all_runs.csv')
released=pd.read_csv(PROJECT/'results/released_mlp_results.csv')
assert (len(core),len(transfer),len(ablation),len(released))==(18,2,10,2)
assert not transfer.duplicated(['train_benchmark','test_benchmark','seed']).any()
assert not ablation.duplicated(['benchmark','removed_relation','seed']).any()
assert not released.duplicated(['benchmark','seed']).any()
# Original paper Table 3. Paper-aligned MLP is a reconstructed baseline, not the released one.
published=pd.DataFrame([
('city_government','OmniMatch',.857,.920),('city_government','Random Forest',.827,.805),('city_government','Paper-aligned MLP',.813,.788),
('culture_recreation','OmniMatch',.894,.921),('culture_recreation','Random Forest',.862,.835),('culture_recreation','Paper-aligned MLP',.755,.618)],columns=['benchmark','model','published_F1','published_AP'])
summary=pd.read_csv(PROJECT/'results/core_robustness_summary.csv').merge(published,on=['benchmark','model'],validate='one_to_one')
summary['AP_difference_pp']=(summary.AP_mean-summary.published_AP)*100
summary['F1_difference_pp']=(summary.F1_mean-summary.published_F1)*100
summary.to_csv(PROJECT/'results/published_vs_reproduced.csv',index=False)
display(summary.round(4))
# Final manifest documents completeness, not exact cross-hardware determinism.
assert all((PROJECT/'results'/f'E05_{b}_seed{s}'/'summary.csv').exists() for b in ['city_government','culture_recreation'] for s in [42,43,44])
for group in [core,transfer,ablation,released]:
    assert np.isfinite(group[['best_f1','average_precision']].to_numpy()).all()
manifest={'status':'complete','core_runs':18,'transfer_runs':2,'ablation_runs':10,'released_mlp_runs':2,'total_model_runs':32,'upstream_commit':COMMIT,'dataset_md5':EXPECTED_MD5,'generated_utc':pd.Timestamp.now(tz='UTC').isoformat(),'scope':'Precomputed features; CPU; AP primary; extensions seed 42.'}
(PROJECT/'metadata/final_run_manifest.json').write_text(json.dumps(manifest,indent=2))
print(json.dumps(manifest,indent=2))
