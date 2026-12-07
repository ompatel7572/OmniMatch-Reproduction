"""Create a portable package containing source, downloaded archive, and generated artifacts."""
from paths import *
import argparse, zipfile, hashlib

def export_bundle(checkpoint=False, include_data=True):
    if not checkpoint:
        manifest=PROJECT/'metadata/final_run_manifest.json'
        assert manifest.exists() and json.loads(manifest.read_text())['total_model_runs']==32, 'Run summary stage first.'
    out=ROOT.parent/('OmniMatch_Group7_checkpoint.zip' if checkpoint else 'OmniMatch_Group7_FINAL_RESULTS.zip')
    included=[]
    for p in sorted(ROOT.rglob('*')):
        if not p.is_file(): continue
        rel=p.relative_to(ROOT)
        if any(x in ('.work','.git','__pycache__','.ipynb_checkpoints') for x in rel.parts): continue
        if p.suffix in ('.part','.pyc') or rel==Path('SHA256SUMS.txt'): continue
        if rel==Path('data/data-products-matching.zip') and not include_data: continue
        included.append((p,rel))
    if include_data: assert ZIP_PATH.is_file(), 'Missing original data archive'
    if not checkpoint: assert len(list((PROJECT/'results').glob('**/evaluation.json')))==32, 'Expected 32 evaluated runs'
    with zipfile.ZipFile(out,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=4,allowZip64=True) as z:
        checks=[]
        for p,rel in included:
            h=hashlib.sha256()
            with p.open('rb') as f:
                for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
            checks.append(f'{h.hexdigest()}  {rel.as_posix()}')
            z.write(p,Path('OmniMatch_Group7_Reproduction')/rel)
        z.writestr('OmniMatch_Group7_Reproduction/SHA256SUMS.txt','\n'.join(checks)+'\n')
    print(f'Exported {out} ({out.stat().st_size/1024**2:.1f} MiB)')
    return out

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--checkpoint',action='store_true'); p.add_argument('--no-data',action='store_true'); args=p.parse_args()
    export_bundle(args.checkpoint,not args.no_data)
