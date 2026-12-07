"""Run every stage in order, or selected stages. No Google Drive required."""
import argparse, subprocess, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
STAGES={1:'01_data_audit.py',2:'02_core.py',3:'03_robustness.py',4:'04_transfer.py',5:'05_ablation.py',6:'06_released_mlp.py',7:'07_summary.py'}
parser=argparse.ArgumentParser()
parser.add_argument('--stage',type=int,choices=range(8),help='Run one stage; 0 = environment setup')
parser.add_argument('--no-export',action='store_true')
args=parser.parse_args()
subprocess.run([sys.executable,str(ROOT/'scripts/setup_environment.py')],cwd=ROOT,check=True)
python=ROOT/'.work/omnimatch_env/bin/python'
for stage in (list(STAGES) if args.stage is None else ([] if args.stage==0 else [args.stage])):
    print(f'Running stage {stage}: {STAGES[stage]}',flush=True)
    subprocess.run([str(python),'-u',str(ROOT/'scripts'/STAGES[stage])],cwd=ROOT,check=True)
if args.stage in (None,7) and not args.no_export:
    subprocess.run([str(python),str(ROOT/'scripts/export_bundle.py')],cwd=ROOT,check=True)
