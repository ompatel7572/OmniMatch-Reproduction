from pathlib import Path
import os, sys, json, subprocess, time
ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT / 'artifacts'
WORK = ROOT / '.work'
REPO = WORK / 'omnimatch'
EXTRACT_DIR = WORK / 'data'
ZIP_PATH = ROOT / 'data' / 'data-products-matching.zip'
VENV = WORK / 'omnimatch_env'
PYTHON = str(VENV / 'bin/python')
COMMIT = '515f8ceda59856bc516d7a053c6f32d609111f96'
REPO_URL = 'https://github.com/amazon-science/omnimatch.git'
DATA_URL = 'https://zenodo.org/records/15705578/files/data-products-matching.zip?download=1'
EXPECTED_MD5 = 'daca6f90a26c346d945f4bdede97bfb2'
for name in ['configs','logs','results','figures','checkpoints','patches','metadata','templates']:
    (PROJECT / name).mkdir(parents=True, exist_ok=True)
WORK.mkdir(exist_ok=True)
ZIP_PATH.parent.mkdir(exist_ok=True)
os.environ['DGLBACKEND'] = 'pytorch'
os.environ['MPLBACKEND'] = 'Agg'
os.environ['PYTHONUNBUFFERED'] = '1'

def run_logged(command, log_name):
    log_path = PROJECT / 'logs' / log_name
    if log_path.exists():
        log_path = log_path.with_name(log_path.stem + '_' + str(time.time_ns()) + log_path.suffix)
    with log_path.open('w', encoding='utf-8') as log:
        process = subprocess.Popen([str(x) for x in command], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in process.stdout:
            print(line, end='', flush=True)
            log.write(line); log.flush()
        code = process.wait()
    if code:
        raise RuntimeError(f'Command failed ({code}). See {log_path}')

def display(obj):
    print(obj.to_string() if hasattr(obj, 'to_string') else obj)
