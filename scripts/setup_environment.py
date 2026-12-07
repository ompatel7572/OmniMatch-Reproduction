"""Acquire checksum-verified dataset and pinned upstream source; install isolated CPU environment."""
from paths import *
import hashlib, shutil, urllib.request, zipfile, platform, importlib.metadata
from datetime import datetime, timezone

def digest(path, algorithm='md5'):
    h = hashlib.new(algorithm)
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''): h.update(block)
    return h.hexdigest()

def setup():
    if platform.system() != 'Linux' or platform.machine() not in ('x86_64','AMD64'):
        raise RuntimeError('Use Linux x86-64 (e.g. Colab CPU) for the tested dependency family.')
    host = {'time_utc': datetime.now(timezone.utc).isoformat(), 'python':sys.version,'platform':platform.platform(),'logical_cpus':os.cpu_count(),'free_disk_bytes':shutil.disk_usage(ROOT).free}
    try:
        import psutil
        host['ram_bytes']=psutil.virtual_memory().total
    except ImportError: pass
    host_file=PROJECT/'metadata/environment_initial.json'
    if not host_file.exists(): host_file.write_text(json.dumps(host,indent=2))
    (PROJECT/'metadata/environment_latest.json').write_text(json.dumps(host,indent=2))
    if not REPO.exists(): run_logged(['git','clone',REPO_URL,REPO], 'setup_clone.log')
    if subprocess.check_output(['git','-C',str(REPO),'rev-parse','HEAD'],text=True).strip()!=COMMIT:
        run_logged(['git','-C',REPO,'checkout','--detach',COMMIT], 'setup_checkout.log')
    actual=subprocess.check_output(['git','-C',str(REPO),'rev-parse','HEAD'],text=True).strip()
    assert actual==COMMIT
    assert not subprocess.check_output(['git','-C',str(REPO),'status','--porcelain','--untracked-files=no'],text=True).strip(), 'Upstream tracked files have changed.'
    (PROJECT/'metadata/repository_commit.txt').write_text(actual+'\n')
    shutil.copy2(REPO/'requirements.txt',PROJECT/'metadata/author_requirements.txt')
    if (REPO/'LICENSE.txt').exists(): shutil.copy2(REPO/'LICENSE.txt',PROJECT/'metadata/upstream_LICENSE.txt')
    if not ZIP_PATH.exists():
        part=ZIP_PATH.with_suffix('.part')
        print('Downloading official Zenodo archive...',flush=True)
        req=urllib.request.Request(DATA_URL,headers={'User-Agent':'OmniMatch-reproduction/1.0'})
        with urllib.request.urlopen(req,timeout=180) as r, part.open('wb') as f:
            shutil.copyfileobj(r,f,1024*1024)
        if digest(part)!=EXPECTED_MD5: raise ValueError('Downloaded archive checksum mismatch.')
        part.replace(ZIP_PATH)
    if digest(ZIP_PATH)!=EXPECTED_MD5: raise ValueError(f'Checksum mismatch: delete {ZIP_PATH} and retry.')
    (PROJECT/'metadata/dataset.json').write_text(json.dumps({'source':DATA_URL,'zenodo_doi':'10.5281/zenodo.15705578','md5':EXPECTED_MD5,'sha256':digest(ZIP_PATH,'sha256'),'size_bytes':ZIP_PATH.stat().st_size},indent=2))
    marker=EXTRACT_DIR/'.extraction_complete'
    if not marker.exists() or marker.read_text()!=EXPECTED_MD5:
        if EXTRACT_DIR.exists(): shutil.rmtree(EXTRACT_DIR)
        EXTRACT_DIR.mkdir()
        with zipfile.ZipFile(ZIP_PATH) as z:
            for info in z.infolist():
                target=(EXTRACT_DIR/info.filename).resolve()
                assert target.is_relative_to(EXTRACT_DIR.resolve()), 'Unsafe archive member'
            z.extractall(EXTRACT_DIR)
        marker.write_text(EXPECTED_MD5)
    for b in ('city_government','culture_recreation'):
        assert (EXTRACT_DIR/'assets/features'/b/'test_tables/individual_features.pickle').is_file()
        assert (EXTRACT_DIR/'assets/samples'/b/'samples_2_20.txt').is_file()
    installed=WORK/'environment_ready.json'
    requirement_hash=digest(ROOT/'requirements.txt','sha256')
    if not Path(PYTHON).exists() or not installed.exists() or json.loads(installed.read_text()).get('requirements_sha256')!=requirement_hash:
        run_logged([sys.executable,'-m','pip','install','uv'],'setup_uv.log')
        uv=shutil.which('uv'); assert uv, 'uv executable missing'
        run_logged([uv,'python','install','3.11'],'setup_python.log')
        if not Path(PYTHON).exists(): run_logged([uv,'venv','--python','3.11','--seed',VENV],'setup_venv.log')
        run_logged([PYTHON,'-m','pip','install','torch==2.2.2','--index-url','https://download.pytorch.org/whl/cpu'],'setup_torch.log')
        run_logged([PYTHON,'-m','pip','install','-r',ROOT/'requirements.txt'],'setup_dependencies.log')
        run_logged([PYTHON,'-m','pip','check'],'setup_pip_check.log')
        installed.write_text(json.dumps({'requirements_sha256':requirement_hash}))
    freeze=subprocess.check_output([PYTHON,'-m','pip','freeze','--all'],text=True)
    (PROJECT/'metadata/requirements_reproduction.txt').write_text(freeze)
    print('Source, archive and environment ready.')

if __name__=='__main__': setup()
