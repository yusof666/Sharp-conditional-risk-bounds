from pathlib import Path
import sys,json,hashlib,subprocess
root=Path(__file__).resolve().parent
data=root/'ijar02'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def check():
    for k,h in json.loads((root/'manifest.json').read_bytes()).items():
        assert sha(root/k)==h,k
def run(*args,cwd=data):
    subprocess.run([sys.executable,'-B','-X','utf8',*args],check=True,cwd=cwd)
if not __debug__:raise RuntimeError('Enable assertions')
check()
run('baseline/verify.py')
run('baseline/deterministic.py')
run('baseline/envelope_check.py')
run('related/check.py','--verify')
run('check_split.py')
run('corpora/verify.py','--run')
run('audit_extra.py')
run('retrieval/replay.py')
run('retrieval/stress.py')
run('compare.py')
run('value.py')
if (data/'chart.py').exists():run('chart.py')
for k,h in json.loads((root/'expected.json').read_bytes()).items():
    assert sha(data/'results'/k)==h,k
check()
print('All certificates, transfer checks, study counts and table digests verified.')
