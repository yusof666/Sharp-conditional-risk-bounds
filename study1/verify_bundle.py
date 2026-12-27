"""Verify archived hashes and execute numerical cross-checks."""
import hashlib,json,subprocess,sys
from pathlib import Path
if not __debug__:
    raise RuntimeError('Enable assertions')
root=Path(__file__).resolve().parent
manifest=json.loads((root/'manifest.json').read_bytes())
def check():
    for k,v in manifest.items():
        assert hashlib.sha256((root/k).read_bytes()).hexdigest()==v,k
def run(*cmd):
    subprocess.run([sys.executable,'-B','-X','utf8',*cmd],cwd=root,check=True)
check()
if '--brute' in sys.argv:
    run('check/brute.py')
    check()
run('protocol.py')
run('check/verify_vertices.py','--self-test')
run('check/verify_vertices.py')
run('check/verify_fresh.py','--run')
if '--full' in sys.argv:
    for script in ('study.py','endpoints.py','calibrate.py','large.py','stream.py',
                   'shift.py','check/contrast.py','audit.py','figure.py','pilot.py'):
        run(script)
    expected=json.loads((root/'expected.json').read_bytes())
    for k,v in expected.items():
        assert hashlib.sha256((root/k).read_bytes()).hexdigest()==v,k
check()
print('Input hashes and numerical replay passed.')
