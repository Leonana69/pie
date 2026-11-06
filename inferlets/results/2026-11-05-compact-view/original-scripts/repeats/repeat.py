from pathlib import Path
import subprocess,time,urllib.request,json,os,signal,datetime,hashlib
R=Path(__file__).parent
BASE=Path('/workspace/pie-compact-view-20261105')
PY='/tmp/pie-feature-update-20261103/venv/bin/python'
def stamp(msg):print(datetime.datetime.now(datetime.timezone.utc).isoformat(),msg,flush=True)
def wait_ready(p):
 for _ in range(240):
  if p.poll() is not None:raise RuntimeError('server exited')
  try:
   with urllib.request.urlopen('http://127.0.0.1:18091/v1/models',timeout=1) as h:
    data=json.load(h)
    if h.status==200 and data.get('data'):return data
  except Exception:pass
  time.sleep(1)
 raise RuntimeError('server startup timeout')
def stop(p):
 p.terminate()
 try:p.wait(timeout=30)
 except subprocess.TimeoutExpired:p.kill();p.wait()
def run(args,out):
 with out.open('w') as f:subprocess.run(args,stdout=f,stderr=subprocess.STDOUT,check=True)
manifest={'date':datetime.datetime.now(datetime.timezone.utc).isoformat(),'rounds':2,'orders':[['control','compact'],['compact','control']],'within_run_repeats':3,'concurrency':1,'cache_build_included':False,'binary_sha256':hashlib.sha256((BASE/'bin/pie').read_bytes()).hexdigest(),'s1_modes':['neither','mask_only']}
(R/'manifest.json').write_text(json.dumps(manifest,indent=2))
pid=82044
assert '/workspace/pie-mask64-20261103/bin/pie' in Path(f'/proc/{pid}/cmdline').read_text()
os.kill(pid,signal.SIGTERM)
for _ in range(300):
 if not Path(f'/proc/{pid}').exists():break
 time.sleep(.1)
else:raise RuntimeError('original server did not stop')
stamp('Original service stopped')
try:
 for roundnum,order in enumerate(manifest['orders'],1):
  for variant in order:
   out=R/f'round-{roundnum}'/variant;out.mkdir(parents=True,exist_ok=False)
   env=os.environ.copy();env.update(PIE_HOME='/tmp/pie-feature-update-20261103/pie-home',LD_LIBRARY_PATH='/tmp/pie-feature-update-20261103/cuda13-lib:'+env.get('LD_LIBRARY_PATH',''),PIE_COMPACT_VIEW='1' if variant=='compact' else '0',PIE_COMPACT_MASK='0')
   p=subprocess.Popen([str(BASE/'bin/pie'),'--config','/workspace/pie-feature-bench-20261103/pie-config.toml','serve'],env=env,stdout=(out/'server.log').open('w'),stderr=subprocess.STDOUT)
   try:
    wait_ready(p);stamp(f'Round {roundnum} {variant} ready')
    run(['nvidia-smi','--query-gpu=name,temperature.gpu,clocks.sm,clocks.mem,power.draw','--format=csv'],out/'gpu-start.txt')
    run([PY,'-u',str(BASE/'run-mask90.py'),str(out/'mask90')],out/'mask90.log')
    stamp(f'Round {roundnum} {variant} fixed-input benchmark complete')
    run([PY,'-u','/workspace/pie-visible-blocks-20261105/run.py','--output',str(out/'json-only'),'--repeats','3','--modes','neither','mask_only'],out/'s1.log')
    run(['python3','/workspace/pie-s1-ablation-20261104/evaluate.py',str(out/'json-only')],out/'accuracy.log')
    stamp(f'Round {roundnum} {variant} S1 complete')
   finally:stop(p)
  for variant in order:
   run(['bash',str(BASE/'micro.sh'),'1' if variant=='compact' else '0'],R/f'round-{roundnum}'/f'micro-{variant}.log')
  stamp(f'Round {roundnum} complete including attention microbenchmarks')
finally:
 p=subprocess.Popen(['bash','/workspace/pie-mask-investigation-20261104/launch-skip.sh'],stdin=subprocess.DEVNULL,stdout=(R/'restored-service.log').open('w'),stderr=subprocess.STDOUT,start_new_session=True)
 data=wait_ready(p)
 (R/'restored-service.json').write_text(json.dumps({'pid':p.pid,'status':200,'response':data},indent=2))
 stamp(f'Original service restored {p.pid}')
