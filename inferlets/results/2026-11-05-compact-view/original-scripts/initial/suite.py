from pathlib import Path
import subprocess,time,urllib.request,json,sys,os
R=Path(__file__).parent;PY='/tmp/pie-feature-update-20261103/venv/bin/python'
a=sys.argv[1];assert a in ['control','compact'];out=R/a;out.mkdir(exist_ok=False)
if a=='compact':
 while not (R/'v2-ready').exists():time.sleep(1)
env=os.environ.copy();env.update(PIE_HOME='/tmp/pie-feature-update-20261103/pie-home',LD_LIBRARY_PATH='/tmp/pie-feature-update-20261103/cuda13-lib:'+env.get('LD_LIBRARY_PATH',''),PIE_COMPACT_VIEW='1' if a=='compact' else '0',PIE_COMPACT_MASK='0')
server=subprocess.Popen([str(R/'bin/pie'),'--config','/workspace/pie-feature-bench-20261103/pie-config.toml','serve'],env=env,stdout=open(out/'server.log','w'),stderr=subprocess.STDOUT)
try:
 for i in range(240):
  if server.poll() is not None:raise RuntimeError('server exited')
  try:
   with urllib.request.urlopen('http://127.0.0.1:18091/v1/models',timeout=1) as h:
    if h.status==200:break
  except Exception:time.sleep(1)
 else:raise RuntimeError('server not ready')
 print('ready',a,flush=True)
 def run(args,name):
  with open(out/(name+'.log'),'w') as log:subprocess.run(args,stdout=log,stderr=subprocess.STDOUT,check=True)
 run([PY,'-u',str(R/'run-mask90.py'),str(out/'mask90')],'mask90')
 print('mask90 complete',a,flush=True)
 run([PY,'-u','/workspace/pie-visible-blocks-20261105/run.py','--output',str(out/'json-only'),'--repeats','3'],'json-only')
 run(['python3','/workspace/pie-visible-blocks-20261105/analyze.py',str(out)],'analysis')
 print('S1 complete',a,flush=True)
finally:
 server.terminate()
 try:server.wait(timeout=30)
 except subprocess.TimeoutExpired:server.kill();server.wait()
