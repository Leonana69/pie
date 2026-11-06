import argparse,asyncio,hashlib,importlib.util,json,time
from pathlib import Path
from pie_client import PieClient
ROOT=Path(__file__).parent
MODES={
 'neither':dict(strategy=1,shared_mask=False,speculate=False,draft_len=8),
 'mask_only':dict(strategy=5,shared_mask=True,speculate=False,draft_len=8),
 'prior_only':dict(strategy=1,shared_mask=False,speculate=True,draft_len=8),
 'both':dict(strategy=5,shared_mask=True,speculate=True,draft_len=8),
}

def summarize(rows):
 out=[]
 for mode in sorted(set(r['mode'] for r in rows)):
  rs=[r for r in rows if r['mode']==mode and not r['warmup']]
  if not rs:continue
  builds={r['repeat']:r['build_ms'] for r in rs};dec=sum(r['decode_ms'] for r in rs);total=sum(r['total_ms'] for r in rs)
  out.append(dict(mode=mode,plans=len(rs),mean_prefill_ms=sum(r['prefill_ms'] for r in rs)/len(rs),prefill_tok_s=sum(r['prompt_tokens'] for r in rs)*1000/sum(r['prefill_ms'] for r in rs),decode_tok_s=sum(r['decode_accounted_tokens'] for r in rs)*1000/dec,request_tok_s=sum(r['completion_tokens'] for r in rs)*1000/total,requests_s=len(rs)*1000/total,mean_total_ms=total/len(rs),including_build_tok_s=sum(r['completion_tokens'] for r in rs)*1000/(total+sum(builds.values())),mean_build_ms=sum(builds.values())/len(builds),output_tokens=sum(r['completion_tokens'] for r in rs),acceptance=sum(r['drafts_accepted'] for r in rs)/max(1,sum(r['drafts_proposed'] for r in rs)),tokens_per_step=sum(r['completion_tokens'] for r in rs)/sum(r['verifier_steps'] for r in rs),capped=sum(r['finish_reason']=='length' for r in rs)))
 return out
async def main(a):
 p=json.loads(a.inputs.read_text())
 hashes={'frozen_inputs_sha256':hashlib.sha256(a.inputs.read_bytes()).hexdigest()}
 if a.tasks:p['tasks']=p['tasks'][:a.tasks]
 a.output.mkdir(parents=True,exist_ok=False)
 (a.output/'inputs.json').write_text(json.dumps(p,indent=2))
 (a.output/'metadata.json').write_text(json.dumps(dict(assistant_prefix=p['assistant_prefix'],output_validation='json.loads of entire output, no prose stripped',trace_recording=False,concurrency=1,repeats=a.repeats,max_tokens=a.max_tokens,dataset_hashes=hashes,wasm_sha256=hashlib.sha256(a.wasm.read_bytes()).hexdigest(),modes={k:MODES[k] for k in a.modes},prior_source='frozen s1-inputs.json'),indent=2))
 rows=[]
 async with PieClient(a.url) as client:
  name=await client.install_program(a.wasm,force_overwrite=True)
  async def invoke(mode,rep,warm):
   start=time.perf_counter();proc=await client.launch_process(name,dict(p,**MODES[mode],repeat=rep,max_tokens=a.max_tokens))
   v=await asyncio.wait_for(proc.result(),900);v=json.loads(v) if isinstance(v,str) else v
   (a.output/f'r{rep}-{mode}-warm{warm}.json').write_text(json.dumps(v))
   for r in v['results']:
    parsed=json.loads(r['text'])
    assert isinstance(parsed,dict) and set(parsed)=={'queue'}, 'Not plan-only JSON'
    assert r['finish_reason']=='stop', 'Output did not finish normally'
    r['mode']=mode;r['warmup']|=warm;rows.append(r)
    with (a.output/'results.jsonl').open('a') as f:f.write(json.dumps(r)+'\n')
   (a.output/'summary.json').write_text(json.dumps(summarize(rows),indent=2))
   print(mode,'rep',rep,'warm',warm,'wall',round(time.perf_counter()-start,2),flush=True)
  for mode in a.modes:await invoke(mode,0,True)
  for rep in range(a.repeats):
   for mode in a.modes[rep:]+a.modes[:rep]:await invoke(mode,rep,False)
 print(json.dumps(summarize(rows),indent=2),flush=True)
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);ap.add_argument('--inputs',type=Path,default=ROOT/'s1-inputs.json');ap.add_argument('--url',default='ws://127.0.0.1:18091');ap.add_argument('--wasm',type=Path,default=ROOT.parent/'wasm/s1.wasm');ap.add_argument('--modes',nargs='+',default=list(MODES));ap.add_argument('--tasks',type=int);ap.add_argument('--max-tokens',type=int,default=1024);ap.add_argument('--repeats',type=int,default=3);asyncio.run(main(ap.parse_args()))
