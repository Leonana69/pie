import argparse,asyncio,hashlib,json,time
from pathlib import Path
from pie_client import PieClient

def dataset_payload(directory):
    files = sorted(directory.glob('*.json'))
    assert len(files) == 10, f'Expected 10 cases, got {len(files)}'
    cases = [json.loads(p.read_text()) for p in files]
    first = cases[0]
    catalog = first['examples']['task_catalog']
    tasks = []
    for case in cases:
        assert case['prompt']['static'] == first['prompt']['static']
        assert case['examples'] == first['examples']
        selected = case['selected_example_indexes']
        assert len(set(selected)) == len(selected) and all(0 <= i < len(catalog) for i in selected)
        assert [catalog[i]['index'] for i in selected] == selected
        assert [catalog[i]['id'] for i in selected] == case['selected_example_ids']
        header = first['examples']['format'] + '\n\n------------\n# TASK EXAMPLES (selected for this task)\n\n'
        block = header + '\n\n------------\n'.join(catalog[i]['rendered'] for i in selected)
        assert block == case['examples_block'], case['case']
        assert case['prompt']['static'] + '# REFERENCED EXAMPLES\n' + block + '\n\n' + case['dynamic']['rendered'] == case['full_prompt']
        tasks.append(dict(case=case['case'], selected=selected, dynamic=case['dynamic']['rendered']))
    return dict(system=first['prompt']['static'], header='# REFERENCED EXAMPLES\n'+header,
                examples=[e['rendered'] for e in catalog], tasks=tasks), {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}

def summarize(rows):
 groups=[]
 for strategy in sorted({r['strategy'] for r in rows}):
  g=[r for r in rows if not r['warmup'] and r['strategy']==strategy]
  if not g:continue
  builds={r['repeat']:r['build_ms'] for r in g}
  groups.append(dict(strategy=strategy,plans=len(g),decode_tok_s=sum(r['decode_accounted_tokens'] for r in g)*1000/sum(r['decode_ms'] for r in g),prefill_tok_s=sum(r['prompt_tokens'] for r in g)*1000/sum(r['prefill_ms'] for r in g),mean_prefill_ms=sum(r['prefill_ms'] for r in g)/len(g),mean_build_ms=sum(builds.values())/len(builds),mean_decode_ms=sum(r['decode_ms'] for r in g)/len(g),total_tok_s_including_build=sum(r['completion_tokens'] for r in g)*1000/(sum(r['total_ms'] for r in g)+sum(builds.values())),mean_attended_tokens=sum(r['attended_prompt_tokens'] for r in g)/len(g),mean_base_tokens=sum(r['base_tokens'] for r in g)/len(g),capped=sum(r['finish_reason']=='length' for r in g)))
 return groups
async def main(a):
 payload,hashes=dataset_payload(a.dataset);a.output.mkdir(parents=True,exist_ok=False)
 (a.output/'metadata.json').write_text(json.dumps(dict(dataset_sha256=hashes,wasm_sha256=hashlib.sha256(a.wasm.read_bytes()).hexdigest(),concurrency=1,repeats=a.repeats,max_tokens=1024),indent=2))
 rows=[]
 async with PieClient(a.server) as client:
  name=await client.install_program(a.wasm,force_overwrite=True)
  async def invoke(strategy,repeat,warmup):
   started=time.perf_counter();proc=await client.launch_process(name,dict(payload,strategy=strategy,repeat=repeat,max_tokens=1024))
   value=await asyncio.wait_for(proc.result(),900)
   if isinstance(value,str):value=json.loads(value)
   (a.output/f'r{repeat}-s{strategy}-warm{warmup}.json').write_text(json.dumps(value))
   for r in value['results']:
    if warmup:r['warmup']=True
    rows.append(r)
    with (a.output/'results.jsonl').open('a') as f:f.write(json.dumps(r)+'\n')
   (a.output/'summary.json').write_text(json.dumps(summarize(rows),indent=2))
   print('repeat',repeat,'strategy',strategy,'warmup',warmup,'wall_s',round(time.perf_counter()-started,2),flush=True)
  for s in a.strategies:await invoke(s,0,True)
  for repeat in range(a.repeats):
   order=a.strategies[repeat:]+a.strategies[:repeat]
   for s in order:await invoke(s,repeat,False)
 print(json.dumps(summarize(rows),indent=2),flush=True)
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--dataset',type=Path,required=True);ap.add_argument('--wasm',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--server',default='ws://127.0.0.1:18091');ap.add_argument('--repeats',type=int,default=3);ap.add_argument('--strategies',type=int,nargs='+',default=[1,2,3,4,5,6]);asyncio.run(main(ap.parse_args()))
