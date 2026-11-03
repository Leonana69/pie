#!/usr/bin/env python3
"""Benchmark independent retrieved prior plans with PIE's 0.6 Python client."""
import argparse, asyncio, hashlib, json, re, time
from pathlib import Path
from pie_client import PieClient

def inputs(dataset):
    cases=[]
    for p in sorted(dataset.glob('*.json')):
        d=json.loads(p.read_text())
        e=d['examples']['task_catalog'][d['selected_example_indexes'][0]]
        plans=[b.strip() for b in re.findall(r'```json\s*(.*?)```',e['rendered'],re.S) if 'queue' in json.loads(b)]
        if not plans: raise ValueError(f'No retrieved plan in {p}')
        cases.append(dict(case=d['case'],previous_plan=plans[0],previous_example_id=e['id'],
            system=d['prompt']['static'],current_request='# REFERENCED EXAMPLES\n'+d['examples_block']+'\n\n'+d['dynamic']['rendered'],
            dataset_file=p.name,dataset_sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
    if not cases: raise ValueError('Empty dataset')
    return cases

async def invoke(client,name,payload,timeout):
    proc=await client.launch_process(name,payload)
    try:
        value=await asyncio.wait_for(proc.result(),timeout)
        return json.loads(value) if isinstance(value,str) else value
    except BaseException:
        try: await proc.terminate()
        except Exception: pass
        raise

def summary(rows,waves):
    measured=[r for r in rows if not r['warmup']]
    groups=[]
    for c in sorted({r['concurrency'] for r in measured}):
        for mode in ['baseline','speculated']:
            g=[r for r in measured if r['concurrency']==c and r['mode']==mode]
            w=[w for w in waves if not w['warmup'] and w['concurrency']==c and w['mode']==mode]
            count=sum(r['decode_accounted_tokens'] for r in g)
            seconds=sum(r['decode_ms'] for r in g)/1000
            proposed=sum(r['drafts_proposed'] for r in g)
            groups.append(dict(concurrency=c,mode=mode,requests=len(g),decode_tok_s_per_request=count/seconds,
                mean_ttft_ms=sum(r['prefill_ms'] for r in g)/len(g),
                prefill_tok_s=sum(r['input_tokens'] for r in g)*1000/sum(r['prefill_ms'] for r in g),
                total_output_tok_s=sum(r['completion_tokens'] for r in g)/sum(w['wall_s'] for w in w),
                internal_total_output_tok_s=sum(r['completion_tokens'] for r in g)*1000/sum(r['total_ms'] for r in g),
                acceptance_rate=sum(r['drafts_accepted'] for r in g)/max(proposed,1),
                proposed=proposed,accepted=sum(r['drafts_accepted'] for r in g),
                cached_prompt_tokens=sum(r['cached_prompt_tokens'] for r in g),
                capped=sum(r['finish_reason']=='length' for r in g),
                repeats=[dict(repeat=i,decode_tok_s=sum(r['decode_accounted_tokens'] for r in g if r['repeat']==i)*1000/sum(r['decode_ms'] for r in g if r['repeat']==i)) for i in sorted({r['repeat'] for r in g})]))
    pairs={}
    for r in measured: pairs.setdefault((r['concurrency'],r['repeat'],r['case']),{})[r['mode']]=r['token_ids']
    complete=[(key,p) for key,p in pairs.items() if len(p)==2]
    return dict(groups=groups,paired_runs=len(complete),matching_outputs=sum(p['baseline']==p['speculated'] for _,p in complete),
        mismatches=[list(key) for key,p in complete if p['baseline']!=p['speculated']])

async def run(args):
    cases=inputs(args.dataset)
    if args.limit: cases=cases[:args.limit]
    args.output.mkdir(parents=True,exist_ok=False)
    (args.output/'inputs.json').write_text(json.dumps(cases,indent=2)+'\n')
    metadata=vars(args).copy()
    metadata.update(wasm_sha256=hashlib.sha256(args.wasm.read_bytes()).hexdigest(),
        previous_plan_source='First JSON queue in the top-ranked retrieved example, independent of generated output.',
        timing='TTFT/prefill includes target prompt through first prediction. Decode excludes first token and includes EOS if generated. Wall throughput includes full inferlet invocation.',
        warmup='Both modes on each measured case, discarded; each concurrency also gets a discarded wave.')
    (args.output/'metadata.json').write_text(json.dumps(metadata,default=str,indent=2)+'\n')
    rows=[];waves=[]
    async with PieClient(args.server) as client:
        name=await client.install_program(args.wasm,force_overwrite=True)
        async def wave(batch,c,mode,repeat,warmup):
            start=time.perf_counter()
            async def one(case):
                payload={k:case[k] for k in ['system','current_request','previous_plan']}
                payload.update(mode=mode,raw_request=True,max_tokens=args.max_tokens,prefill_chunk_size=args.prefill_chunk_size,
                    disable_thinking=True,draft_len=args.draft_len,match_tokens=args.match_tokens)
                value=await invoke(client,name,payload,args.timeout)
                row=dict(value[mode],case=case['case'],input_tokens=value['input_tokens'],previous_plan_tokens=value['previous_plan_tokens'],
                    mode=mode,repeat=repeat,concurrency=c,warmup=warmup)
                rows.append(row)
                with (args.output/'results.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
            await asyncio.gather(*(one(case) for case in batch))
            elapsed=time.perf_counter()-start
            w=dict(concurrency=c,mode=mode,repeat=repeat,warmup=warmup,requests=len(batch),wall_s=elapsed)
            waves.append(w)
            with (args.output/'waves.jsonl').open('a') as f:f.write(json.dumps(w)+'\n')
            print(json.dumps(w),flush=True)
        # Every case exercises its specific prompt and verifier shapes before timing.
        for case in cases:
            for mode in ['baseline','speculated']:await wave([case],1,mode,-1,True)
        for c in args.concurrency:
            for mode in ['baseline','speculated']:await wave(cases[:c],c,mode,-1,True)
            for repeat in range(args.repeats):
                order=cases[repeat:]+cases[:repeat]
                for offset in range(0,len(order),c):
                    modes=['baseline','speculated'] if (repeat+offset//c)%2==0 else ['speculated','baseline']
                    for mode in modes:await wave(order[offset:offset+c],c,mode,repeat,False)
                result=summary(rows,waves)
                (args.output/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
        print(json.dumps(summary(rows,waves),indent=2),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--dataset',type=Path,required=True)
    ap.add_argument('--wasm',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--server',default='ws://127.0.0.1:18091')
    ap.add_argument('--repeats',type=int,default=3)
    ap.add_argument('--concurrency',type=int,nargs='+',default=[1])
    ap.add_argument('--max-tokens',type=int,default=1024)
    ap.add_argument('--prefill-chunk-size',type=int,default=512)
    ap.add_argument('--draft-len',type=int,default=8)
    ap.add_argument('--match-tokens',type=int,default=2)
    ap.add_argument('--timeout',type=float,default=900)
    ap.add_argument('--limit',type=int)
    args=ap.parse_args()
    if args.repeats<1 or any(c<1 for c in args.concurrency):ap.error('positive repetitions and concurrency required')
    asyncio.run(run(args))
