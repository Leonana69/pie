#!/usr/bin/env python3
"""Run six document-cache cases using the PIE 0.6 Python client."""
import argparse, asyncio, hashlib, json, time
from pathlib import Path
from pie_client import PieClient
from eval import summarize

async def invoke(client,name,payload,timeout):
    process=await client.launch_process(name,payload)
    try:
        value=await asyncio.wait_for(process.result(),timeout)
        return json.loads(value) if isinstance(value,str) else value
    except BaseException:
        try: await process.terminate()
        except Exception: pass
        raise

async def run(args):
    rounds=json.loads(args.rounds_json.read_text())
    if args.limit:rounds=rounds[:args.limit]
    args.output.mkdir(parents=True,exist_ok=False)
    metadata=dict(vars(args),dataset_sha256=hashlib.sha256(args.rounds_json.read_bytes()).hexdigest(),
        wasm_sha256=hashlib.sha256(args.wasm.read_bytes()).hexdigest(),
        timing='Register once per round, shared over its asks. TTFT begins at query prefill and includes its first prediction. Decode excludes first token, includes EOS. Wall throughput includes registration and invocation.',
        concurrency_unit='Independent round (base cache plus sequential asks). Final wave may be smaller.',
        physical_page_drop=False,recurrent_history_erased=False)
    (args.output/'metadata.json').write_text(json.dumps(metadata,default=str,indent=2)+'\n')
    rows=[];waves=[]
    async with PieClient(args.server) as client:
        name=await client.install_program(args.wasm,force_overwrite=True)
        async def wave(batch,c,case,repeat,warmup):
            start=time.perf_counter()
            async def one(rd):
                payload=dict(case=case,round=rd,max_tokens=args.max_tokens,disable_thinking=True,prefill_chunk_size=args.prefill_chunk_size)
                value=await invoke(client,name,payload,args.timeout)
                (args.output/f'c{c}-case{case}-r{repeat}-round{rd["round_id"]}-warm{int(warmup)}.json').write_text(json.dumps(value)+'\n')
                for result in value['results']:
                    row=dict(result,concurrency=c,repeat=repeat,warmup=warmup,mask_scope=value['mask_scope'],
                        recurrent_history_erased=value['recurrent_history_erased'],mask_control=value['mask_control'])
                    rows.append(row)
                    with (args.output/'results.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
            await asyncio.gather(*(one(rd) for rd in batch))
            w=dict(concurrency=c,case=case,repeat=repeat,warmup=warmup,rounds=len(batch),wall_s=time.perf_counter()-start)
            waves.append(w)
            with (args.output/'waves.jsonl').open('a') as f:f.write(json.dumps(w)+'\n')
            print(json.dumps(w),flush=True)
        # Warm each case/round shape without retaining its timings.
        for rd in rounds:
            for case in args.cases:await wave([rd],1,case,-2,True)
        for c in args.concurrency:
            for case in args.cases:await wave(rounds[:c],c,case,-1,True)
            for repeat in range(args.repeats):
                ordered=rounds[repeat:]+rounds[:repeat]
                for offset in range(0,len(ordered),c):
                    cases=args.cases[repeat%len(args.cases):]+args.cases[:repeat%len(args.cases)]
                    if offset//c%2:cases=list(reversed(cases))
                    for case in cases:await wave(ordered[offset:offset+c],c,case,repeat,False)
                (args.output/'summary.json').write_text(json.dumps(summarize(rows,waves),indent=2)+'\n')
        print(json.dumps(summarize(rows,waves),indent=2),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--rounds-json',type=Path,default=Path(__file__).with_name('rounds.json'))
    ap.add_argument('--wasm',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--server',default='ws://127.0.0.1:18091')
    ap.add_argument('--repeats',type=int,default=3)
    ap.add_argument('--concurrency',type=int,nargs='+',default=[1])
    ap.add_argument('--cases',type=int,nargs='+',default=[1,2,3,4,5,6])
    ap.add_argument('--max-tokens',type=int,default=64)
    ap.add_argument('--prefill-chunk-size',type=int,default=512)
    ap.add_argument('--timeout',type=float,default=900)
    ap.add_argument('--limit',type=int)
    args=ap.parse_args()
    if args.repeats<1 or any(c<1 for c in args.concurrency) or any(c not in range(1,7) for c in args.cases):ap.error('invalid repeats, concurrency or case')
    asyncio.run(run(args))
