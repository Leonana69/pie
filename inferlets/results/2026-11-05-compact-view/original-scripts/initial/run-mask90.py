import asyncio,json,hashlib,sys
from pathlib import Path
from pie_client import PieClient
R=Path(sys.argv[1]);R.mkdir(parents=True,exist_ok=False)
async def main():
 p=json.load(open('/workspace/pie-visible-blocks-20261105/qwen38/selection/json-only/inputs.json'))
 payload=dict(text=p['system']+'\n'+p['header']+'\n'+'\n'.join(p['examples']),repeats=3,decode_tokens=256)
 (R/'inputs.json').write_text(json.dumps(payload,indent=2))
 async with PieClient('ws://127.0.0.1:18091') as c:
  name=await c.install_program(Path('/workspace/pie-mask90-20261105/bench.wasm'),force_overwrite=True)
  proc=await c.launch_process(name,payload)
  v=await asyncio.wait_for(proc.result(),900)
  v=json.loads(v) if isinstance(v,str) else v
  (R/'results.json').write_text(json.dumps(v,indent=2))
  for x in v['results']:print(x['mode'],x['repeat'],x['warmup'],round(x['prefill_ms'],3),round(x['decode_tokens_per_second'],3),flush=True)
asyncio.run(main())
