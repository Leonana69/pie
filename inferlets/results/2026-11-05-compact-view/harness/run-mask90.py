"""Run the frozen fixed-input benchmark against an already running PIE server."""
import argparse,asyncio,json
from pathlib import Path
from pie_client import PieClient
ROOT=Path(__file__).parent
async def main(a):
 payload=json.loads(a.inputs.read_text());payload['repeats']=a.repeats
 a.output.mkdir(parents=True,exist_ok=False)
 (a.output/'inputs.json').write_text(json.dumps(payload,indent=2))
 async with PieClient(a.url) as client:
  name=await client.install_program(a.wasm,force_overwrite=True)
  proc=await client.launch_process(name,payload)
  result=await asyncio.wait_for(proc.result(),900)
  result=json.loads(result) if isinstance(result,str) else result
  (a.output/'results.json').write_text(json.dumps(result,indent=2))
  for row in result['results']:
   print(row['mode'],row['repeat'],row['warmup'],round(row['prefill_ms'],3),round(row['decode_tokens_per_second'],3),flush=True)
if __name__=='__main__':
 ap=argparse.ArgumentParser(description=__doc__)
 ap.add_argument('--output',type=Path,required=True)
 ap.add_argument('--inputs',type=Path,default=ROOT/'mask90-inputs.json')
 ap.add_argument('--wasm',type=Path,default=ROOT.parent/'wasm/mask90.wasm')
 ap.add_argument('--url',default='ws://127.0.0.1:18091')
 ap.add_argument('--repeats',type=int,default=3)
 asyncio.run(main(ap.parse_args()))
