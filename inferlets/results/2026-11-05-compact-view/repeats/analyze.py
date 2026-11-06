from pathlib import Path
import json,re,statistics
R=Path(__file__).parent
out=[]
for n in (1,2):
 p=R/f'round-{n}';data={}
 for variant in ('control','compact'):
  root=p/variant
  raw=json.loads((root/'mask90/results.json').read_text())['results']
  fixed={}
  for mode in sorted({x['mode'] for x in raw}):
   rows=[x for x in raw if not x['warmup'] and x['mode']==mode]
   assert len(rows)==3 and all(x['decode_accounted_tokens']==256 for x in rows)
   fixed[mode]={'steps_s':768000/sum(x['decode_ms'] for x in rows),'prefill_ms':statistics.mean(x['prefill_ms'] for x in rows),'repeats':[x['decode_tokens_per_second'] for x in rows]}
  rows=[json.loads(s) for s in (root/'json-only/results.jsonl').read_text().splitlines() if not json.loads(s)['warmup']]
  sums=json.loads((root/'json-only/summary.json').read_text());acc=json.loads((root/'json-only/accuracy-summary.json').read_text())
  s1={}
  for m in ('neither','mask_only'):
   g=[x for x in rows if x['mode']==m];assert len(g)==30
   s1[m]={**next(x for x in sums if x['mode']==m),'rubric_pass':next(x['semantic_pass'] for x in acc if x['mode']==m),'per_repeat_decode_tok_s':[sum(x['decode_accounted_tokens'] for x in g if x['repeat']==i)*1000/sum(x['decode_ms'] for x in g if x['repeat']==i) for i in range(3)]}
  micro={}
  for label,rot,rep,us in re.findall(r'MICRO label=(\S+) rotating=(\w+) rep=(\d+) us=([\d.]+)',(p/f'micro-{variant}.log').read_text()):
   if rot=='true':micro.setdefault(label,[]).append(float(us))
  data[variant]={'fixed':fixed,'s1':s1,'micro_us':{k:statistics.mean(v) for k,v in micro.items()},'micro_repeats_us':micro}
 b=data['control'];c=data['compact']
 gain=lambda x,y:100*(y/x-1)
 fg={m:gain(b['fixed'][m]['steps_s'],c['fixed'][m]['steps_s']) for m in b['fixed']}
 norm=100*((1+fg['mask90_10k']/100)/(1+fg['unmasked_10k']/100)-1)
 s1g={m:{'decode_gain_pct':gain(b['s1'][m]['decode_tok_s'],c['s1'][m]['decode_tok_s']),'prefill_gain_pct':gain(b['s1'][m]['prefill_tok_s'],c['s1'][m]['prefill_tok_s']),'request_gain_pct':gain(b['s1'][m]['request_tok_s'],c['s1'][m]['request_tok_s'])} for m in b['s1']}
 br=[json.loads(s) for s in (p/'control/json-only/results.jsonl').read_text().splitlines() if not json.loads(s)['warmup']]
 cr=[json.loads(s) for s in (p/'compact/json-only/results.jsonl').read_text().splitlines() if not json.loads(s)['warmup']]
 bm={(x['mode'],x['case'],x['repeat']):x for x in br}
 exact={m:sum(x['token_ids']==bm[x['mode'],x['case'],x['repeat']]['token_ids'] for x in cr if x['mode']==m) for m in b['s1']}
 out.append({'round':n,'data':data,'fixed_gain_pct':fg,'fixed_normalized_gain_pct':norm,'s1_gain_pct':s1g,'s1_exact_tokens':exact,'micro_mask_latency_reduction_pct':100*(1-c['micro_us']['mask90_10k']/b['micro_us']['mask90_10k']),'micro_gap_to_short_pct':gain(c['micro_us']['compact_1k'],c['micro_us']['mask90_10k'])})
(R/'comparison.json').write_text(json.dumps(out,indent=2))
for d in out:
 print('ROUND',d['round'])
 for k in ['fixed_gain_pct','fixed_normalized_gain_pct','s1_gain_pct','s1_exact_tokens','micro_mask_latency_reduction_pct','micro_gap_to_short_pct']:print(k,d[k])
 for v in ('control','compact'):
  x=d['data'][v];print(v,'fixed',x['fixed']['mask90_10k'],'S1',x['s1']['mask_only']['prefill_tok_s'],x['s1']['mask_only']['decode_tok_s'],'micro',x['micro_us'])
