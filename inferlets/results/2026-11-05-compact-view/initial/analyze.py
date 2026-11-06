from pathlib import Path
import json,re,statistics,hashlib,datetime
R=Path(__file__).parent
modes=['unmasked_10k','all_visible_mask_10k','mask90_10k','short_1k'];data={};s1={}
for v in ['control','compact']:
 raw=json.load(open(R/v/'mask90/results.json'));groups={}
 for m in modes:
  g=[r for r in raw['results'] if r['mode']==m and not r['warmup']];assert len(g)==3
  assert all(r['decode_accounted_tokens']==256 and r['draft_rounds']==0 for r in g)
  groups[m]={'decode_steps_s':768000/sum(r['decode_ms'] for r in g),'ms_per_step':sum(r['decode_ms'] for r in g)/768,'prefill_ms':statistics.mean(r['prefill_ms'] for r in g),'per_repeat_steps_s':[r['decode_tokens_per_second'] for r in g],'tokens':[r['token_ids'] for r in g]}
 data[v]=groups
 p=R/v/'json-only';s1[v]={'summary':json.load(open(p/'summary.json')),'analysis':json.load(open(p/'analysis.json')),'rows':[json.loads(l) for l in open(p/'results.jsonl') if not json.loads(l)['warmup']]}
 assert len(s1[v]['rows'])==120
out={'mask90':{},'s1':{},'micro':{}}
for m in modes:
 b=data['control'][m];c=data['compact'][m]
 out['mask90'][m]={'control':{k:v for k,v in b.items() if k!='tokens'},'compact':{k:v for k,v in c.items() if k!='tokens'},'gain_pct':100*(c['decode_steps_s']/b['decode_steps_s']-1),'exact_token_sequences':sum(x==y for x,y in zip(b['tokens'],c['tokens']))}
for m in ['neither','mask_only','prior_only','both']:
 b=next(x for x in s1['control']['summary'] if x['mode']==m);c=next(x for x in s1['compact']['summary'] if x['mode']==m)
 bm={(r['case'],r['repeat']):r for r in s1['control']['rows'] if r['mode']==m};pairs=[(bm[r['case'],r['repeat']],r) for r in s1['compact']['rows'] if r['mode']==m]
 out['s1'][m]={'control':b,'compact':c,'warm_gain_pct':100*(c['request_tok_s']/b['request_tok_s']-1),'exact_tokens':sum(x['token_ids']==y['token_ids'] for x,y in pairs),'exact_json':sum(json.loads(x['text'])==json.loads(y['text']) for x,y in pairs),'scores':[next(x['semantic_pass'] for x in s1[v]['analysis']['accuracy'] if x['mode']==m) for v in ['control','compact']]}
for v in ['control','compact']:
 fn=R/('micro-final-'+v+'.log');fn=fn if fn.exists() else R/('micro-'+v+'.log')
 rows={}
 for label,rot,rep,us in re.findall(r'MICRO label=(\S+) rotating=(\w+) rep=(\d+) us=([\d.]+)',fn.read_text()):
  if rot=='true':rows.setdefault(label,[]).append(float(us))
 out['micro'][v]={k:{'mean_us':statistics.mean(val),'repeats_us':val} for k,val in rows.items()}
(R/'comparison.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
