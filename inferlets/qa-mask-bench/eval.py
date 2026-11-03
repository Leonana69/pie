#!/usr/bin/env python3
"""Score current mask rows; preserve unknown physical residency as unknown."""
import argparse,json,re,string
from collections import Counter
from pathlib import Path

def normalize(s):
    s=re.sub(r'\b(a|an|the)\b',' ',s.lower().strip())
    return ' '.join(s.translate(str.maketrans({c:' ' for c in string.punctuation})).split())
def f1_score(pred,gold):
    p,g=normalize(pred).split(),normalize(gold).split()
    if not p or not g:return float(p==g)
    common=sum((Counter(p)&Counter(g)).values())
    return 2*common/(len(p)+len(g))
def summarize(rows,waves):
    measured=[r for r in rows if not r.get('warmup',False)]
    groups=[]
    for c,case in sorted({(r['concurrency'],r['case']) for r in measured}):
        g=[r for r in measured if (r['concurrency'],r['case'])==(c,case)]
        w=[w for w in waves if not w['warmup'] and (w['concurrency'],w['case'])==(c,case)]
        questions=[(r[f'answer{i}'],r[f'expected{i}']) for r in g for i in [1,2]]
        # register_ms is repeated on every ask; charge each round only once.
        unique={(r['repeat'],r['round_id']):r['register_ms'] for r in g}
        groups.append(dict(concurrency=c,case=case,asks=len(g),questions=len(questions),
            em=sum(normalize(a)==normalize(b) for a,b in questions)/len(questions),
            f1=sum(f1_score(a,b) for a,b in questions)/len(questions),
            mean_register_ms=sum(unique.values())/len(unique),
            amortized_register_ms_per_ask=sum(unique.values())/len(g),
            mean_ttft_ms=sum(r['prefill_ms'] for r in g)/len(g),
            prefill_tok_s=sum(r['prompt_tokens'] for r in g)*1000/sum(r['prefill_ms'] for r in g),
            decode_tok_s_per_request=sum(r['decode_accounted_tokens'] for r in g)*1000/sum(r['decode_ms'] for r in g),
            total_output_tok_s=sum(r['completion_tokens'] for r in g)/sum(w['wall_s'] for w in w) if w else None,
            attended_tokens=sum(r['attended_tokens'] for r in g)/len(g),
            logical_tokens=sum(r['kv_logical_tokens'] for r in g)/len(g),
            kv_resident_tokens=None,capped=sum(r['finish_reason']=='length' for r in g),
            repeats=[dict(repeat=i,decode_tok_s=sum(r['decode_accounted_tokens'] for r in g if r['repeat']==i)*1000/sum(r['decode_ms'] for r in g if r['repeat']==i)) for i in sorted({r['repeat'] for r in g})]))
    return dict(groups=groups,physical_page_drop_applied=False,mask_scope='full_attention_layers',recurrent_history_erased=False)
if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('directory',type=Path);args=ap.parse_args()
    rows=[json.loads(l) for l in (args.directory/'results.jsonl').read_text().splitlines()]
    waves=[json.loads(l) for l in (args.directory/'waves.jsonl').read_text().splitlines()]
    print(json.dumps(summarize(rows,waves),indent=2))
