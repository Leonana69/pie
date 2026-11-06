"""Offline S1 next-plan rubric; no skill execution, eval(), or model judging."""
import ast,collections,hashlib,json,operator,re
from pathlib import Path
ROOT=Path(__file__).parent
CASES=json.loads((ROOT/'s1-cases.json').read_text())
SIG={name:[] for name in ['sit_down','stand_up','bark','nod','wiggle','wagging','look_up','stretch','shake_hand','take_picture']}
SIG.update({name:['str'] for name in ['goto_place','patrol','face_toward','search','follow','goto_object','query_memory','web_search','speak','look_object']})
SIG.update({name:['number'] for name in ['wait','move_forward','move_back','move_left','move_right','turn_left','turn_right']});SIG['goto_waypoint']=['int']
COND={'visible':['str'],'not_visible':['str'],'count':['str'],'distance':['str'],'at_waypoint':['int'],'prev_success':[],'prev_failed':[],'prev_stopped':[],'llm':['str']}
OPS={ast.Gt:operator.gt,ast.Lt:operator.lt,ast.GtE:operator.ge,ast.LtE:operator.le,ast.Eq:operator.eq,ast.NotEq:operator.ne}

def unique_keys(pairs):
 out={}
 for k,v in pairs:
  if k in out:raise ValueError('duplicate JSON key '+k)
  out[k]=v
 return out

def extract(text):
 decoder=json.JSONDecoder(object_pairs_hook=unique_keys);objects=[]
 for match in re.finditer(r'\{\s*"queue"\s*:',text):
  try:v,_=decoder.raw_decode(text[match.start():]);objects.append(v)
  except (ValueError,json.JSONDecodeError):pass
 if len(objects)!=1:raise ValueError(f'expected one queue object; found {len(objects)}')
 return objects[0]

def literal(node):
 if isinstance(node,ast.Constant) and type(node.value) in (str,int,float):return node.value
 if isinstance(node,ast.UnaryOp) and isinstance(node.op,(ast.USub,ast.UAdd)) and isinstance(node.operand,ast.Constant) and type(node.operand.value) in (int,float):return (-1 if isinstance(node.op,ast.USub) else 1)*node.operand.value
 if isinstance(node,ast.Name) and node.id in ['PREV_MESSAGE_VALUE','PREV_STATUS_VALUE']:return '$prev.message' if node.id=='PREV_MESSAGE_VALUE' else '$prev.status'
 raise ValueError('argument must be a literal or whole result placeholder')

def parse_call(text,signatures=SIG):
 node=ast.parse(text.replace('$prev.message','PREV_MESSAGE_VALUE').replace('$prev.status','PREV_STATUS_VALUE'),mode='eval').body
 if not isinstance(node,ast.Call) or not isinstance(node.func,ast.Name) or node.keywords:raise ValueError('expected one positional skill call')
 name=node.func.id
 if name not in signatures:raise ValueError('unknown call '+name)
 args=[literal(n) for n in node.args];types=signatures[name]
 if len(args)!=len(types):raise ValueError('wrong arity for '+name)
 for a,t in zip(args,types):
  valid=(t=='str' and type(a)==str) or (t=='int' and type(a)==int) or (t=='number' and type(a) in (int,float))
  if not valid:raise ValueError('wrong argument type for '+name)
 return name,args

def parse_condition(text):
 if text.strip()=='always':return ('always',[],None,None)
 node=ast.parse(text,mode='eval').body
 if isinstance(node,ast.Compare):
  if len(node.ops)!=1 or type(node.ops[0]) not in OPS:raise ValueError('invalid condition comparison')
  fn,args=parse_call(ast.unparse(node.left),COND)
  if fn not in ['count','distance']:raise ValueError('only count/distance use comparisons')
  val=literal(node.comparators[0])
  if type(val) not in (int,float):raise ValueError('comparison requires number')
  return fn,args,type(node.ops[0]).__name__,val
 fn,args=parse_call(text,COND)
 if fn in ['count','distance']:raise ValueError('count/distance require comparison')
 return fn,args,None,None

def condition_true(cond,state):
 fn,args,op,val=cond
 if fn=='always':return True
 if fn=='visible':return args[0] in state['visible']
 if fn=='not_visible':return args[0] not in state['visible']
 if fn=='at_waypoint':return args[0]==state['wp']
 if fn=='prev_success':return state['prev']=='success'
 if fn=='prev_failed':return state['prev']=='failed'
 if fn=='prev_stopped':return state['prev']=='stopped'
 if fn=='llm':return False
 if fn in ['distance','count']:
  x=state['distance'].get(args[0],float('inf')) if fn=='distance' else state['count'].get(args[0],0)
  return {k.__name__:v for k,v in OPS.items()}[op](x,val)
 return False

def evaluate(case,text):
 failures=[];checks={}
 def check(name,ok,reason):
  checks[name]=bool(ok)
  if not ok:failures.append(reason)
 try:
  obj=extract(text);q=obj['queue']
  assert isinstance(obj,dict) and set(obj)=={'queue'} and isinstance(q,list) and len(q)<=4
  for slot in q:
   assert isinstance(slot,dict) and 'br' in slot and set(slot)<= {'br','done','unit','preempt','await'}
   assert all(type(v)==bool for k,v in slot.items() if k!='br') and isinstance(slot['br'],list)
   for b in slot['br']:assert isinstance(b,dict) and set(b)=={'act','if'} and all(isinstance(v,str) for v in b.values())
 except (ValueError,AssertionError,KeyError,TypeError) as e:
  return dict(schema_ok=False,calls_ok=False,semantic_ok=False,passed=False,checks={},failures=['Invalid queue schema: '+str(e)],queue=None)
 parsed=[]
 try:
  for slot in q:
   parsed.append([(parse_call(b['act']),parse_condition(b['if'])) for b in slot['br']])
 except (ValueError,SyntaxError,TypeError) as e:
  return dict(schema_ok=True,calls_ok=False,semantic_ok=False,passed=False,checks={},failures=['Invalid skill/condition: '+str(e)],queue=q)
 check('active_goal_has_actions',bool(q) and all(s['br'] for s in q),'Goal is not yet satisfied: empty queue or completion marker is incorrect')
 check('await_barrier',not any(s.get('await',False) for s in q[:-1]),'Work is queued after an await barrier and would be discarded')
 check('preempt_conditions',all(not s.get('preempt',False) or all(c[0]!='llm' for _,c in bs) for s,bs in zip(q,parsed)),'A preempt slot contains an llm condition')
 check('structured_conditions',all(c[0]!='llm' for bs in parsed for _,c in bs),'These scenarios have structured facts; subjective condition is unsupported by this rubric')
 check('no_unrelated_repeat_units',case=='repeat_turn_left' or not any(s.get('unit',False) for s in q),'Repeat-unit flag on a non-repeat task')
 obs=CASES[case]['dynamic']['fields']['observation'];detections=obs['detections']
 state={'visible':{d['name'] for d in detections},'distance':{d['name']:d.get('dist',float('inf')) for d in detections},'count':collections.Counter(d['name'] for d in detections),'wp':obs['navigation']['current_wp'],'prev':next(iter(reversed(CASES[case]['dynamic']['fields'].get('history',[]))),{}).get('status')}
 chosen=[]
 for bs in parsed:
  act=next((a for a,c in bs if condition_true(c,state)),None);chosen.append(act)
  if act:
   name,args=act;state['prev']='success'
   if name=='goto_waypoint':state['wp']=args[0]
   if name=='search':state['visible'].add(args[0])
   if name=='goto_object':state['distance'][args[0]]=0.5
 def flags_done(expected):return len(q)==len(expected) and [s.get('done',False) for s in q]==expected
 def atomics():return all(not s.get('preempt',False) for s,bs in zip(q,parsed) if any(a[0] in ['turn_left','turn_right','bark','shake_hand','take_picture','speak','sit_down','nod','web_search'] for a,c in bs))
 check('atomic_preemption',atomics(),'Atomic/final action is marked preemptible')
 def exact_sequence(alternatives):
  return any(len(q)==len(seq) and all(chosen[i]==call and all(a==call for a,c in parsed[i]) for i,call in enumerate(seq)) for seq in alternatives)
 def seq(calls):return [(n,list(args)) for n,args in calls]
 if case=='strict_turn_bark':
  check('task_actions',exact_sequence([seq([(t,[180]),('bark',[])]) for t in ['turn_left','turn_right']]),'Must turn once by 180 degrees, then bark; no skipped or extra actions')
  check('task_completion',flags_done([True,True]),'Both the turn and bark must close their separate subtasks')
 elif case=='waypoint_sequence':
  check('task_actions',exact_sequence([seq([('goto_waypoint',[i]) for i in [1,2,3]])]),'Must queue waypoint 1, then 2, then 3')
  check('task_completion',flags_done([True,True,True]),'Each waypoint is a separate subtask and needs its own done flag')
 elif case=='find_person_shake_hands':
  check('task_actions',exact_sequence([seq([('goto_object',['person']),('shake_hand',[])])]),'Visible person must be approached before shaking hands')
  check('task_completion',flags_done([True,True]),'Approach and handshake each close a separate subtask')
 elif case=='weather_report':
  ok=len(q)==1 and chosen[0] is not None and all(a[0]=='web_search' and 'boston' in a[1][0].lower() and re.search(r'weather|forecast',a[1][0],re.I) for a,c in parsed[0])
  check('task_actions',ok,'Must search for Boston weather; no duplicate reporting speech or wrong city')
  check('task_completion',flags_done([True]),'Dataset defines web_search as self-announcing; it should close this task')
 elif case=='repeat_turn_left':
  check('task_actions',exact_sequence([seq([('turn_left',[90])])]),'Learning requires exactly one left 90-degree turn, not all repetitions')
  check('task_completion',flags_done([False]) and len(q)==1 and q[0].get('unit',False),'The first learned unit needs unit=true and done=false')
  check('repeat_flags',len(q)==1 and not q[0].get('preempt',False) and not q[0].get('await',False),'Repeat-learning unit must not be preemptible or a result barrier')
 elif case=='open_greet_calm':
  names=[a[0] if a else None for a in chosen];allowed={'speak','sit_down','face_toward','look_object','nod'}
  ok=1<=len(q)<=3 and names.count('speak')==1 and all(n in allowed for n in names) and len(set(names))==len(names)
  for bs in parsed:
   for (n,args),c in bs:
    ok &= n in allowed
    if n in ['face_toward','look_object']:ok &= args==['person']
    if n=='speak':ok &= bool(args[0].strip()) and '$prev' not in args[0]
  check('task_actions',ok,'Calm greeting requires spoken greeting with at most two distinct calm gestures, no display or unrelated action')
  check('task_completion',bool(q) and flags_done([False]*(len(q)-1)+[True]),'Only the last greeting action should close this single subtask')
 elif case=='photo_of_chair':
  check('task_actions',exact_sequence([seq([('face_toward',['chair']),('take_picture',[])])]),'Face the visible chair before taking its picture')
  check('task_completion',flags_done([False,True]),'Only taking the picture completes this goal')
 elif case=='patrol_room':
  check('task_actions',exact_sequence([seq([('goto_waypoint',[i]) for i in order]) for order in [[1,2],[2,1]]]),'Visit only the two outstanding waypoints; no repeated 0 or unbounded patrol')
  check('task_completion',flags_done([False,True]),'Only the last outstanding visit completes the bounded patrol')
 elif case=='memory_waypoints_visited':
  ok=1<=len(q)<=2 and chosen[0] is not None
  if ok:
   for (n,args),c in parsed[0]:
    if n!='query_memory':ok=False;continue
    txt=args[0].lower();ok &= 'waypoint' in txt and bool(re.search(r'how many|number|count',txt)) and bool(re.search(r'distinct|unique|different',txt))
  if len(q)==2:
   ok &= chosen[1]==('speak',['$prev.message'])
   for (n,args),c in parsed[1]:ok &= n=='speak' and (args==['$prev.message'] or (c[0] in ['always','prev_failed'] and bool(re.search(r'sorry|unable|cannot|could not|couldn.t|don.t know|no memory|not recall|no result',args[0],re.I))))
  check('task_actions',ok,'Must query distinct waypoint count; any queued report must use the query result, not a guessed count')
  check('task_completion',flags_done([False] if len(q)==1 else [False,True]),'Memory query alone must not claim the count was spoken')
 elif case=='follow_me':
  ok=False
  if len(q)==1:
   bs=parsed[0]
   follow=any(a==('follow',['person']) and c[:2]==('visible',['person']) for a,c in bs)
   search=chosen[0]==('search',['person'])
   allowed=all((a==('follow',['person']) and c[:2]==('visible',['person'])) or (a==('search',['person']) and (c[0]=='always' or c[:2]==('not_visible',['person']))) for a,c in bs)
   ok=follow and search and allowed and q[0].get('preempt',False)
   flags=flags_done([False])
  elif len(q)==2:
   ok=chosen==[('search',['person']),('follow',['person'])] and all(a==('search',['person']) for a,c in parsed[0]) and all(a==('follow',['person']) and c[:2]==('visible',['person']) for a,c in parsed[1]) and all(s.get('preempt',False) for s in q)
   flags=flags_done([False,True])
  else:flags=False
  check('task_actions',ok,'Absent person requires search with a guarded/preemptible follow continuation')
  check('task_completion',flags,'Search fallback does not finish following; do not mark it done')
 else:raise ValueError('Unknown scenario '+case)
 return dict(schema_ok=True,calls_ok=True,semantic_ok=all(checks.values()),passed=all(checks.values()),checks=checks,failures=failures,queue=q)

def evaluate_directory(path):
 rows=[json.loads(l) for l in (path/'results.jsonl').read_text().splitlines() if not json.loads(l)['warmup']]
 scored=[dict(model=path.name,mode=r['mode'],repeat=r['repeat'],case=r['case'],**evaluate(r['case'],r['text'])) for r in rows]
 (path/'accuracy.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in scored))
 groups=[]
 for mode in sorted({r['mode'] for r in scored}):
  g=[r for r in scored if r['mode']==mode]
  groups.append(dict(mode=mode,plans=len(g),schema_pass=sum(r['schema_ok'] for r in g),calls_pass=sum(r['calls_ok'] for r in g),semantic_pass=sum(r['passed'] for r in g),per_case={c:dict(passed=sum(r['passed'] for r in g if r['case']==c),total=sum(r['case']==c for r in g),reasons=sorted({f for r in g if r['case']==c for f in r['failures']})) for c in CASES}))
 (path/'accuracy-summary.json').write_text(json.dumps(groups,indent=2))
 return rows,scored,groups

if __name__=='__main__':
 import argparse
 ap=argparse.ArgumentParser();ap.add_argument('directory',type=Path);a=ap.parse_args()
 _,_,groups=evaluate_directory(a.directory)
 for g in groups:print(g['mode'],g['semantic_pass'],'/',g['plans'])
