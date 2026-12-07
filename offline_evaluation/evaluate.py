"""Evaluate frozen answers against complete, source-typed evidence."""
import argparse,copy,gzip,json,hashlib,time,urllib.request
from pathlib import Path
try:
 from .validation import obj,array,answer_units,validate_result
except ImportError:
 from validation import obj,array,answer_units,validate_result

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def pack(x):return json.dumps(x,ensure_ascii=False,separators=(',',':'))
def facts(row):return [{k:f[k] for k in ('id','kind','text')} for f in row['facts']]
def judgement_schema(units,ids):
 citation=obj({'fact_id':{'type':'integer','enum':ids}})
 entry=obj({'status':{'type':'string','enum':['supported','contradicted','unverifiable','nonfactual']},'citations':array(citation),'reason':{'type':'string'},'source_conflict':{'type':'boolean'},'memory_relation':{'type':'string','enum':['grounded','not_grounded','not_applicable','uncertain']}})
 return obj({'sentences':obj({str(i+1):entry for i in range(len(units))}),'addresses_question':{'type':'boolean'},'relevance_quote':{'type':'string','enum':['']+units}})
def check_judgement(row,units,result):
 refs={f['id']:f for f in row['facts']};claims=[]
 for i,unit in enumerate(units,1):
  c=result['sentences'][str(i)];status=c['status'];cit=c['citations']
  if status in ('supported','contradicted') and (not cit or c['source_conflict']):raise ValueError('Certain label lacks evidence or ignores explicit conflict')
  for ev in cit:
   if ev['fact_id'] not in refs:raise ValueError('Invalid reference ID')
   if 'quote' in ev and (not ev['quote'].strip() or ev['quote'] not in refs[ev['fact_id']]['text']):raise ValueError('Source quote is not literal')
  # Legacy metric arithmetic uses references only for established judgments.
  ids=list(dict.fromkeys(ev['fact_id'] for ev in cit)) if status in ('supported','contradicted') else []
  claims.append(dict(answer_quote=unit,status=status,reference_ids=ids))
 return dict(claims=claims,coverage=[],addresses_question=result['addresses_question'],relevance_quote=result['relevance_quote'])
class CheckedJudge:
 def __init__(self,url,tokenizer,limit):self.url=url;self.calls=[];self.tokenizer=tokenizer;self.limit=limit;self.output_tokens=4096
 def call(self,system,user,schema):
  messages=[dict(role='system',content=system),dict(role='user',content=user)]
  size=len(self.tokenizer.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,enable_thinking=False))
  if size+self.output_tokens>self.limit:raise ValueError(f'No truncation allowed: {size}+{self.output_tokens} exceeds context {self.limit}')
  # Preserve model, temperature, top_p and think setting; raise output budget explicitly.
  payload=dict(model='qwen3:8b',messages=messages,temperature=0.,top_p=.9,max_tokens=self.output_tokens,stream=False,chat_template_kwargs={'enable_thinking':False},response_format={'type':'json_schema','json_schema':{'name':'corrected_evidence','strict':True,'schema':schema}})
  call=dict(payload=payload,input_tokens=size,started=time.time());self.calls.append(call)
  try:
   request=urllib.request.Request(self.url+'/v1/chat/completions',data=pack(payload).encode(),headers={'Content-Type':'application/json'})
   with urllib.request.urlopen(request,timeout=900) as response:body=json.load(response)
   call['response']=body;choice=body['choices'][0]
   if choice['finish_reason']!='stop':raise ValueError('Incomplete JSON generation: '+str(choice['finish_reason']))
   parsed=json.loads(choice['message']['content']);import jsonschema;jsonschema.validate(parsed,schema);return parsed
  except Exception as exc:call['error']=repr(exc);raise
  finally:call['elapsed']=time.time()-call['started']
def evaluate(row,prompts,judge,cache):
 ff=facts(row);ids=[f['id'] for f in ff];units=answer_units(row['answer']);assert units
 policy=prompts['evidence_policy'];base=dict(question=row['question'],answer=row['answer'],sentences={str(i+1):u for i,u in enumerate(units)},facts=ff)
 schema=judgement_schema(units,ids)
 proposed=judge.call(policy+'\n'+prompts['judge_system'],pack(base),schema)
 # Validate but retain even a structurally invalid proposal for the verifier to correct.
 proposal_error=None
 try:check_judgement(row,units,proposed)
 except ValueError as exc:proposal_error=str(exc)
 final=judge.call(policy+'\n'+prompts['verify_system'],pack(dict(**base,proposed_judgments=proposed,structural_problem=proposal_error)),schema)
 parsed=check_judgement(row,units,final)
 selector=dict(question=row['question'],facts=ff)
 cache_key=hashlib.sha256(pack(selector).encode()).hexdigest()
 if cache_key not in cache:
  n=len(judge.calls)
  selected=judge.call(policy+'\n'+prompts['selector_system'],pack(selector),obj({'selected_ids':array({'type':'integer','enum':ids}),'reason':{'type':'string'}}))
  if len(selected['selected_ids'])!=len(set(selected['selected_ids'])):raise ValueError('Duplicate selection IDs')
  cache[cache_key]=dict(result=selected,calls=judge.calls[n:])
 selected=cache[cache_key]['result']['selected_ids']
 if selected:
  entry=obj({'status':{'type':'string','enum':['covered','not_covered']},'answer_quote':{'type':'string','enum':['']+units},'reason':{'type':'string'}})
  # Every batch retains the complete selected context; only output keys are partitioned.
  selected_facts=[f for f in ff if f['id'] in selected]
  def cover(batch):
   try:
    coverage=judge.call(policy+'\n'+prompts['coverage_system'],pack(dict(question=row['question'],answer=row['answer'],allowed_answer_quotes=units,selected_facts=selected_facts,coverage_target_ids=batch)),obj({'coverage':obj({str(i):entry for i in batch})}))
    return [dict(fact_id=int(k),**v) for k,v in coverage['coverage'].items()]
   except ValueError as exc:
    if 'Incomplete JSON generation: length' not in str(exc) or len(batch)==1:raise
    # Preserve failed calls, subdivide output only; never retry to obtain preferred labels.
    mid=len(batch)//2
    return cover(batch[:mid])+cover(batch[mid:])
  for offset in range(0,len(selected),8):parsed['coverage'].extend(cover(selected[offset:offset+8]))

 metrics=validate_result(row,selected,parsed)
 cited_ids={ev['fact_id'] for c in final['sentences'].values() for ev in c['citations']}
 evidence_records=[dict(fact_id=f['id'],source_text=f['text'],sources=f['sources'],text_origin='copied_by_program_from_frozen_manifest') for f in row['facts'] if f['id'] in cited_ids]
 return dict(**metrics,parsed=parsed,judgments=final,evidence_records=evidence_records,proposed_judgments=proposed,proposal_structure_error=proposal_error,selected_ids=selected,selector_evidence=cache[cache_key])

def signature(system,user,schema):
 return hashlib.sha256(pack([system,user,schema]).encode()).hexdigest()

def normalize(value,events):
 result=copy.deepcopy(value)
 if 'selected_ids' in result:
  old=result['selected_ids'];new=list(dict.fromkeys(old))
  if new!=old:events.append(dict(kind='duplicate_selection_ids',before=old,after=new))
  result['selected_ids']=new
 for fid,entry in result.get('coverage',{}).items():
  if entry['status']=='not_covered' and entry['answer_quote']:
   events.append(dict(kind='unused_quote_removed',fact_id=fid,quote=entry['answer_quote']))
   entry['answer_quote']=''
 if result.get('addresses_question') is False and result.get('relevance_quote'):
  events.append(dict(kind='unused_relevance_quote_removed',quote=result['relevance_quote']))
  result['relevance_quote']=''
 return result

def valid_sentence(entry):
 return entry['status'] not in ('supported','contradicted') or (bool(entry['citations']) and not entry['source_conflict'])

class RetryJudge(CheckedJudge):
 def __init__(self,url,tokenizer,limit,archived):
  super().__init__(url,tokenizer,limit);self.events=[];self.archive={}
  for c in archived:
   choice=c.get('response',{}).get('choices',[{}])[0]
   if choice.get('finish_reason')!='stop':continue
   try:value=json.loads(choice['message']['content'])
   except (ValueError,KeyError):continue
   payload=c['payload'];msg=payload['messages'];schema=payload['response_format']['json_schema']['schema']
   self.archive[signature(msg[0]['content'],msg[1]['content'],schema)]=(value,c)
 def fresh(self,system,user,schema):
  return normalize(super().call(system,user,schema),self.events)
 def call(self,system,user,schema):
  key=signature(system,user,schema);saved=self.archive.get(key)
  if saved:
   value,call=saved;reused=copy.deepcopy(call);reused['reused_from_failed_attempt']=True;self.calls.append(reused)
   result=normalize(value,self.events)
   if 'sentences' not in result or all(valid_sentence(v) for v in result['sentences'].values()):return result
  elif 'sentences' not in schema['properties']:
   return self.fresh(system,user,schema)
  else:result=None
  # Unfinished multi-sentence output is replaced by independently bounded output units.
  # Complete answer and full evidence remain in every request.
  data=json.loads(user);assembled=copy.deepcopy(result) if result else {'sentences':{}}
  for sid,entry_schema in schema['properties']['sentences']['properties'].items():
   if result and valid_sentence(result['sentences'][sid]):continue
   certain=copy.deepcopy(entry_schema);uncertain=copy.deepcopy(entry_schema)
   certain['properties']['status']['enum']=['supported','contradicted']
   certain['properties']['citations']['minItems']=1
   certain['properties']['source_conflict']={'type':'boolean','enum':[False]}
   uncertain['properties']['status']['enum']=['unverifiable','nonfactual']
   # A fact may be cited once; bounding to inventory length is not an evidence cap.
   for branch in [certain,uncertain]:branch['properties']['citations']['maxItems']=len(data['facts'])
   child=obj({'sentences':obj({sid:{'anyOf':[certain,uncertain]}})})
   payload=copy.deepcopy(data)
   payload['sentences']={sid:data['sentences'][sid]}
   if result:payload['structural_problem']='The prior label has no citation or declares an unresolved source conflict. Reassess using the original evidence and policy.'
   out=self.fresh(system,pack(payload),child)
   assembled['sentences'][sid]=out['sentences'][sid]
  if not result:
   rc_schema=obj({k:v for k,v in schema['properties'].items() if k!='sentences'})
   rc_data=copy.deepcopy(data);rc_data['output_scope']='Assess whether the COMPLETE answer addresses its question. Output the requested engagement fields only.'
   assembled.update(self.fresh(system,pack(rc_data),rc_schema))
  self.events.append(dict(kind='sentence_output_partition',original_request_sha256=key,retained_complete_answer_and_facts=True))
  return normalize(assembled,self.events)


def main():
 parser=argparse.ArgumentParser(description=__doc__)
 parser.add_argument('--manifest',type=Path,required=True)
 parser.add_argument('--prompts',type=Path,default=Path(__file__).with_name('prompts.json'))
 parser.add_argument('--out',type=Path,required=True)
 parser.add_argument('--url',default='http://127.0.0.1:8000')
 parser.add_argument('--tokenizer',required=True)
 parser.add_argument('--context',type=int,default=40960)
 parser.add_argument('--retry-from',type=Path,help='Previous output: retry only evaluation_error rows, retaining completed calls')
 parser.add_argument('--shards',type=int,default=1)
 parser.add_argument('--shard-index',type=int,default=0)
 args=parser.parse_args()
 if not 0<=args.shard_index<args.shards:parser.error('Invalid shard index/count')
 try:
  from .prepare_manifest import read_rows
 except ImportError:
  from prepare_manifest import read_rows
 rows=read_rows(args.manifest);prompts=json.loads(args.prompts.read_text())
 for key in ('evidence_policy','judge_system','verify_system','selector_system','coverage_system'):
  if not isinstance(prompts.get(key),str):parser.error('Missing prompt: '+key)
 previous={}
 if args.retry_from:
  opener=gzip.open if args.retry_from.suffix=='.gz' else open
  with opener(args.retry_from,'rt') as stream:
   for line in stream:
    row=json.loads(line)
    if row['key'] in previous:raise ValueError('Duplicate key in prior output')
    previous[row['key']]=row
  if set(previous)-{r['key'] for r in rows}:raise ValueError('Prior output contains unknown answer keys')
  for row in previous.values():
   protocol=row['protocol']
   if protocol['manifest_sha256']!=sha(args.manifest) or protocol['prompts_sha256']!=sha(args.prompts):
    raise ValueError('Retry requires unchanged manifest and prompts')
  rows=[r for r in rows if r['key'] in previous and previous[r['key']]['status']=='evaluation_error']
 rows=rows[args.shard_index::args.shards]
 from transformers import AutoTokenizer
 tokenizer=AutoTokenizer.from_pretrained(args.tokenizer,local_files_only=True)
 protocol=dict(name='typed_full_flat_batched',coverage_batch_size=8,manifest_sha256=sha(args.manifest),prompts_sha256=sha(args.prompts),code_sha256=sha(Path(__file__)),validation_sha256=sha(Path(__file__).with_name('validation.py')),model='qwen3:8b',temperature=0.,top_p=.9,enable_thinking=False,context=args.context,max_output_tokens=8192 if args.retry_from else 4096,shards=args.shards,shard_index=args.shard_index,retry=bool(args.retry_from))
 cache={};args.out.parent.mkdir(parents=True,exist_ok=True)
 with args.out.open('x') as output:
  for i,row in enumerate(rows,1):
   prior=previous.get(row['key'])
   judge=RetryJudge(args.url,tokenizer,args.context,prior['calls']) if args.retry_from else CheckedJudge(args.url,tokenizer,args.context)
   if args.retry_from:judge.output_tokens=8192
   try:result=evaluate(row,prompts,judge,cache)
   except Exception as exc:result=dict(status='evaluation_error',error=repr(exc))
   result.update(key=row['key'],answer_id=row.get('answer_id'),protocol=protocol,calls=judge.calls)
   if args.retry_from:result.update(transport_repairs=judge.events,previous_error=prior.get('error'))
   output.write(pack(result)+'\n');output.flush()
   print(f'{i}/{len(rows)} {row["key"]}: {result["status"]}',flush=True)

if __name__=='__main__':main()
