#!/usr/bin/env python3
"""Standard-library-only cached selector replay; no LLM calls or rescoring."""
from pathlib import Path
import argparse,json,hashlib,sys,os,time,importlib.util,socket
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parent
METHODS=['complete_routes','quote_route','memory_copy']
ENTRY='runs/20261209T045607Z_finish_rounds/round-03/code/policies.py'
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def write(path,value):path.write_text(json.dumps(value,ensure_ascii=False,sort_keys=True,indent=2)+'\n',encoding='utf-8')
def manifest():return json.loads((ROOT/'MANIFEST.json').read_text(encoding='utf-8'))
def verify(output=None):
 m=manifest();assert m['format']=='cached-selector-replay-v1'
 for relative,sha in m['files'].items():
  p=(ROOT/relative).resolve()
  if not p.is_relative_to(ROOT) or not p.is_file() or digest(p)!=sha:raise ValueError('Bundle integrity mismatch: '+relative)
 expected=json.loads((ROOT/'evaluation/expected_180.json').read_text(encoding='utf-8'))
 if len(expected)!=180 or {m:sum(r['method']==m for r in expected) for m in METHODS}!={m:60 for m in METHODS}:raise ValueError('Expected matrix mismatch')
 result={'bundle_files_verified':len(m['files']),'expected_records':180,'expected_methods':METHODS,'scoring_executed':False}
 if output is not None:
  actual=json.loads((Path(output)/'predictions_opaque.json').read_text(encoding='utf-8'))
  if actual!=expected:raise ValueError('Exact ordered status/answers/trace replay mismatch')
  fallback=[r for r in actual if r['trace'].get('fallback')]
  if len(fallback)!=3 or len({r['record_index'] for r in fallback})!=1:raise ValueError('Inherited fallback matrix mismatch')
  result.update(exact_ordered_records_status_answers_trace=True,records=180,known_graph_error_questions=1,fallback_records=3)
 print(json.dumps(result));return result

def replay(output,check_guards=False):
 out=Path(output).resolve()
 if out.exists() or out.is_relative_to(ROOT):raise ValueError('Require a fresh output directory outside the immutable bundle')
 out.mkdir(parents=True)
 m=manifest();runtime=m['runtime_files'];allowed={ROOT/'MANIFEST.json',ROOT/'run.py',ROOT/'generation/Generation_View.json'}|{ROOT/p for p in runtime};stdroots={Path(sys.base_prefix).resolve(),Path('/usr/lib').resolve(),Path('/usr/local/lib').resolve()}
 def guard(event,args):
  if event.startswith('socket.') or event in ['subprocess.Popen','os.system']:raise PermissionError('Generation network/process access denied')
  if event=='open':
   path,mode,flags=args
   if isinstance(path,int):return
   p=Path(os.fsdecode(path)).resolve();writing=(isinstance(mode,str) and any(c in mode for c in 'wax+')) or bool(flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND))
   if writing:
    if not p.is_relative_to(out):raise PermissionError('Write outside fresh output denied')
   elif not (p in allowed or p.is_relative_to(out)):
    if p.is_relative_to(ROOT) or not any(p.is_relative_to(s) for s in stdroots):raise PermissionError('Generation read outside runtime/input allowlist denied')
  if event in ['os.mkdir','os.remove','os.rmdir','os.rename','os.replace']:
   for p in (args[:2] if event in ['os.rename','os.replace'] else args[:1]):
    if isinstance(p,(str,bytes,os.PathLike)) and not Path(os.fsdecode(p)).resolve().is_relative_to(out):raise PermissionError('Mutation outside fresh output denied')
 sys.addaudithook(guard)
 if check_guards:
  checked=[]
  original_stdroots=set(stdroots);stdroots.add(ROOT)  # Expected-denial fixture: bundle root overlaps a trusted prefix.
  for path in [ROOT/'evaluation/expected_180.json',ROOT/'evaluation/Evaluation_Index.json',ROOT/'evaluation/prepared_data/evaluation.json',ROOT/'supplied_results/all15_historical_summary.csv']:
   try:path.read_text(encoding='utf-8')
   except PermissionError:checked.append(str(path.relative_to(ROOT)))
   else:raise AssertionError('Forbidden generation read admitted')
  stdroots.clear();stdroots.update(original_stdroots);checked.append('bundle prefix overlap denied before stdlib exception')
  try:socket.socket()
  except PermissionError:checked.append('socket denied before network access')
  else:raise AssertionError('Network guard absent')
  try:(ROOT/'forbidden_write.txt').write_text('forbidden')
  except PermissionError:checked.append('bundle overwrite denied')
  else:raise AssertionError('Write guard absent')
  write(out/'Guard_Checks.json',{'passed':True,'expected_denials':checked})
 for relative in runtime+['generation/Generation_View.json']:
  if digest(ROOT/relative)!=m['files'][relative]:raise ValueError('Runtime/input integrity mismatch: '+relative)
 spec=importlib.util.spec_from_file_location('cached_replay_policies',ROOT/ENTRY);policies=importlib.util.module_from_spec(spec);spec.loader.exec_module(policies)
 rows=json.loads((ROOT/'generation/Generation_View.json').read_text(encoding='utf-8'));records=[];start=time.perf_counter();cpu_start=time.process_time()
 if len(rows)!=60 or {r['record_index'] for r in rows}!=set(range(60)):raise ValueError('Frozen60 index mismatch')
 for row in rows:
  if set(row)&{'dataset','question_id','gold','labels','scores'}:raise ValueError('Evaluation metadata in generation view')
  opaque=row['record_index'];view={k:v for k,v in row.items() if k!='record_index'}
  for method in METHODS:records.append({'record_index':opaque,'method':method,**policies.select(method,view)})
 if len(records)!=180 or len({(r['record_index'],r['method']) for r in records})!=180:raise ValueError('Incomplete replay matrix')
 if any(r['status']=='error' for r in records):raise ValueError('Unexpected selector error')
 fallback=[r for r in records if r['trace'].get('fallback')]
 if len(fallback)!=3 or len({r['record_index'] for r in fallback})!=1:raise ValueError('Inherited fallback mismatch')
 write(out/'predictions_opaque.json',records);receipt={'completed':True,'records':180,'methods':METHODS,'questions':60,'fallback_records':3,'new_model_calls':0,'labels_expected_scores_read_during_replay':False,'wall_seconds':time.perf_counter()-start,'cpu_seconds':time.process_time()-cpu_start,'predictions_sha256':digest(out/'predictions_opaque.json')};write(out/'Replay_Receipt.json',receipt);print(json.dumps(receipt))
def main():
 parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='command',required=True)
 p=sub.add_parser('verify',help='Verify bundle hashes; optionally compare a completed replay to supplied expected outcomes');p.add_argument('--output')
 p=sub.add_parser('replay',help='Run the three cached selectors on frozen60, without labels or network');p.add_argument('--output',required=True);p.add_argument('--check-guards',action='store_true')
 args=parser.parse_args()
 if args.command=='verify':verify(args.output)
 else:replay(args.output,args.check_guards)
if __name__=='__main__':main()
