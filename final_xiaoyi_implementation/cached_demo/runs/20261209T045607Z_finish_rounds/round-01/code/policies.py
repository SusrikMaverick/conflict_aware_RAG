"""Experimental8v2: approved one-rule F-to-C correction, exact whole-draft routing."""
from pathlib import Path
import importlib.util,fractions,collections
P=Path(__file__).resolve().parents[4];OLD=P/'runs/20261208T072110Z_round2_repair';PA=OLD/'round-06/code/policies.py';sp=importlib.util.spec_from_file_location('experiment7_pure',PA);parent=importlib.util.module_from_spec(sp);sp.loader.exec_module(parent);base=parent.base;document=parent.document;legacy=parent.parent.parent.parent
assert Path(legacy.__file__)==OLD/'round-03/code/policies.py'
METHODS=['quote_route','scope_route','conflict_route','agreement_route','empty_route','vote_route','literal_route','quality_route','containment_route','set_agreement_route'];CONTROLS=['unquoted_isolate','agreed_projection','valid_draft_transfer','memory_copy'];ALL=METHODS+CONTROLS;MATCHED={m:'unquoted_isolate' for m in METHODS};F=fractions.Fraction
CONTROL_SOURCES={'valid_draft_transfer':str(OLD/'round-03/benchmark_outputs/scores')};CONTROL_OUTPUT_SOURCES={'valid_draft_transfer':str(OLD/'round-03/initial/predictions_opaque.json')};DIAGNOSTIC_SOURCE=str(OLD/'round-03/benchmark_outputs/scores')
def prepare(row):return parent.prepare(row)
def mean_votes(votes,s):return F(sum(votes[i] for i in s),len(s))
def worst(nodes,s):return min((int(nodes[i]['quote_valid']),base.SR[nodes[i]['support']],base.SC[nodes[i]['scope']]) for i in s) if s else (-1,-1,-1)
def select(method,row):
 if method not in ALL:raise ValueError('Unknownmethod')
 if method in CONTROLS:return legacy.select(method,row) if method=='valid_draft_transfer' else parent.select(method,row)
 if row['graph'].get('status')=='error':return parent.select('memory_copy',row)
 ctx,B,res=prepare(row);nodes=ctx['nodes'];ids=ctx['ids'];votes=ctx['votes'];ps=ctx['drafts']['plain_1024'];fs=ctx['drafts']['faithfulrag_adaptation'];cs=ctx['drafts']['cards'];docs={document.doc_key(d['text']) for d in row['documents'] if document.doc_key(d['text'])};D={i:sum(document.surface_presence(ctx['lookup'][i],text) for text in docs) for i in ids};chosen=B;source='B';trigger=False
 if method=='quote_route':
  trigger=any(not nodes[i]['quote_valid'] for i in B) and bool(fs) and all(nodes[i]['quote_valid'] and nodes[i]['scope']!='mismatch' for i in fs)
  if trigger:chosen=fs;source='F'
 elif method=='scope_route':
  trigger=any(nodes[i]['scope']=='mismatch' for i in B) and bool(fs) and all(nodes[i]['scope']!='mismatch' and nodes[i]['support']!='none' for i in fs)
  if trigger:chosen=fs;source='F'
 elif method=='conflict_route':
  trigger=ctx['conflict'](B) and bool(cs) and all(nodes[i]['quote_valid'] for i in cs) and not ctx['conflict'](cs)
  if trigger:chosen=cs;source='C'
 elif method=='agreement_route':
  trigger=bool(ps) and ps==fs and all(nodes[i]['quote_valid'] for i in ps)
  if trigger:chosen=ps;source='P=F'
 elif method=='empty_route':
  trigger=not B and bool(fs)
  if trigger:chosen=fs;source='F'
 elif method=='vote_route':
  trigger=bool(B) and all(votes[i]<=1 for i in B) and bool(fs) and mean_votes(votes,fs)>=mean_votes(votes,B)+1
  if trigger:chosen=fs;source='F'
 elif method=='literal_route':
  eligible=[(s,name) for s,name in [(ps,'P'),(fs,'F')] if s and all(D[i]>=1 for i in s)] if any(D[i]==0 for i in B) else []
  if eligible:
   scores={name:(min(D[i] for i in s),mean_votes(votes,s),-len(s)) for s,name in eligible};top=max(scores.values());best=[(s,name) for s,name in eligible if scores[name]==top]
   if len(best)==2 and best[0][0]==best[1][0]:chosen=best[0][0];source='P=F'
   else:chosen,source=min(best,key=lambda sn:(sn[1]!='F',ctx['tie'](sn[0])))
   trigger=True
 elif method=='quality_route':
  options={}
  for s,name in [(ps,'P'),(fs,'F'),(cs,'C')]:
   if s and worst(nodes,s)>worst(nodes,B):options.setdefault(s,[]).append(name)
  if options:
   scores={s:(worst(nodes,s),mean_votes(votes,s),-len(s^B)) for s in options};top=max(scores.values());chosen=min((s for s in options if scores[s]==top),key=ctx['tie']);source='+'.join(options[chosen]);trigger=True
 elif method=='containment_route':
  trigger=bool(ps) and ps<fs and all(ctx['qual'](i) for i in ps)
  if trigger:chosen=ps;source='P'
 elif method=='set_agreement_route':
  options=collections.Counter([ps,fs,cs]);eligible=[s for s,count in options.items() if count>=2 and s and all(nodes[i]['quote_valid'] for i in s)];assert len(eligible)<=1
  if eligible:chosen=eligible[0];source='+'.join(name for s,name in [(ps,'P'),(fs,'F'),(cs,'C')] if s==chosen);trigger=True
 else:raise ValueError('Unimplementedmethod')
 answer=ctx['render'](chosen);base.validate_output_provenance(ctx,chosen,answer);adds=set(chosen)-B;deletes=B-set(chosen)
 return {'status':'answered' if answer else 'abstain','accepted_answers':answer,'trace':{'fallback':False,'graph_unavailable':False,'selected_ids':[i for i in ids if i in chosen],'B_ids':sorted(B),'anchor_canonical_ids':sorted(ctx['anchor']),'canonical_ids':ids,'alias_mapping':ctx['mapping'],'subsets':len(ctx['subsets'])+res['trace'].get('subsets',0),'nominal_utility':str(ctx['utility'](chosen)),'remaining_contradictions':sum({e['a'],e['b']}<=set(chosen) for e in ctx['contradictions']()),'addition_ids':sorted(adds),'deletion_ids':sorted(deletes),'addition_count':len(adds),'deletion_count':len(deletes),'swap_count':0,'route_trigger':bool(trigger),'chosen_source':source,'whole_draft_route':True,'presence_distinct_normalized_docs':D}}
