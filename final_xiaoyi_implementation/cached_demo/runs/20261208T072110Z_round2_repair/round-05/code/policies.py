"""Experiment6 bounded recovery on fixed original UnquotedIsolate B."""
from pathlib import Path
import importlib.util
P=Path(__file__).resolve().parents[4];PA=P/'runs/20261208T072110Z_round2_repair/round-04/code/policies.py';sp=importlib.util.spec_from_file_location('experiment5_pure',PA);parent=importlib.util.module_from_spec(sp);sp.loader.exec_module(parent);base=parent.base
METHODS=['direct_vote_completion','quoted_pair_completion','multi_document_completion','unanimous_completion','plain_completion','faithful_completion','empty_recovery','quoted_exchange','presence_exchange','draft_recovery'];CONTROLS=['unquoted_isolate','literal_consensus','agreed_projection','memory_copy'];ALL=METHODS+CONTROLS;MATCHED={m:'unquoted_isolate' for m in METHODS}
def prepare(row):return parent.prepare(row)
def select(method,row):
 if method not in ALL:raise ValueError('Unknownmethod')
 if method in CONTROLS:return parent.select(method,row)
 if row['graph'].get('status')=='error':return parent.select('memory_copy',row)
 ctx,B,res=prepare(row);nodes=ctx['nodes'];ids=ctx['ids'];qual=ctx['qual'];votes=ctx['votes'];drafts=ctx['drafts'];ps=drafts['plain_1024'];fs=drafts['faithfulrag_adaptation'];cs=drafts['cards'];adj=ctx['adjacent'];U=ctx['utility'];tie=ctx['tie'];slots=ctx['slots'];docs={parent.doc_key(d['text']) for d in row['documents'] if parent.doc_key(d['text'])};D={i:sum(parent.surface_presence(ctx['lookup'][i],text) for text in docs) for i in ids};work=len(ctx['subsets'])+res['trace'].get('subsets',0);extra={}
 def same_slot(a,b):
  x,y=slots(nodes[a]),slots(nodes[b]);return x==y and bool(x[0]) and bool(x[1])
 def add(eligible):
  nonlocal work
  eligible=[i for i in ids if i in eligible and i not in B and not any(adj(i,b) for b in B)];choices=[]
  for mask in range(1<<len(eligible)):
   t=frozenset(i for k,i in enumerate(eligible) if mask&(1<<k));work+=1
   if not ctx['conflict'](t):choices.append(t)
  scores={t:(len(t),U(B|t)) for t in choices};top=max(scores.values());chosen=min((t for t in choices if scores[t]==top),key=lambda t:tie(B|t));extra['eligible_additions']=eligible;return B|chosen
 if method=='direct_vote_completion':chosen=add({i for i in ids if qual(i) and votes[i]>=1})
 elif method=='quoted_pair_completion':chosen=add({i for i in ids if nodes[i]['quote_valid'] and i in ps&fs})
 elif method=='multi_document_completion':chosen=add({i for i in ids if nodes[i]['scope']=='fit' and D[i]>=2})
 elif method=='unanimous_completion':chosen=add({i for i in ids if votes[i]==3})
 elif method=='plain_completion':chosen=add({i for i in ids if qual(i) and i in ps})
 elif method=='faithful_completion':chosen=add({i for i in ids if qual(i) and i in fs})
 elif method=='empty_recovery':chosen=B if B else add({i for i in ids if nodes[i]['quote_valid'] and nodes[i]['scope']=='fit' and votes[i]>=1})
 elif method in ['quoted_exchange','presence_exchange']:
  chosen=set(B);swaps=[]
  eligible=[i for i in ids if i not in B and ((nodes[i]['quote_valid'] and nodes[i]['scope']=='fit' and votes[i]>=2) if method=='quoted_exchange' else (qual(i) and D[i]>=2))];eligible.sort(key=lambda i:(tuple(-v for v in ctx['quality'][i]),base.norm(ctx['lookup'][i]),i))
  for i in eligible:
   neighbors=[b for b in chosen if adj(i,b)]
   if len(neighbors)!=1 or neighbors[0] not in B:continue
   old=neighbors[0];eligible_neighbor=(nodes[old]['support']!='direct' and ctx['dominance'](i,old)) if method=='quoted_exchange' else (D[old]==0 and same_slot(i,old))
   if eligible_neighbor:chosen.remove(old);chosen.add(i);swaps.append({'from':old,'to':i})
  extra['swaps']=swaps
 elif method=='draft_recovery':
  options={B}
  for ds in [ps,fs,cs]:
   if not ds>B:continue
   adds=ds-B
   if all(nodes[i]['quote_valid'] and nodes[i]['scope']=='fit' for i in adds) and not ctx['conflict'](adds) and not any(adj(i,b) for i in adds for b in B):options.add(ds)
  scores={ds:(len(ds-B),U(ds)) for ds in options};top=max(scores.values());chosen=min((ds for ds in options if scores[ds]==top),key=tie);extra['whole_draft_recovery']=True
 else:raise ValueError('Unimplementedmethod')
 answer=ctx['render'](chosen);base.validate_output_provenance(ctx,chosen,answer);adds=set(chosen)-B;deletes=B-set(chosen)
 return {'status':'answered' if answer else 'abstain','accepted_answers':answer,'trace':{'fallback':False,'graph_unavailable':False,'selected_ids':[i for i in ids if i in chosen],'B_ids':sorted(B),'anchor_canonical_ids':sorted(ctx['anchor']),'canonical_ids':ids,'alias_mapping':ctx['mapping'],'subsets':work,'nominal_utility':str(U(chosen)),'remaining_contradictions':sum({e['a'],e['b']}<=set(chosen) for e in ctx['contradictions']()),'addition_ids':sorted(adds),'deletion_ids':sorted(deletes),'addition_count':len(adds),'deletion_count':len(deletes),'swap_count':len(extra.get('swaps',[])),'presence_distinct_normalized_docs':D,**extra}}
