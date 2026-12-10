"""Experiment4 exact selective-edit operators; no evaluator inputs."""
from pathlib import Path
import importlib.util,copy,fractions
P=Path(__file__).resolve().parents[4];PA=P/'runs/20261208T072110Z_round2_repair/round-02/code/policies.py';sp=importlib.util.spec_from_file_location('experiment3_pure',PA);parent=importlib.util.module_from_spec(sp);sp.loader.exec_module(parent);base=parent.parent
METHODS=['unquoted_isolate','scope_veto','contradicted_deficit','slot_recovery','evidence_swap','draft_medoid','agreement_extension','evidence_intersection','memory_restoration','valid_draft_transfer'];CONTROLS=['literal_consensus','literal_alias_repair','memory_copy'];ALL=METHODS+CONTROLS;MATCHED={m:'literal_consensus' for m in METHODS};F=fractions.Fraction

def prepare(row):
 view=parent.literal_view(row);ctx=base.prepare(view);result=parent.select('literal_consensus',row);B=frozenset(result['trace']['selected_ids']);return ctx,B,result

def jaccard(a,b):return F(len(a^b),len(a|b)) if a|b else F(0)

def select(method,row):
 if method not in ALL:raise ValueError('Unknownmethod')
 if method in CONTROLS:return parent.select(method,row)
 if row['graph'].get('status')=='error':return parent.select('memory_copy',row)
 ctx,B,parent_result=prepare(row);A=ctx['anchor'];ids=ctx['ids'];nodes=ctx['nodes'];qual=ctx['qual'];U=ctx['utility'];tie=ctx['tie'];adj=ctx['adjacent'];drafts=ctx['drafts'];ps=drafts['plain_1024'];fs=drafts['faithfulrag_adaptation'];cs=drafts['cards'];votes=ctx['votes'];slots=ctx['slots'];extra={};work=len(ctx['subsets'])+parent_result['trace'].get('subsets',0)
 bad=lambda i:not nodes[i]['quote_valid'] or nodes[i]['scope']=='mismatch' or nodes[i]['support']=='none'
 def same_slot(a,b):
  sa,sb=slots(nodes[a]),slots(nodes[b]);return sa==sb and bool(sa[0]) and bool(sa[1])
 def add(eligible):
  nonlocal work
  eligible=[i for i in ids if i in eligible and i not in B and not any(adj(i,b) for b in B)];choices=[]
  for mask in range(1<<len(eligible)):
   t=frozenset(i for k,i in enumerate(eligible) if mask&(1<<k));work+=1
   if not ctx['conflict'](t):choices.append(t)
  score={t:(len(t),U(B|t)) for t in choices};top=max(score.values());chosen=min((t for t in choices if score[t]==top),key=lambda t:tie(B|t));extra['eligible_additions']=eligible;return B|chosen
 if method=='unquoted_isolate':chosen=frozenset(i for i in B if nodes[i]['quote_valid'] or votes[i]!=0)
 elif method=='scope_veto':chosen=frozenset(i for i in B if nodes[i]['scope']!='mismatch' or i in ps&fs)
 elif method=='contradicted_deficit':chosen=frozenset(i for i in B if not(nodes[i]['support']=='none' and any(j not in B and qual(j) and votes[j]>=2 and adj(i,j) for j in ids)))
 elif method=='slot_recovery':chosen=add({i for i in ids if B and i not in B and qual(i) and i in ps|fs and slots(nodes[i]) not in {slots(nodes[b]) for b in B} and any(adj(i,b,'distinct') for b in B)})
 elif method=='evidence_swap':
  chosen=set(B);swaps=[];eligible=[i for i in ids if i not in B and qual(i)];eligible.sort(key=lambda i:(tuple(-v for v in ctx['quality'][i]),base.norm(ctx['lookup'][i]),i))
  for i in eligible:
   neighbors=[b for b in chosen if adj(i,b)]
   if len(neighbors)==1 and neighbors[0] in B and bad(neighbors[0]) and same_slot(i,neighbors[0]):
    old=neighbors[0];chosen.remove(old);chosen.add(i);swaps.append({'from':old,'to':i})
  extra['swaps']=swaps
 elif method=='draft_medoid':
  options=set([B,ps,fs,cs]);distance={s:sum((jaccard(s,d) for d in [ps,fs,A,cs]),F(0)) for s in options};scores={s:(-distance[s],-len(s^B),U(s)) for s in options};top=max(scores.values());chosen=min((s for s in options if scores[s]==top),key=tie);extra['exact_jaccard_sum']=str(distance[chosen]);extra['whole_draft']=True
 elif method=='agreement_extension':chosen=add({i for i in ids if i not in B and qual(i) and i in ps&fs})
 elif method=='evidence_intersection':chosen=frozenset(i for i in B if i in ps|fs or qual(i))
 elif method=='memory_restoration':chosen=B|{i for i in A-B if nodes[i]['quote_valid'] and nodes[i]['support']=='direct' and not any(adj(i,b) and same_slot(i,b) for b in B)}
 elif method=='valid_draft_transfer':
  eligible=bool(fs) and all(qual(i) for i in fs) and not ctx['conflict'](fs);chosen=fs if eligible else B;extra['faithful_eligible']=eligible
 else:raise ValueError('Unimplementedmethod')
 answer=ctx['render'](chosen);base.validate_output_provenance(ctx,chosen,answer);additions=set(chosen)-B;deletions=B-set(chosen)
 return {'status':'answered' if answer else 'abstain','accepted_answers':answer,'trace':{'fallback':False,'graph_unavailable':False,'selected_ids':[i for i in ids if i in chosen],'B_ids':sorted(B),'anchor_canonical_ids':sorted(A),'canonical_ids':ids,'alias_mapping':ctx['mapping'],'subsets':work,'nominal_utility':str(U(chosen)),'remaining_contradictions':sum({e['a'],e['b']}<=set(chosen) for e in ctx['contradictions']()),'addition_ids':sorted(additions),'deletion_ids':sorted(deletions),'addition_count':len(additions),'deletion_count':len(deletions),'swap_count':len(extra.get('swaps',[])),**extra}}
