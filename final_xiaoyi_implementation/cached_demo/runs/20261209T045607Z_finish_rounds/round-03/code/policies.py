"""Final experimental10 pure Empty/Literal recovery compositions; unchanged original context."""
from pathlib import Path
import importlib.util
P=Path(__file__).resolve().parents[4];PA=P/'runs/20261209T045607Z_finish_rounds/round-02/code/policies.py';sp=importlib.util.spec_from_file_location('experiment9_pure',PA);parent=importlib.util.module_from_spec(sp);sp.loader.exec_module(parent);base=parent.base;document=parent.document
METHODS=['complete_routes','literal_recheck','rescue_union','literal_projection','compatible_union','quoted_rescue','scoped_rescue','voted_rescue','bounded_rescue','verified_rescue'];CONTROLS=['quote_route','empty_quote_rescue','literal_quote_review','quality_route','memory_copy'];ALL=METHODS+CONTROLS;MATCHED={m:'quote_route' for m in METHODS};DIAGNOSTIC_SOURCE=parent.DIAGNOSTIC_SOURCE;DIAGNOSTIC_COMPARATORS=['literal_alias_repair','quality_route','empty_quote_rescue','literal_quote_review'];CONTROL_SOURCES={}
def prepare(row):
 ctx,Q,K,qr,kr=parent.prepare(row);er=parent.select('empty_quote_rescue',row);lr=parent.select('literal_quote_review',row);E=frozenset(er['trace']['selected_ids']);L=frozenset(lr['trace']['selected_ids']);return ctx,Q,E,L,qr,er,lr

def empty(ctx,s):
 fs=ctx['drafts']['faithfulrag_adaptation'];return fs if not s and fs and all(ctx['nodes'][i]['scope']!='mismatch' for i in fs) else s

def select(method,row):
 if method not in ALL:raise ValueError('Unknownmethod')
 if method in CONTROLS:return parent.select(method,row)
 if row['graph'].get('status')=='error':return parent.select('memory_copy',row)
 ctx,Q,E,L,qr,er,lr=prepare(row);nodes=ctx['nodes'];ids=ctx['ids'];votes=ctx['votes'];docs={document.doc_key(d['text']) for d in row['documents'] if document.doc_key(d['text'])};D={i:sum(document.surface_presence(ctx['lookup'][i],text) for text in docs) for i in ids};R=empty(ctx,L);Z=parent.literal(ctx,E,D);work=len(ctx['subsets'])+sum(r['trace'].get('subsets',0) for r in [qr,er,lr]);extra={}
 if method=='complete_routes':chosen=R
 elif method=='literal_recheck':chosen=Z
 elif method=='rescue_union':chosen=E|L
 elif method=='literal_projection':chosen=Q&L
 elif method=='compatible_union':
  eligible=[i for i in ids if i in (E|L)-Q and nodes[i]['quote_valid'] and nodes[i]['scope']=='fit' and not any(ctx['adjacent'](i,q) for q in Q)];options=[]
  for mask in range(1<<len(eligible)):
   t=frozenset(i for k,i in enumerate(eligible) if mask&(1<<k));work+=1
   if not ctx['conflict'](t):options.append(t)
  scores={t:(len(t),ctx['utility'](Q|t)) for t in options};top=max(scores.values());chosen=Q|min((t for t in options if scores[t]==top),key=lambda t:ctx['tie'](Q|t));extra['eligible_additions']=eligible
 elif method=='quoted_rescue':chosen=(R&Q)|{i for i in R-Q if nodes[i]['quote_valid']}
 elif method=='scoped_rescue':chosen=(R&Q)|{i for i in R-Q if nodes[i]['scope']=='fit'}
 elif method=='voted_rescue':chosen=(R&Q)|{i for i in R-Q if votes[i]>=2}
 elif method=='bounded_rescue':chosen=R if len(R^Q)<=2 and all(D[i]>=1 for i in R-Q) else Q
 elif method=='verified_rescue':
  eligible=R!=Q and not ctx['conflict'](R) and (all(nodes[i]['quote_valid'] for i in R-Q) or all(votes[i]>=2 for i in R-Q)) and all(D[i]==0 or not nodes[i]['quote_valid'] for i in Q-R);chosen=R if eligible else Q;extra['fallible_guard_admitted']=bool(eligible)
 else:raise ValueError('Unimplementedmethod')
 answer=ctx['render'](chosen);base.validate_output_provenance(ctx,chosen,answer);adds=set(chosen)-Q;deletes=Q-set(chosen)
 return {'status':'answered' if answer else 'abstain','accepted_answers':answer,'trace':{'fallback':False,'graph_unavailable':False,'selected_ids':[i for i in ids if i in chosen],'Q_ids':sorted(Q),'E_ids':sorted(E),'L_ids':sorted(L),'R_ids':sorted(R),'Z_ids':sorted(Z),'anchor_canonical_ids':sorted(ctx['anchor']),'canonical_ids':ids,'alias_mapping':ctx['mapping'],'subsets':work,'nominal_utility':str(ctx['utility'](chosen)),'remaining_contradictions':sum({e['a'],e['b']}<=set(chosen) for e in ctx['contradictions']()),'addition_ids':sorted(adds),'deletion_ids':sorted(deletes),'addition_count':len(adds),'deletion_count':len(deletes),'swap_count':0,'pure_original_context':True,'E_L_mutually_exclusive_changes':not(E!=Q and L!=Q),'selection_changed_vs_Q':set(chosen)!=Q,'presence_distinct_normalized_docs':D,**extra}}
