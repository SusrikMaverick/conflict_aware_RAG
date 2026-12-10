"""Experiment9 pure set transforms on ORIGINAL-context QuoteRoute/QualityRoute sets."""
from pathlib import Path
import importlib.util
P=Path(__file__).resolve().parents[4];PA=P/'runs/20261209T045607Z_finish_rounds/round-01/code/policies.py';sp=importlib.util.spec_from_file_location('experiment8_pure',PA);parent=importlib.util.module_from_spec(sp);sp.loader.exec_module(parent);base=parent.base;document=parent.document
METHODS=['quality_after_quote','quote_after_quality','route_union','route_intersection','consensus_rescue','quality_veto','low_vote_review','empty_quote_rescue','literal_quote_review','quality_exchange'];CONTROLS=['quote_route','quality_route','unquoted_isolate','memory_copy'];ALL=METHODS+CONTROLS;MATCHED={m:'quote_route' for m in METHODS};DIAGNOSTIC_SOURCE=parent.DIAGNOSTIC_SOURCE;DIAGNOSTIC_COMPARATORS=['literal_alias_repair','quality_route'];CONTROL_SOURCES={}
def prepare(row):
 ctx,B,res=parent.prepare(row);qr=parent.select('quote_route',row);kr=parent.select('quality_route',row);Q=frozenset(qr['trace']['selected_ids']);K=frozenset(kr['trace']['selected_ids']);return ctx,Q,K,qr,kr

def quality(ctx,s):
 options={d for d in [ctx['drafts'][k] for k in ['plain_1024','faithfulrag_adaptation','cards']] if d and parent.worst(ctx['nodes'],d)>parent.worst(ctx['nodes'],s)}
 if not options:return s
 scores={d:(parent.worst(ctx['nodes'],d),parent.mean_votes(ctx['votes'],d),-len(d^s)) for d in options};top=max(scores.values());return min((d for d in options if scores[d]==top),key=ctx['tie'])
def quote(ctx,s):
 fs=ctx['drafts']['faithfulrag_adaptation'];return fs if any(not ctx['nodes'][i]['quote_valid'] for i in s) and fs and all(ctx['nodes'][i]['quote_valid'] and ctx['nodes'][i]['scope']!='mismatch' for i in fs) else s

def literal(ctx,s,D):
 eligible=[(d,name) for d,name in [(ctx['drafts']['plain_1024'],'P'),(ctx['drafts']['faithfulrag_adaptation'],'F')] if d and all(D[i]>=1 for i in d)] if any(D[i]==0 for i in s) else []
 if not eligible:return s
 scores={name:(min(D[i] for i in d),parent.mean_votes(ctx['votes'],d),-len(d)) for d,name in eligible};top=max(scores.values());best=[(d,name) for d,name in eligible if scores[name]==top];return min(best,key=lambda dn:(dn[1]!='F',ctx['tie'](dn[0])))[0]

def select(method,row):
 if method not in ALL:raise ValueError('Unknownmethod')
 if method in CONTROLS:return parent.select(method,row)
 if row['graph'].get('status')=='error':return parent.select('memory_copy',row)
 ctx,Q,K,qr,kr=prepare(row);nodes=ctx['nodes'];ids=ctx['ids'];votes=ctx['votes'];fs=ctx['drafts']['faithfulrag_adaptation'];docs={document.doc_key(d['text']) for d in row['documents'] if document.doc_key(d['text'])};D={i:sum(document.surface_presence(ctx['lookup'][i],text) for text in docs) for i in ids};work=len(ctx['subsets'])+qr['trace'].get('subsets',0)+kr['trace'].get('subsets',0);extra={}
 if method=='quality_after_quote':chosen=quality(ctx,Q)
 elif method=='quote_after_quality':chosen=quote(ctx,K)
 elif method=='route_union':chosen=Q|K
 elif method=='route_intersection':chosen=Q&K
 elif method=='consensus_rescue':
  eligible=[i for i in ids if i in K-Q and nodes[i]['quote_valid'] and nodes[i]['scope']=='fit' and votes[i]>=2 and not any(ctx['adjacent'](i,q) for q in Q)];options=[]
  for mask in range(1<<len(eligible)):
   t=frozenset(i for k,i in enumerate(eligible) if mask&(1<<k));work+=1
   if not ctx['conflict'](t):options.append(t)
  scores={t:(len(t),ctx['utility'](Q|t)) for t in options};top=max(scores.values());chosen=Q|min((t for t in options if scores[t]==top),key=lambda t:ctx['tie'](Q|t));extra['eligible_additions']=eligible
 elif method=='quality_veto':chosen=K if K and all(ctx['qual'](i) and D[i]>=1 for i in K) else Q
 elif method=='low_vote_review':chosen=fs if Q and all(votes[i]<=1 for i in Q) and fs and parent.mean_votes(votes,fs)>=parent.mean_votes(votes,Q)+1 else Q
 elif method=='empty_quote_rescue':chosen=fs if not Q and fs and all(nodes[i]['scope']!='mismatch' for i in fs) else Q
 elif method=='literal_quote_review':chosen=literal(ctx,Q,D)
 elif method=='quality_exchange':
  eligible=K!=Q and len(K)==len(Q) and all(not nodes[i]['quote_valid'] or nodes[i]['scope']=='mismatch' for i in Q-K) and all(ctx['qual'](i) for i in K-Q) and not ctx['conflict'](K);chosen=K if eligible else Q;extra['whole_K_exchange']=bool(eligible)
 else:raise ValueError('Unimplementedmethod')
 answer=ctx['render'](chosen);base.validate_output_provenance(ctx,chosen,answer);adds=set(chosen)-Q;deletes=Q-set(chosen)
 return {'status':'answered' if answer else 'abstain','accepted_answers':answer,'trace':{'fallback':False,'graph_unavailable':False,'selected_ids':[i for i in ids if i in chosen],'Q_ids':sorted(Q),'K_ids':sorted(K),'anchor_canonical_ids':sorted(ctx['anchor']),'canonical_ids':ids,'alias_mapping':ctx['mapping'],'subsets':work,'nominal_utility':str(ctx['utility'](chosen)),'remaining_contradictions':sum({e['a'],e['b']}<=set(chosen) for e in ctx['contradictions']()),'addition_ids':sorted(adds),'deletion_ids':sorted(deletes),'addition_count':len(adds),'deletion_count':len(deletes),'swap_count':0,'pure_original_context':True,'selection_changed_vs_Q':set(chosen)!=Q,'presence_distinct_normalized_docs':D,**extra}}
