"""Experiment7 fixed cardinality and lexical conditional rules; selection rank only."""
from pathlib import Path
import importlib.util
P=Path(__file__).resolve().parents[4];PA=P/'runs/20261208T072110Z_round2_repair/round-05/code/policies.py';sp=importlib.util.spec_from_file_location('experiment6_pure',PA);parent=importlib.util.module_from_spec(sp);sp.loader.exec_module(parent);base=parent.base;document=parent.parent
METHODS=['median_budget','paired_budget','unanimous_budget','singleton_agreement','plural_recovery','singular_budget','slot_budget','conflict_budget','vote_margin','draft_footprint'];CONTROLS=['unquoted_isolate','unanimous_completion','memory_copy','agreed_projection'];ALL=METHODS+CONTROLS;MATCHED={m:'unquoted_isolate' for m in METHODS}
PLURAL={'all','list','names','countries','cities','people','actors','authors','books','years','languages','types','kinds','two','three','four','five'}
def plural(question):
 tokens=document.doc_key(question).split();return bool(set(tokens)&PLURAL) or tokens[:2] in [['what','are'],['which','are'],['who','are']]
def prepare(row):return parent.prepare(row)
def select(method,row):
 if method not in ALL:raise ValueError('Unknownmethod')
 if method in CONTROLS:return parent.select(method,row)
 if row['graph'].get('status')=='error':return parent.select('memory_copy',row)
 if method=='plural_recovery' and plural(row['question']):return parent.select('unanimous_completion',row)
 ctx,B,res=prepare(row);ids=ctx['ids'];nodes=ctx['nodes'];votes=ctx['votes'];ps=ctx['drafts']['plain_1024'];fs=ctx['drafts']['faithfulrag_adaptation'];cs=ctx['drafts']['cards'];slots=ctx['slots'];docs={document.doc_key(d['text']) for d in row['documents'] if document.doc_key(d['text'])};D={i:sum(document.surface_presence(ctx['lookup'][i],text) for text in docs) for i in ids};isplural=plural(row['question']);extra={};work=len(ctx['subsets'])+res['trace'].get('subsets',0)
 def rank(i):return (-votes[i],-int(nodes[i]['quote_valid']),-base.SR[nodes[i]['support']],-base.SC[nodes[i]['scope']],-D[i],base.norm(ctx['lookup'][i]),i)
 def top(s,k):return frozenset(sorted(s,key=rank)[:min(len(s),max(1,k))]) if s else frozenset()
 def same_slot(a,b):
  x,y=slots(nodes[a]),slots(nodes[b]);return x==y and bool(x[0]) and bool(x[1])
 if method=='median_budget':chosen=top(B,sorted([len(ps),len(fs),len(cs)])[1])
 elif method=='paired_budget':chosen=top(B,len(ps)) if len(ps)==len(fs)>0 else B
 elif method=='unanimous_budget':chosen=top(B,len(ps)) if len(ps)==len(fs)==len(cs)>0 else B
 elif method=='singleton_agreement':chosen=ps if ps==fs and len(ps)==1 and ps<=B else B
 elif method=='plural_recovery':chosen=B
 elif method=='singular_budget':chosen=B if isplural else top(B,1)
 elif method=='slot_budget':
  if isplural:chosen=B
  else:
   groups={}
   for i in B:
    slot=slots(nodes[i]);key=slot if slot[0] and slot[1] else ('missing',i);groups.setdefault(key,set()).add(i)
   chosen=frozenset(i for group in groups.values() for i in top(group,1))
 elif method=='conflict_budget':
  options=[s for s in ctx['subsets'] if s<=B and not ctx['conflict'](s)];scores={s:(len(s),sum(votes[i] for i in s),sum(ctx['qual'](i) for i in s),ctx['utility'](s)) for s in options};best=max(scores.values());chosen=min((s for s in options if scores[s]==best),key=ctx['tie'])
 elif method=='vote_margin':chosen=frozenset(i for i in B if not any(j!=i and same_slot(i,j) and votes[j]>=votes[i]+2 for j in B))
 elif method=='draft_footprint':chosen=frozenset(i for i in B if votes[i]>0 or (nodes[i]['quote_valid'] and nodes[i]['scope']=='fit'))
 else:raise ValueError('Unimplementedmethod')
 answer=ctx['render'](chosen);base.validate_output_provenance(ctx,chosen,answer);adds=set(chosen)-B;deletes=B-set(chosen)
 return {'status':'answered' if answer else 'abstain','accepted_answers':answer,'trace':{'fallback':False,'graph_unavailable':False,'selected_ids':[i for i in ids if i in chosen],'B_ids':sorted(B),'anchor_canonical_ids':sorted(ctx['anchor']),'canonical_ids':ids,'alias_mapping':ctx['mapping'],'subsets':work,'nominal_utility':str(ctx['utility'](chosen)),'remaining_contradictions':sum({e['a'],e['b']}<=set(chosen) for e in ctx['contradictions']()),'addition_ids':sorted(adds),'deletion_ids':sorted(deletes),'addition_count':len(adds),'deletion_count':len(deletes),'swap_count':0,'plural_lexical':isplural,'rank_selection_only':True,'presence_distinct_normalized_docs':D}}
