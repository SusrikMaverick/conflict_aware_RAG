"""Experiment5 fixed evidence-cleanup deletions on original UnquotedIsolate B."""
from pathlib import Path
import importlib.util
P=Path(__file__).resolve().parents[4];PA=P/'runs/20261208T072110Z_round2_repair/round-03/code/policies.py';sp=importlib.util.spec_from_file_location('experiment4_pure',PA);parent=importlib.util.module_from_spec(sp);sp.loader.exec_module(parent);base=parent.base
METHODS=['scope_clean','no_support','weak_unbacked','one_vote_quote','plural_intersection','agreed_projection','slot_dominance','literal_absence','isolated_mention','combined_veto'];CONTROLS=['unquoted_isolate','scope_veto','literal_consensus','memory_copy'];ALL=METHODS+CONTROLS;MATCHED={m:'unquoted_isolate' for m in METHODS}
def doc_key(s):return ' '.join(''.join(c if c.isalnum() else ' ' for c in s.casefold()).split())
def surface_presence(answer,text):
 a,d=doc_key(answer),doc_key(text);return bool(a) and (' '+a+' ') in (' '+d+' ')
def prepare(row):
 ctx,_,_=parent.prepare(row);res=parent.select('unquoted_isolate',row);B=frozenset(res['trace']['selected_ids']);return ctx,B,res

def select(method,row):
 if method not in ALL:raise ValueError('Unknownmethod')
 if method in CONTROLS:return parent.select(method,row)
 if row['graph'].get('status')=='error':return parent.select('memory_copy',row)
 ctx,B,res=prepare(row);nodes=ctx['nodes'];votes=ctx['votes'];ps=ctx['drafts']['plain_1024'];fs=ctx['drafts']['faithfulrag_adaptation'];qual=ctx['qual'];slots=ctx['slots'];docs={doc_key(d['text']) for d in row['documents'] if doc_key(d['text'])};presence={i:sum(surface_presence(ctx['lookup'][i],text) for text in docs) for i in ctx['ids']}
 def same_slot(a,b):
  x,y=slots(nodes[a]),slots(nodes[b]);return x==y and bool(x[0]) and bool(x[1])
 def delete(i):
  n=nodes[i];v=votes[i]
  if method=='scope_clean':return n['scope']=='mismatch' and i not in ps&fs
  if method=='no_support':return n['support']=='none' and v==0
  if method=='weak_unbacked':return n['support']=='weak' and v==0
  if method=='one_vote_quote':return not n['quote_valid'] and v==1
  if method=='plural_intersection':return len(B)>1 and i not in ps|fs and not qual(i)
  if method=='agreed_projection':return bool(ps) and ps==fs and i not in ps
  if method=='slot_dominance':return any(j!=i and same_slot(i,j) and qual(j) and ctx['dominance'](j,i) for j in B)
  if method=='literal_absence':return presence[i]==0 and i not in ps&fs
  if method=='isolated_mention':return presence[i]<=1 and v==0 and n['support']!='direct'
  if method=='combined_veto':return (n['scope']=='mismatch' or n['support']=='none') and i not in ps&fs
  raise ValueError('Unimplementedmethod')
 deleted=frozenset(i for i in B if delete(i));chosen=B-deleted;answer=ctx['render'](chosen);base.validate_output_provenance(ctx,chosen,answer)
 return {'status':'answered' if answer else 'abstain','accepted_answers':answer,'trace':{'fallback':False,'graph_unavailable':False,'selected_ids':[i for i in ctx['ids'] if i in chosen],'B_ids':sorted(B),'anchor_canonical_ids':sorted(ctx['anchor']),'canonical_ids':ctx['ids'],'alias_mapping':ctx['mapping'],'subsets':len(ctx['subsets'])+res['trace'].get('subsets',0),'nominal_utility':str(ctx['utility'](chosen)),'remaining_contradictions':sum({e['a'],e['b']}<=set(chosen) for e in ctx['contradictions']()),'addition_count':0,'deletion_count':len(deleted),'deletion_ids':sorted(deleted),'swap_count':0,'presence_distinct_normalized_docs':presence,'distinct_nonempty_document_keys':len(docs),'deletions_simultaneous_on_original_B':True}}
