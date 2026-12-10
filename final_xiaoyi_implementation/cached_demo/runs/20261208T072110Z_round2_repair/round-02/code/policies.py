"""Frozen experiment3: exact compositions of accepted experiment2 operators."""
from pathlib import Path
import importlib.util,copy
P=Path(__file__).resolve().parents[4];PARENT=P/'runs/20261208T072110Z_round2_repair/round-01/code/policies.py';sp=importlib.util.spec_from_file_location('experiment2_pure',PARENT);parent=importlib.util.module_from_spec(sp);sp.loader.exec_module(parent)
OPERATORS={'literal_qualified':'qualified_edges','literal_scoped':'scoped_edges','literal_draft_check':'draft_edge_check','literal_consensus':'consensus_protection','literal_evidence_merge':'evidence_merge','literal_local_exchange':'local_exchange','literal_distinct_extension':'distinct_extension','literal_joint_exchange':'joint_exchange'}
METHODS=list(OPERATORS)+['literal_qualified_consensus','literal_scoped_draft'];CONTROLS=['literal_alias_repair','qualified_edges','scoped_edges','draft_edge_check','consensus_protection','evidence_merge','local_exchange','distinct_extension','joint_exchange','memory_copy'];ALL=METHODS+CONTROLS
MATCHED=OPERATORS|{'literal_qualified_consensus':'literal_qualified','literal_scoped_draft':'literal_scoped'}
def literal_view(row):
    view=copy.deepcopy(row)
    if row['graph'].get('status')=='error':return view
    answers={c['id']:c['answer'] for c in row['candidates']}
    for e in view['graph']['edges']:
        if e.get('grounded') and e['kind']=='equivalent' and parent.literal(answers[e['a']])!=parent.literal(answers[e['b']]):e['kind']='unknown'
    return view

def select(method,row):
    if method not in ALL:raise ValueError('Unknown method')
    if method in CONTROLS:return parent.select(method,row)
    view=literal_view(row)
    if method in OPERATORS:return parent.select(OPERATORS[method],view)
    if view['graph'].get('status')=='error':return parent.select('memory_copy',view)
    ctx=parent.prepare(view);g=ctx['graph'];nodes=ctx['nodes'];A=ctx['anchor'];protected=A&ctx['drafts']['plain_1024']&ctx['drafts']['faithfulrag_adaptation'];relaxed=[]
    for e in g['edges']:
        if not e.get('grounded') or e['kind']!='contradiction':continue
        a,b=e['a'],e['b'];reasons=[]
        if method=='literal_qualified_consensus':
            if not (ctx['qual'](a) and ctx['qual'](b)):reasons.append('not_both_qualified')
            if {a,b}<=protected:reasons.append('both_protected')
        else:
            sa,sb=ctx['slots'](nodes[a]),ctx['slots'](nodes[b]);scoped=sa==sb and bool(sa[0]) and bool(sa[1]) and nodes[a]['quote_valid'] and nodes[b]['quote_valid']
            if not scoped:reasons.append('not_scoped')
            if any({a,b}<=ctx['drafts'][k] for k in ['plain_1024','faithfulrag_adaptation','cards']):reasons.append('draft_cooccurrence')
        if reasons:relaxed.append({'edge':copy.deepcopy(e),'reasons':reasons});e['kind']='unknown'
    chosen=ctx['minedit'](protected if method=='literal_qualified_consensus' else frozenset());answer=ctx['render'](chosen);parent.validate_output_provenance(ctx,chosen,answer)
    return {'status':'answered' if answer else 'abstain','accepted_answers':answer,'trace':{'fallback':False,'graph_unavailable':False,'selected_ids':[i for i in ctx['ids'] if i in chosen],'canonical_ids':ctx['ids'],'anchor_canonical_ids':sorted(A),'alias_mapping':ctx['mapping'],'subsets':len(ctx['subsets']),'nominal_utility':str(ctx['utility'](chosen)),'remaining_contradictions':sum({e['a'],e['b']}<=set(chosen) for e in ctx['contradictions']()),'relaxed_contradictions':relaxed,'protected_ids':sorted(protected) if method=='literal_qualified_consensus' else [],'composition':method}}
