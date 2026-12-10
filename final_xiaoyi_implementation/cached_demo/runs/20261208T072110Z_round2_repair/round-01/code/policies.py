"""Experiment2 frozen rules; only gold-free row content is accepted."""
import copy,fractions,itertools,importlib.util
from pathlib import Path
P=Path(__file__).resolve().parents[4];OLD=P/'runs/20261208T061315Z_round1_execution/round-02/code/policies.py'
sp=importlib.util.spec_from_file_location('round1_pure_policies',OLD);prior=importlib.util.module_from_spec(sp);sp.loader.exec_module(prior)
F=fractions.Fraction
METHODS=['surface_repair','evidence_merge','qualified_edges','scoped_edges','draft_edge_check','literal_alias_repair','consensus_protection','local_exchange','distinct_extension','joint_exchange'];CONTROLS=['legacy_repair_fallback','memory_copy'];ALL=METHODS+CONTROLS
MATCHED={m:('legacy_repair_fallback' if m=='surface_repair' else 'memory_copy' if m in ['local_exchange','distinct_extension','joint_exchange'] else 'surface_repair') for m in METHODS}
SUP={'direct':1,'weak':0,'none':-1};SR={'direct':2,'weak':1,'none':0};SC={'fit':2,'unknown':1,'mismatch':0}
def norm(s):return ' '.join(s.casefold().split())
def literal(s):return ''.join(c for c in s.casefold() if c.isalnum())
def prepare(row,literal_only=False,merge=False):
    raw=copy.deepcopy(row['graph']);lookup={c['id']:c['answer'] for c in row['candidates']}
    if literal_only:
        for e in raw['edges']:
            if e['kind']=='equivalent' and e.get('grounded') and literal(lookup[e['a']])!=literal(lookup[e['b']]):e['kind']='unknown'
    graph,audit=prior.v2.contract(raw);mapping=audit['alias_mapping'];rawnodes={n['id']:n for n in raw['nodes']};members={n['id']:[i for i,v in mapping.items() if v==n['id']] for n in graph['nodes']}
    if merge:
        for n in graph['nodes']:
            rr=[rawnodes[i] for i in members[n['id']]];n['support']=max((x['support'] for x in rr),key=SR.get);n['scope']=max((x['scope'] for x in rr),key=SC.get);n['quote_valid']=any(x['quote_valid'] for x in rr)
    nodes={n['id']:n for n in graph['nodes']};ids=list(nodes)
    if len(ids)>18:raise ValueError('Canonical node cap')
    anchor=frozenset(mapping[i] for i in row['anchor_ids']);keylookup={norm(a):i for i,a in lookup.items()};drafts={}
    for k in ['plain_1024','faithfulrag_adaptation','memory_cards','cards']:
        if k not in row['drafts'] or not isinstance(row['drafts'][k],list):raise ValueError('Missingdraft')
        dd=set()
        for a in row['drafts'][k]:
            key=norm(a)
            if not key or key in ['unknown','none','n/a','null']:continue
            if key not in keylookup:raise ValueError('Unmapped draft')
            dd.add(mapping[keylookup[key]])
        drafts[k]=frozenset(dd)
    votes={i:sum(i in drafts[k] for k in ['plain_1024','faithfulrag_adaptation','cards']) for i in ids}
    quality={i:(SR[nodes[i]['support']],SC[nodes[i]['scope']],votes[i]) for i in ids}
    qual=lambda i:nodes[i]['quote_valid'] and nodes[i]['support']=='direct' and nodes[i]['scope']=='fit'
    slots=lambda n:(norm(n['subject']),norm(n['predicate']),norm(n['time']))
    subsets=[frozenset(i for j,i in enumerate(ids) if mask&(1<<j)) for mask in range(1<<len(ids))]
    def contradictions(g=graph):return [e for e in g['edges'] if e.get('grounded') and e['kind']=='contradiction']
    def conflict(s):return any({e['a'],e['b']}<=s for e in contradictions())
    def utility(s):
        if merge:slotset={slots(rawnodes[j]) for i in s for j in members[i] if rawnodes[j]['support']=='direct'}
        else:slotset={slots(nodes[i]) for i in s if nodes[i]['support']=='direct'}
        return sum((F(SUP[nodes[i]['support']]) for i in s),F(0))+F(len(slotset),4)-2*sum({e['a'],e['b']}<=s for e in contradictions())-F(len(s),10)-2*sum(nodes[i]['scope']=='mismatch' for i in s)
    def tie(s):return (s!=anchor,len(s),tuple(i for i in ids if i in s))
    def minedit(required=frozenset()):
        feasible=[s for s in subsets if required<=s and not conflict(s)]
        if not feasible:raise ValueError('InfeasibleprotectedMinEdit')
        scores={s:(-len(s^anchor),utility(s)) for s in feasible};top=max(scores.values());return min((s for s in feasible if scores[s]==top),key=tie)
    def render(s):
        answer=[];present=set()
        for a in row['drafts']['memory_cards']:
            cid=mapping[keylookup[norm(a)]]
            if cid in s:answer.append(a);present.add(cid)
        answer.extend(lookup[i] for i in ids if i in s and i not in present)
        return answer
    def adjacent(a,b,kind='contradiction'):
        return any(e.get('grounded') and e['kind']==kind and {e['a'],e['b']}=={a,b} for e in graph['edges'])
    dominance=lambda a,b:all(x>=y for x,y in zip(quality[a],quality[b])) and any(x>y for x,y in zip(quality[a],quality[b]))
    return locals()

def validate_output_provenance(ctx,chosen,answer):
    allowed={ctx['lookup'][i] for i in chosen}
    for original in ctx['row']['drafts']['memory_cards']:
        key=norm(original)
        if key in ctx['keylookup'] and ctx['mapping'][ctx['keylookup'][key]] in chosen:
            allowed.add(original)
    if any(a not in allowed for a in answer):raise ValueError('Outofselectedsourceprovenance')

def select(method,row):
    if method not in ALL:raise ValueError('Unknownmethod')
    memory=list(row['drafts']['memory_cards'])
    if row['graph'].get('status')=='error':return {'status':'answered' if memory else 'abstain','accepted_answers':memory,'trace':{'graph_unavailable':True,'fallback':True,'inherited_graph_error':row['graph']['error'],'fallback_source':'unchangedMemoryCards'}}
    if method=='memory_copy':return {'status':'answered' if memory else 'abstain','accepted_answers':memory,'trace':{'graph_unavailable':False,'fallback':False,'memory_copy':True}}
    if method=='legacy_repair_fallback':
        result=prior.select('anchor_repair',row);result['trace'].update({'graph_unavailable':False,'fallback':False});return result
    ctx=prepare(row,literal_only=method=='literal_alias_repair',merge=method=='evidence_merge');g=ctx['graph'];nodes=ctx['nodes'];A=ctx['anchor'];ids=ctx['ids'];qual=ctx['qual'];adj=ctx['adjacent'];q=ctx['quality'];U=ctx['utility'];tie=ctx['tie'];extra={};relaxed=[]
    if method in ['qualified_edges','scoped_edges','draft_edge_check','consensus_protection']:
        protected=A&ctx['drafts']['plain_1024']&ctx['drafts']['faithfulrag_adaptation']
        for e in g['edges']:
            if not e.get('grounded') or e['kind']!='contradiction':continue
            a,b=e['a'],e['b'];keep=True
            if method=='qualified_edges':keep=qual(a) and qual(b)
            elif method=='scoped_edges':
                sa,sb=ctx['slots'](nodes[a]),ctx['slots'](nodes[b]);keep=sa==sb and bool(sa[0]) and bool(sa[1]) and nodes[a]['quote_valid'] and nodes[b]['quote_valid']
            elif method=='draft_edge_check':keep=not any({a,b}<=ctx['drafts'][k] for k in ['plain_1024','faithfulrag_adaptation','cards'])
            else:keep=not {a,b}<=protected
            if not keep:relaxed.append(copy.deepcopy(e));e['kind']='unknown'
        extra['relaxed_contradictions']=relaxed
        chosen=ctx['minedit'](protected if method=='consensus_protection' else frozenset())
        if method=='consensus_protection':extra.update(protected_ids=sorted(protected),unresolved_protected_conflicts=relaxed)
    elif method in ['surface_repair','evidence_merge','literal_alias_repair']:chosen=ctx['minedit']()
    elif method=='local_exchange':
        chosen=set(A);exchanges=[];eligible=[i for i in ids if i not in A and qual(i) and ctx['votes'][i]>=2]
        eligible.sort(key=lambda i:(tuple(-v for v in q[i]),norm(ctx['lookup'][i]),i))
        for i in eligible:
            neighbor=[j for j in chosen if adj(i,j)]
            if len(neighbor)==1 and neighbor[0] in A and ctx['dominance'](i,neighbor[0]) and not any(adj(i,j) for j in chosen if j!=neighbor[0]):
                dest=neighbor[0];chosen.remove(dest);chosen.add(i);exchanges.append({'from':dest,'to':i})
        extra['exchanges']=exchanges
    elif method=='distinct_extension':
        eligible=[i for i in ids if i not in A and qual(i) and A and not any(adj(i,a) for a in A) and all(adj(i,a,'distinct') for a in A)]
        choices=[]
        for mask in range(1<<len(eligible)):
            adds=frozenset(i for j,i in enumerate(eligible) if mask&(1<<j))
            if not ctx['conflict'](adds):choices.append((adds,A|adds))
        scores={(adds,s):(len(adds),U(s)) for adds,s in choices};top=max(scores.values());_,chosen=min((x for x in choices if scores[x]==top),key=lambda x:tie(x[1]));extra['eligible_additions']=eligible
    elif method=='joint_exchange':
        def matching(s):
            owner={}
            def augment(a,seen):
                for b in ids:
                    if b not in s or b in seen:continue
                    allowed=b==a or (b not in A and qual(b) and ctx['votes'][b]>=2 and adj(a,b) and ctx['dominance'](b,a))
                    if not allowed:continue
                    seen.add(b)
                    if b not in owner or augment(owner[b],seen):owner[b]=a;return True
                return False
            return all(augment(a,set()) for a in ids if a in A)
        choices=[s for s in ctx['subsets'] if len(s)==len(A) and not ctx['conflict'](s) and matching(s)]
        if not choices:chosen=A;extra['unresolved_no_eligible_subset']=True
        else:
            scores={s:(tuple(sum(q[i][k] for i in s) for k in range(3)),U(s)) for s in choices};top=max(scores.values());chosen=min((s for s in choices if scores[s]==top),key=tie);extra['unresolved_no_eligible_subset']=False
    else:raise ValueError('Unimplementedmethod')
    selected=[i for i in ids if i in chosen];answer=ctx['render'](chosen)
    validate_output_provenance(ctx,chosen,answer)
    return {'status':'answered' if answer else 'abstain','accepted_answers':answer,'trace':{'fallback':False,'graph_unavailable':False,'selected_ids':selected,'canonical_ids':ids,'anchor_canonical_ids':sorted(A),'alias_mapping':ctx['mapping'],'subsets':len(ctx['subsets']),'nominal_utility':str(U(chosen)),'remaining_contradictions':sum({e['a'],e['b']}<=set(chosen) for e in ctx['contradictions']()),**extra}}
