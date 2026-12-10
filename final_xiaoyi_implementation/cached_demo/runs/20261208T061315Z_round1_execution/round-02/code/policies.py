"""Frozen deterministic answer-set policies. Callable inputs contain no evaluator metadata."""
import copy, fractions, itertools, math, sys, types
from pathlib import Path
HELPERS=Path(__file__).resolve().parents[4]/'work'
# Execute only the two inspected pure CPU helpers, without importing their package siblings/cache.
for name in ['mechanism_set_tools','mechanism_set_tools_v2']:
    path=HELPERS/(name+'.py');mod=types.ModuleType(name);mod.__file__=str(path)
    sys.modules[name]=mod;exec(compile(path.read_text(),str(path),'exec'),mod.__dict__)
old=sys.modules['mechanism_set_tools'];v2=sys.modules['mechanism_set_tools_v2'];F=fractions.Fraction
METHODS=['conflict_grouping','coverage_first','anchor_repair','skeptical_repair','source_balance','minimax_regret','stable_core','draft_center','defended_set','expected_agreement']
CONTROLS=['fixed_utility','nominal_core','mean_draft','one_step_defense']
ALL=METHODS+CONTROLS
SUP={'direct':1,'weak':0,'none':-1}

def prepare(row):
    graph,audit=v2.contract(row['graph']);nodes=graph['nodes'];ids=[n['id'] for n in nodes]
    if len(ids)>18:raise ValueError('Canonical node cap18 exceeded')
    subsets=[tuple(i for j,i in enumerate(ids) if mask&(1<<j)) for mask in range(1<<len(ids))]
    sets=[frozenset(s) for s in subsets];mapping=audit['alias_mapping'];anchor=frozenset(mapping[i] for i in row['anchor_ids'])
    cs={c['id']:c['answer'] for c in row['candidates']};lookup={' '.join(c['answer'].casefold().split()):c['id'] for c in row['candidates']}
    drafts=[]
    for key in ['plain_1024','faithfulrag_adaptation','memory_cards','cards']:
        if key not in row['drafts'] or not isinstance(row['drafts'][key],list):raise ValueError('Missing/invalid draft')
        dd=set()
        for a in row['drafts'][key]:
            k=' '.join(a.casefold().split())
            if not k or k in ['unknown','none','n/a','null']:continue
            if k not in lookup:raise ValueError('Unmapped draft answer')
            dd.add(mapping[lookup[k]])
        drafts.append(frozenset(dd))
    def utility(s,g=graph):
        ff=old.features(s,g)
        return F(int(ff[0]))+F(int(ff[1]),4)-2*int(ff[2])-2*int(ff[3])-F(int(ff[4]),10)-2*int(ff[5])
    u=[utility(s) for s in subsets]
    # Unchanged helper numerical values agree; exact fractions avoid incidental arithmetic drift elsewhere.
    if any(abs(float(x)-old.utility(s,graph))>1e-12 for s,x in zip(subsets,u)):raise ValueError('Utility reference mismatch')
    contradictions=[e for e in graph['edges'] if e['grounded'] and e['kind']=='contradiction']
    H=[i for i,s in enumerate(sets) if not any({e['a'],e['b']}<=s for e in contradictions)]
    tie=lambda i:(sets[i]!=anchor,len(subsets[i]),subsets[i])
    def best(scores,allowed=None,secondary=None,tolerance=None):
        ix=list(range(len(subsets))) if allowed is None else list(allowed)
        top=max(scores[i] for i in ix)
        keep=[i for i in ix if (abs(scores[i]-top)<=tolerance if tolerance is not None else scores[i]==top)]
        if secondary is not None:
            sec=max(secondary[i] for i in keep);keep=[i for i in keep if secondary[i]==sec]
        return min(keep,key=tie)
    worlds=[graph]
    for e in contradictions:
        g=copy.deepcopy(graph)
        for ee in g['edges']:
            if ee==e:ee['kind']='unknown';break
        if g not in worlds:worlds.append(g)
    if len(subsets)*len(worlds)>10_000_000:raise ValueError('World subset cap exceeded')
    wu=[[utility(s,g) for s in subsets] for g in worlds]
    return locals()

def select(method,row):
    if method not in ALL:raise ValueError('Unknown method')
    if row['graph'].get('status')=='error':
        return {'status':'error','accepted_answers':[],'error':'Inherited shared graph failure retained','trace':{'inherited_graph_error':row['graph'].get('error')}}
    ctx=prepare(row);graph=ctx['graph'];subsets=ctx['subsets'];sets=ctx['sets'];u=ctx['u'];H=ctx['H'];anchor=ctx['anchor'];best=ctx['best'];nodes=graph['nodes'];ids=ctx['ids'];worlds=ctx['worlds'];wu=ctx['wu'];extra={}
    if method=='fixed_utility':
        chosen,metadata=v2.solve(row['graph'],incumbent=row['anchor_ids']);extra['legacy_solver_mode']=metadata['mode']
    elif method=='nominal_core':
        top=max(u);choices=[s for s,v in zip(sets,u) if v==top];chosen=set.intersection(*(set(s) for s in choices))
    elif method=='conflict_grouping':
        parent={i:i for i in ids}
        def find(i):
            while parent[i]!=i:i=parent[i]
            return i
        for e in ctx['contradictions']:
            a,b=find(e['a']),find(e['b']);parent[b]=a
        allowed=[i for i,s in enumerate(subsets) if len({find(n) for n in s})==len(s)]
        chosen=subsets[best(u,allowed)]
    elif method=='coverage_first':
        coverage=[old.features(s,graph)[1] for s in subsets];scores=[(coverage[i],u[i]) for i in range(len(subsets))];chosen=subsets[best(scores,H)]
    elif method in ['anchor_repair','skeptical_repair']:
        scores=[(-len(s^anchor),u[i]) for i,s in enumerate(sets)];top=max(scores[i] for i in H);keep=[i for i in H if scores[i]==top]
        chosen=subsets[min(keep,key=ctx['tie'])] if method=='anchor_repair' else set.intersection(*(set(sets[i]) for i in keep))
    elif method=='source_balance':
        doccounts={d:sum(n['support']=='direct' and n['doc_id']==d for n in nodes) for d in {n['doc_id'] for n in nodes}}
        scores=[]
        for i,s in enumerate(sets):
            replacement=sum((F(1,doccounts[n['doc_id']])-1 for n in nodes if n['id'] in s and n['support']=='direct'),F(0))
            scores.append(u[i]+replacement)
        chosen=subsets[best(scores,secondary=u)]
    elif method=='minimax_regret':
        maxima=[max(v) for v in wu];scores=[-max(m-v[i] for m,v in zip(maxima,wu)) for i in range(len(subsets))];chosen=subsets[best(scores,secondary=u)]
    elif method=='stable_core':
        choices=[sets[i] for v in wu for i,x in enumerate(v) if x==max(v)];chosen=set.intersection(*(set(s) for s in choices))
    elif method in ['draft_center','mean_draft']:
        dist=[[len(s^d) for d in ctx['drafts']] for s in sets]
        scores=[(-(max(dd) if method=='draft_center' else sum(dd)),u[i]) for i,dd in enumerate(dist)];chosen=subsets[best(scores,H)]
    elif method in ['defended_set','one_step_defense']:
        eligible={n['id']:n for n in nodes if n['quote_valid'] and n['support'] in ['direct','weak'] and n['scope']!='mismatch'}
        attackers={i:set() for i in eligible}
        def quality(n):return (2 if n['support']=='direct' else 1,1 if n['scope']=='fit' else 0)
        for e in ctx['contradictions']:
            a,b=e['a'],e['b']
            if a in eligible and b in eligible:
                qa,qb=quality(eligible[a]),quality(eligible[b])
                if qa>=qb:attackers[b].add(a)
                if qb>=qa:attackers[a].add(b)
        E=set();iterations=0
        while True:
            attacked={a for a,aa in attackers.items() if aa&E}
            nxt={a for a,aa in attackers.items() if aa<=attacked}
            iterations+=1
            if method=='one_step_defense' or nxt==E:break
            if not E<=nxt or iterations>len(eligible)+1:raise ValueError('Defense least fixedpoint failed')
            E=nxt
        chosen=nxt;extra['defense_iterations']=iterations
    elif method=='expected_agreement':
        maximum=max(u);w=[math.exp(float(v-maximum)) for v in u];total=math.fsum(w);p=[v/total for v in w]
        if len(sets)**2>10_000_000:raise ValueError('Expected-agreement pair cap exceeded')
        scores=[]
        for s in sets:
            scores.append(math.fsum(pp*(1.0 if not s and not t else 2*len(s&t)/(len(s)+len(t))) for pp,t in zip(p,sets)))
        chosen=subsets[best(scores,secondary=u,tolerance=1e-12)];extra['expected_agreement']=scores[subsets.index(tuple(chosen))]
    chosen=set(chosen);selected=[i for i in ids if i in chosen]
    answers=[ctx['cs'][i] for i in selected]
    if len(answers)!=len(set(answers)):raise ValueError('Duplicate returned answer')
    return {'status':'answered' if answers else 'abstain','accepted_answers':answers,'trace':{'selected_ids':selected,'canonical_ids':ids,'subsets':len(subsets),'worlds':len(worlds),'nominal_utility':str(ctx['utility'](selected)),**extra}}
