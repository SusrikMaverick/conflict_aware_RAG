"""Deterministic answer-set decisions; no model or evaluation-label imports."""
import itertools
import math

SUPPORT = {'none': -1.0, 'weak': 0.0, 'direct': 1.0}
EDGE_TYPES = ['contradiction', 'distinct', 'equivalent', 'irrelevant', 'unknown']


def canonical_nodes(graph):
    nodes = {n['id']: n for n in graph['nodes']}
    parent = {i: i for i in nodes}
    def find(i):
        while parent[i] != i:
            i = parent[i]
        return i
    # Only audited explicit aliases are collapsed. First candidate spelling wins.
    for edge in graph['edges']:
        if edge['kind'] == 'equivalent' and edge.get('grounded', False):
            a, b = find(edge['a']), find(edge['b'])
            keep = min([a, b], key=lambda x: list(nodes).index(x))
            parent[a] = parent[b] = keep
    return {i: find(i) for i in nodes}


def features(selected, graph):
    nodes = {n['id']: n for n in graph['nodes']}
    selected = set(selected)
    grounded = [e for e in graph['edges'] if e.get('grounded', False)]
    contradictions = sum(e['kind']=='contradiction' and {e['a'],e['b']} <= selected for e in grounded)
    aliases = sum(e['kind']=='equivalent' and {e['a'],e['b']} <= selected for e in grounded)
    distinct = sum(e['kind']=='distinct' and {e['a'],e['b']} <= selected for e in grounded)
    supported = [nodes[i] for i in selected if nodes[i]['support']=='direct']
    slots = {(n['subject'].casefold().strip(), n['predicate'].casefold().strip(), n['time'].casefold().strip()) for n in supported}
    # Distinct pair reward is deliberately absent from fixed utility: it can favour bloated sets.
    return [sum(SUPPORT[nodes[i]['support']] for i in selected), len(slots), contradictions,
            aliases, len(selected), sum(nodes[i]['scope']=='mismatch' for i in selected), distinct]


def utility(selected, graph):
    f = features(selected, graph)
    return f[0] + .25*f[1] - 2*f[2] - 2*f[3] - .10*f[4] - 2*f[5]


def candidate_sets(graph):
    mapping = canonical_nodes(graph)
    ids = [i for i in mapping if mapping[i] == i]
    if len(ids) <= 18:
        return [tuple(i for j,i in enumerate(ids) if mask & (1<<j)) for mask in range(1<<len(ids))], 'exact'
    beam = [()]
    for i in ids:
        beam += [s+(i,) for s in beam]
        beam = sorted(set(beam), key=lambda s:(-utility(s,graph),len(s),s))[:64]
    return beam, 'beam64'


def solve(graph, greedy=False, ranker=None, incumbent=()):
    mapping = canonical_nodes(graph)
    incumbent = tuple(dict.fromkeys(mapping[i] for i in incumbent if i in mapping))
    sets, mode = candidate_sets(graph)
    if greedy:
        answer = ()
        for i in mapping:
            if mapping[i] != i:
                continue
            if utility(answer+(i,),graph) > utility(answer,graph):
                answer += (i,)
        return list(answer), dict(mode='greedy',objective=utility(answer,graph))
    def score(s):
        return utility(s,graph) if ranker is None else float(ranker(features(s,graph)))
    winner = min(sets, key=lambda s:(-score(s),set(s)!=set(incumbent),len(s),s))
    return list(winner), dict(mode=mode,objective=score(winner),proposed_sets=len(sets))


def self_check():
    def node(i, subject, support='direct'):
        return dict(id=i,subject=subject,predicate='created',time='',support=support,scope='fit')
    # Complementary answers survive, an alias does not double-count.
    g=dict(nodes=[node('C0','A'),node('C1','B'),node('C2','A')],edges=[dict(a='C0',b='C2',kind='equivalent',grounded=True)])
    assert solve(g)[0]==['C0','C1']
    # Greedy keeps the first mediocre node; global search chooses two compatible better nodes.
    g=dict(nodes=[node('C0','A'),node('C1','A'),node('C2','B')],edges=[dict(a='C0',b=i,kind='contradiction',grounded=True) for i in ['C1','C2']])
    assert solve(g,greedy=True)[0]==['C0']
    assert solve(g)[0]==['C1','C2']
    g['edges']=[dict(a='C0',b='C1',kind='unknown',grounded=False)]
    assert len(solve(g)[0])==3
    g=dict(nodes=[node('C0','A','none')],edges=[])
    assert solve(g)[0]==[]
    return dict(passed=True,fixtures=['distinct','alias','greedy_counterexample','unknown','unsupported'])


if __name__=='__main__':
    print(self_check())
