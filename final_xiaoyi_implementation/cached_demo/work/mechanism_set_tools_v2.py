"""Contract alias classes without dropping their relation constraints."""
import copy
from mechanism_set_tools import canonical_nodes, solve as original_solve


def contract(graph):
    mapping=canonical_nodes(graph)
    nodes=[copy.deepcopy(n) for n in graph['nodes'] if mapping[n['id']]==n['id']]
    relations={};inside=[]
    for edge in graph['edges']:
        a,b=mapping[edge['a']],mapping[edge['b']]
        if a==b:
            if edge['kind'] not in ['equivalent','unknown']:inside.append(copy.deepcopy(edge))
            continue
        pair=tuple(sorted((a,b)))
        if edge.get('grounded') and edge['kind']!='unknown':relations.setdefault(pair,set()).add(edge['kind'])
    edges=[];conflicts=[]
    for (a,b),kinds in sorted(relations.items()):
        if len(kinds)==1:edges.append(dict(a=a,b=b,kind=next(iter(kinds)),grounded=True))
        else:
            # A class cannot be both distinct and contradictory. Do not vote
            # among incompatible graph labels or silently choose one.
            edges.append(dict(a=a,b=b,kind='unknown',grounded=False));conflicts.append(dict(a=a,b=b,labels=sorted(kinds)))
    return dict(nodes=nodes,edges=edges),dict(alias_mapping=mapping,inconsistent_class_relations=conflicts,inside_class_conflicts=inside)


def solve(graph,greedy=False,ranker=None,incumbent=()):
    contracted,audit=contract(graph)
    anchor=list(dict.fromkeys(audit['alias_mapping'][i] for i in incumbent if i in audit['alias_mapping']))
    selected,metadata=original_solve(contracted,greedy=greedy,ranker=ranker,incumbent=anchor)
    return selected,dict(**metadata,contraction=audit)


def self_check():
    node=lambda i:dict(id=i,subject='Atlas',predicate='created by',time='',support='direct',scope='fit')
    graph=dict(nodes=[node(i) for i in ['C0','C1','C2']],edges=[dict(a='C0',b='C1',kind='equivalent',grounded=True),dict(a='C0',b='C2',kind='unknown',grounded=True),dict(a='C1',b='C2',kind='contradiction',grounded=True)])
    assert original_solve(graph)[0]==['C0','C2'],'Fixture must expose the old missing constraint'
    answer,meta=solve(graph)
    assert len(answer)==1 and not {'C0','C2'}<=set(answer)
    contracted,_=contract(graph)
    assert contracted['edges']==[dict(a='C0',b='C2',kind='contradiction',grounded=True)]
    graph['edges'][1]['kind']='distinct'
    contracted,audit=contract(graph)
    assert contracted['edges'][0]['kind']=='unknown' and audit['inconsistent_class_relations']
    return dict(passed=True,fixtures=['alias_constraint_transferred','duplicate_relations_not_votes','incompatible_labels_become_unknown'])


if __name__=='__main__':print(self_check())
