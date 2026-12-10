"""Portable binding of the frozen route candidate, graph and selection contract."""
import copy
import importlib.util
import json
from .common import ROOT,save

def selector():
    path=ROOT/'cached_demo/runs/20261209T045607Z_finish_rounds/round-03/code/policies.py'
    spec=importlib.util.spec_from_file_location('current_route_selectors',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module

def prepare(row,by):
    draft=[by[row['question_id'],m] for m in ['plain_1024','faithfulrag_adaptation','memory_cards','cards']]
    failed=[r['method'] for r in draft if r['status'] in ['error','parse_error']]
    if failed:raise ValueError('Inherited failed upstream draft: '+','.join(failed))
    values={}
    for r in draft:
        for answer in r['accepted_answers']:
            key=' '.join(answer.casefold().split())
            if key and key not in ['unknown','none','n/a','null']:values.setdefault(key,answer)
    candidates=[{'id':f'C{k}','answer':a} for k,a in enumerate(values.values())]
    lookup={' '.join(c['answer'].casefold().split()):c['id'] for c in candidates}
    anchor=draft[2]['accepted_answers']
    if any(' '.join(a.casefold().split()) not in lookup for a in anchor):raise ValueError('Unmapped anchor sentinel')
    return {**row,'candidates':candidates,'drafts':{r['method']:r['accepted_answers'] for r in draft},'anchor_answers':anchor,'anchor_ids':[lookup[' '.join(a.casefold().split())] for a in anchor]}

def project(row,graph):
    dm={d['doc_id']:f'D{i}' for i,d in enumerate(row['documents'])}
    graph=copy.deepcopy(graph)
    for node in graph.get('nodes',[]):node['doc_id']=dm.get(node['doc_id'],'unresolved')
    return {k:copy.deepcopy(row[k]) for k in ['question','candidates','drafts','anchor_answers','anchor_ids']}|{'documents':[{'doc_id':dm[d['doc_id']],'text':d['text']} for d in row['documents']],'graph':graph}

def generate(rows,by,names,rt,out):
    from route_graph import graph,SYSTEM
    from jsonschema import Draft202012Validator
    pol=selector();client=rt.CompactClient();result=[]
    for row in rows:
        q=row['question_id']
        try:prepared=prepare(row,by)
        except ValueError as exc:
            for method in names:
                record=dict(question_id=q,method=method,status='error',accepted_answers=[],error=str(exc),trace={'failure_propagation':True})
                save(out/'outputs'/method/(q+'.json'),record);result.append(record)
            continue
        def call(stage,content,instruction,schema,cap):
            messages=[{'role':'system','content':SYSTEM},{'role':'user','content':'Input data: '+json.dumps(content,ensure_ascii=False)+'\nProcedure: '+instruction}]
            response=client.request(messages,cap,schema,1.05)
            if response['finish_reason']=='length':raise ValueError('output_token_limit')
            value=json.loads(response['text']);Draft202012Validator(schema).validate(value)
            return value
        try:
            value=graph(prepared,call)
            save(out/'route_graphs'/(q+'.json'),{'status':'complete','graph':value})
        except Exception as exc:
            value={'status':'error','error':repr(exc)}
            save(out/'route_graphs'/(q+'.json'),value)
        view=project(prepared,value);save(out/'route_inputs'/(q+'.json'),view)
        for method in names:
            record=dict(question_id=q,method=method,**pol.select(method,view))
            save(out/'outputs'/method/(q+'.json'),record);result.append(record)
    return result
