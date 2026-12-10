"""Bind fresh same-model parent records to unchanged selector policies."""
import copy

def prepare(row,by,extraction,memory,scope,faithful=None):
    q=row['question_id'];deps=[by[q,m] for m in ['plain_1024','cards','memory_cards','answer_agreement']]
    bad=lambda r:r['status'] in ['error','parse_error']
    scope_error=any(bad(r) for r in deps+[extraction])
    unique={}
    if not scope_error:
        for v in [v for r in deps for v in r['accepted_answers']]+[c['answer'] for c in extraction['cards']]:
            if not isinstance(v,str):raise ValueError('Non-string upstream answer')
            if scope.key(v) and scope.key(v) not in ['unknown','none','null','n/a']:unique.setdefault(scope.key(v),v)
    inv=[dict(id=f'C{i}',answer=v) for i,v in enumerate(unique.values())];idx={scope.key(c['answer']):c['id'] for c in inv}
    anchor=lambda r:[idx[scope.key(v)] for v in r['accepted_answers'] if scope.key(v) in idx]
    view=dict(candidates=inv,plain_anchor=anchor(deps[0]),agreed_core=anchor(deps[3]),upstream_error='Full-data upstream generation failure retained' if scope_error else '')
    result=dict(question_id=q,question=row['question'],documents=copy.deepcopy(row['documents']),scope=view,guard_dependencies=dict(plain=deps[0],agreement=deps[3],memory=memory))
    if faithful is not None:
        cv=copy.deepcopy(view);card_error=scope_error or bad(faithful)
        if not card_error:
            expanded={scope.key(c['answer']):c['answer'] for c in inv}
            for v in faithful['accepted_answers']:
                if not isinstance(v,str):raise ValueError('Non-string Faithful answer')
                expanded.setdefault(scope.key(v),v)
            ci=[dict(id=f'C{i}',answer=v) for i,v in enumerate(expanded.values())];ni={scope.key(c['answer']):c['id'] for c in ci};old={c['id']:scope.key(c['answer']) for c in inv}
            cv.update(candidates=ci,plain_anchor=[ni[old[c]] for c in view['plain_anchor']],agreed_core=[ni[old[c]] for c in view['agreed_core']],faithful_anchor=[ni[scope.key(v)] for v in faithful['accepted_answers']])
        else:cv['faithful_anchor']=[]
        cv['upstream_error']='Full-data upstream generation failure retained' if card_error else ''
        cv['spans']=[dict(id=f'S{i}',doc_id=d['doc_id'],start=0,end=len(d['text']),text=d['text']) for i,d in enumerate(row['documents'])]
        result['cardinality']=cv
    return result

def decision(row,method,client,scope,cardinality,generic):
    family='cardinality' if method.startswith('cardinality') else 'scope';view={k:row[k] for k in ['question','documents']}|copy.deepcopy(row[family])
    record=dict(question_id=row['question_id'],method=method,status='pending',accepted_answers=[],requests=[])
    if view.get('upstream_error'):
        return record|dict(status='error',error=view['upstream_error'])
    # Equal zero-request structural abstention for both arms when no candidate exists.
    if not view['candidates']:return record|dict(status='abstain',decision=({'audit':{}} if method=='scope_review' else {'answer_mode':'uncertain','selected_ids':[]} if method=='cardinality_select' else {'selected_ids':[]}),structural_empty_inventory=True)
    payload=cardinality.payload(view,method) if method=='cardinality_select' else generic.payload(view,'review_control') if method=='cardinality_review_control' else scope.payload(view,method)
    try:
        response=client.request(**payload)
        record['requests']=[{k:response[k] for k in ['key','usage','finish_reason','cache_hit','latency_seconds']}]
        record['raw_output']=response['text']
        if response['finish_reason']=='length':raise ValueError('output_token_limit')
        import json
        from jsonschema import Draft202012Validator
        value=json.loads(response['text']);Draft202012Validator(payload['schema']).validate(value)
        answers=cardinality.select(view,method,value) if method=='cardinality_select' else generic.select(view,'review_control',value) if method=='cardinality_review_control' else scope.select(view,method,value)
        return record|dict(status='answered' if answers else 'abstain',accepted_answers=answers,decision=value)
    except Exception as exc:return record|dict(status='error',error=repr(exc))

def guard(row,review,choose):
    deps=row['guard_dependencies'];record=dict(question_id=row['question_id'],method='memory_guard',accepted_answers=[],status='error')
    # Original full guard checks every prerequisite before any restoration rule.
    if any(r['status'] in ['error','parse_error'] for r in [deps['plain'],deps['agreement'],deps['memory'],review]):
        return record|dict(error='Saved upstream failure retained')
    answers,restored=choose('memory_guard',deps['plain']['accepted_answers'],review['accepted_answers'],deps['agreement']['accepted_answers'],deps['memory']['accepted_answers'])
    return record|dict(status='answered' if answers else 'abstain',accepted_answers=answers,restored_plain=restored)
