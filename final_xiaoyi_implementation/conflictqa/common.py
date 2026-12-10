"""Portable file, registry and input contracts; standard library only."""
import hashlib
import json
import re
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
DATASETS = ('all', 'RAMDocs', 'RGB', 'ConflictBank-500')
PREFIX = {'RAMDocs':'ramdocs-', 'RGB':'rgb-', 'ConflictBank-500':'cb-'}
MAIN = {'plain':'plain_1024', 'madam':'madam', 'reflection':'self_reflection',
        'astute':'astute_structured1024', 'faithful':'faithfulrag_adaptation',
        'robust':'robust_keyword', 'trust':'trust', 'truthful':'truthfulrag_label_free',
        'cards':'cards', 'memory_cards':'memory_cards', 'scope_review':'scope_review',
        'memory_guard':'memory_guard', 'cardinality_select':'cardinality_select'}
ROUTES = {'quote_route':'quote_route', 'complete_routes':'complete_routes'}
CONTROLS = {'review_control':'review_control', 'cardinality_review_control':'cardinality_review_control'}
ALIASES = {**MAIN, **CONTROLS, **{v:k for k,v in MAIN.items() if v != k}}

def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))

def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False).encode()).hexdigest()

def save(path,value):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(value,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')

def profiles():
    return read(ROOT/'configs/models.json')

def methods(value, controls=True):
    allowed = MAIN | ROUTES | (CONTROLS if controls else {})
    if value=='all':return list(MAIN)
    result=[]
    for item in value.split(','):
        key=item if item in allowed else next((k for k,v in allowed.items() if v==item),None)
        if key is None:raise ValueError('Unknown method: '+item+'; choose '+','.join(allowed))
        if key in result:raise ValueError('Duplicate method: '+item)
        result.append(key)
    return result

def fresh_output(value):
    p=Path(value).expanduser().resolve()
    if p==ROOT or p.is_relative_to(ROOT):
        raise ValueError('Output must be outside the immutable package root')
    if p.exists():raise ValueError('Output already exists; use a new directory: '+str(p))
    return p

def selected_inputs(dataset='all',limit=None,question_id=None,custom=None):
    if limit is not None and limit<1:raise ValueError('--limit must be positive')
    rows=read(custom if custom else ROOT/'data/inputs.json')
    if not isinstance(rows,list) or not rows:raise ValueError('Inputs must be a nonempty JSON array')
    seen=set()
    for row in rows:
        if not isinstance(row,dict) or set(row)!={'question_id','question','documents'}:
            raise ValueError('Generation inputs allow only question_id, question, documents; keep labels separate')
        q=row['question_id']
        if not isinstance(q,str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*',q) or q in seen:
            raise ValueError('Unsafe or duplicate question ID')
        seen.add(q)
        if not isinstance(row['question'],str) or not row['question'].strip():raise ValueError('Empty question')
        if not isinstance(row['documents'],list) or not row['documents']:raise ValueError('No documents')
        docs=set()
        for doc in row['documents']:
            if not isinstance(doc,dict) or set(doc)!={'doc_id','text'}:raise ValueError('Invalid document fields')
            if not isinstance(doc['doc_id'],str) or not doc['doc_id'].strip() or doc['doc_id'] in docs:raise ValueError('Invalid document ID')
            docs.add(doc['doc_id'])
            if not isinstance(doc['text'],str) or not doc['text'].strip() or doc.get('metadata'):raise ValueError('Invalid document text/metadata')
    if dataset!='all':rows=[r for r in rows if r['question_id'].startswith(PREFIX[dataset])]
    if question_id:rows=[r for r in rows if r['question_id']==question_id]
    if limit:rows=rows[:limit]
    if not rows:raise ValueError('No questions match requested selection')
    return rows
