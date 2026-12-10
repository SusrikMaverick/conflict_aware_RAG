"""Fresh orchestration using current canonical engines, prompts and selectors."""
import importlib.util
import json
import math
import os
import sys
import time
from pathlib import Path
from urllib.parse import urlparse
from .common import ROOT,MAIN,ROUTES,read,save,digest,profiles,methods,selected_inputs,fresh_output
NEW={'scope_review','memory_guard','cardinality_select','review_control','cardinality_review_control'}

def dependencies(names):
    ours=set(n for n in names if n in ['cards','memory_cards']);external=set(n for n in names if n in MAIN and n not in NEW and n not in ours)
    if set(names)&set(ROUTES):
        ours.update(['cards','memory_cards']);external.update(['plain','faithful'])
    if set(names)&NEW:
        ours.update(['cards','memory_cards','answer_agreement']);external.add('plain')
    if set(names)&{'cardinality_select','cardinality_review_control'}:external.add('faithful')
    return sorted(ours),sorted(external)

def configuration(args):
    known=profiles()
    if args.model=='custom':
        if not args.model_config:raise ValueError('--model custom requires --model-config JSON')
        value=read(args.model_config)
        required={'served_model','revision','backend','context_tokens','thinking','tokenizer'}
        if set(value)-required-{'tokenizer_revision','checkpoint','compute_dtype'} or not required<=set(value):raise ValueError('Custom config requires '+','.join(sorted(required)))
    else:
        if args.model not in known:raise ValueError('Unknown model: '+args.model)
        if args.model_config:raise ValueError('Use --model custom for an explicit model-config; registered identities cannot be silently overridden')
        value=dict(known[args.model])
    if value['backend'] not in ['vllm','llamacpp']:raise ValueError('Backend must be vllm or llamacpp; generic chat-only APIs lack required tokenization/schema contract')
    if value['thinking'] is not False or not isinstance(value['revision'],str) or not value['revision'].strip() or 'REPLACE' in value['revision']:raise ValueError('Set exact revision and thinking=false')
    if not isinstance(value['served_model'],str) or not value['served_model'].strip():raise ValueError('Empty served model alias')
    if type(value['context_tokens']) is not int or value['context_tokens']<1024:raise ValueError('Invalid context_tokens')
    if not isinstance(value['tokenizer'],str) or not value['tokenizer']:raise ValueError('Tokenizer must be a nonempty local snapshot identifier')
    if value['backend']=='llamacpp' and not value['tokenizer'].startswith('llamacpp://'):raise ValueError('Native llama.cpp requires its embedded tokenizer identity URI')
    if 'tokenizer_revision' in value and (not isinstance(value['tokenizer_revision'],str) or not value['tokenizer_revision'].strip() or 'REPLACE' in value['tokenizer_revision']):raise ValueError('Set an exact nonempty tokenizer_revision')
    if args.base_url:
        url=urlparse(args.base_url)
        if url.scheme not in ['http','https'] or not url.hostname or url.username or url.password or url.query or url.fragment or url.path.rstrip('/')!='/v1':raise ValueError('--base-url must be an explicit http(s) service /v1 URL without credentials or query')
    return value

def plan(args):
    if not math.isfinite(args.wall_seconds) or args.wall_seconds<=0:raise ValueError('--wall-seconds must be finite and positive')
    names=methods(args.method);model=configuration(args);rows=selected_inputs(args.dataset,args.limit,args.question_id,args.input);ours,external=dependencies(names)
    # Module availability is inspected without importing optional ML packages.
    required={'jsonschema'}
    if model['backend']=='vllm':required.add('transformers')
    if set(external)&{'faithful','trust','truthful'}:required.update(['torch','transformers','numpy'])
    if 'faithful' in external:required.add('nltk')
    if 'trust' in external:required.update(['sklearn','rouge_score'])
    if 'robust' in external:required.update(['numpy','spacy','nltk'])
    if 'truthful' in external:required.update(['sentence_transformers','networkx','tiktoken','nano_vectordb','openai','datasets','json_repair','inflect','rouge','tenacity','aiohttp','aiofiles','xxhash','pipmaster','dotenv','nltk','sklearn','tqdm'])
    missing=sorted(m for m in required if importlib.util.find_spec(m) is None)
    issues=[]
    if not args.base_url:issues.append('Set --base-url for an already running backend')
    from .resources import tokenizer_issues,encoder_issues
    if model['backend']=='vllm':issues.extend(tokenizer_issues(args.tokenizer_dir))
    encoders=[]
    if set(external)&{'faithful','truthful'}:encoders.append('all-MiniLM-L6-v2')
    if 'trust' in external:encoders.append('sup-simcse-bert-base-uncased')
    for encoder in encoders:issues.extend(encoder_issues(args.encoder_dir,encoder))
    if 'truthful' in external and not args.logprobs:issues.append('Truthful requires --logprobs and backend OpenAI-shaped per-token top_logprobs')
    if args.max_calls<=0:issues.append('Set finite --max-calls for fresh model requests')
    if args.wall_seconds<=0:issues.append('Set finite --wall-seconds for fresh execution')
    if missing:issues.append('Missing optional Python packages: '+','.join(missing))
    absent=[f for n,fs in (('faithful',('FaithfulRAG/modules.py','FaithfulRAG/prompts.py')),('robust',('RobustRAG/defense.py','RobustRAG/models.py','RobustRAG/prompt_template.py'))) if n in external for f in fs if not (ROOT/'engine'/'library'/'upstream'/f).is_file()]
    if absent:issues.append('Missing FaithfulRAG/RobustRAG files ('+','.join(absent)+'): run python3 scripts/fetch_third_party.py from the repository root')
    if args.output:fresh_output(args.output)
    return dict(mode='fresh_generation_plan',model=args.model,identity=model,methods=names,questions=len(rows),dataset=args.dataset,parent_workflows={'ours':ours,'external':external},selector_controls=sorted({'review_control'} if 'memory_guard' in names else set()),encoder_snapshots=encoders,missing_packages=missing,preflight_issues=issues,ready=not issues,new_model_calls=0,network_calls=0,scientific_quality_validation=False)

def bind_runtime(config,out,identity,args):
    # Runtime paths are local; existing servers are never launched or changed.
    engine=ROOT/'engine';sys.path[:0]=[str(engine),str(engine/'library'),str(engine/'library/src'),str(ROOT/'policies')]
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',SIX_METHOD_ROOT=str(out/'parents/ours'),QA_SERVED_MODEL=config['served_model'],QA_NLP_MODELS=str(Path(args.encoder_dir).expanduser().resolve()) if args.encoder_dir else str(engine/'models'),NLTK_DATA=str(engine/'library/assets/nltk'),TIKTOKEN_CACHE_DIR=str(engine/'assets/tiktoken'),COSINE_THRESHOLD='0.2',TOP_K='10')
    module_name='llamacpp_runtime' if config['backend']=='llamacpp' else 'runtime'
    spec=importlib.util.spec_from_file_location('runtime',engine/(module_name+'.py'));rt=importlib.util.module_from_spec(spec);sys.modules['runtime']=rt;spec.loader.exec_module(rt)
    rt.CONFIG=dict(model=config['served_model'],revision=config['revision'],tokenizer=config['tokenizer'] if config['backend']=='llamacpp' else str(Path(args.tokenizer_dir).expanduser().resolve()),tokenizer_revision=config.get('tokenizer_revision',config['revision']),base_url=args.base_url.rstrip('/'),max_model_len=config['context_tokens'],thinking=False)
    rt.OUTPUT=out;rt.PROTOCOL=digest(identity);rt.REPLAY=False
    original=rt.Client.request;start=time.monotonic();counter={'logical_model_requests':0}
    def limited(self,*a,**kw):
        if time.monotonic()-start>=args.wall_seconds:raise RuntimeError('Whole-run wall budget exhausted; no further requests')
        if counter['logical_model_requests']>=args.max_calls:raise RuntimeError('Model request budget exhausted; no further requests')
        counter['logical_model_requests']+=1
        response=original(self,*a,**kw)
        payload=response.get('request',{})
        if payload.get('logprobs'):
            probabilities=response['response']['choices'][0].get('logprobs',{}).get('content')
            if not probabilities or any(not isinstance(r.get('top_logprobs'),list) or not r['top_logprobs'] or any('logprob' not in t for t in r['top_logprobs']) for r in probabilities):
                raise ValueError('Backend lacks required OpenAI-shaped per-token top_logprobs; no entropy approximation')
        return response
    rt.Client.request=limited
    # Also bound native tokenizer and HTTP request timeouts to remaining run time.
    import urllib.request
    original_open=urllib.request.urlopen
    def bounded_open(request,*a,**kw):
        remaining=args.wall_seconds-(time.monotonic()-start)
        if remaining<=0:raise RuntimeError('Whole-run wall budget exhausted')
        kw['timeout']=min(kw.get('timeout',1800),remaining)
        return original_open(request,*a,**kw)
    urllib.request.urlopen=bounded_open
    return rt,counter

def execute(args):
    p=plan(args)
    if p['preflight_issues']:raise ValueError('; '.join(p['preflight_issues']))
    if not args.output:raise ValueError('Fresh generation requires --output NEW_DIR')
    out=fresh_output(args.output);rows=selected_inputs(args.dataset,args.limit,args.question_id,args.input);config=p['identity'];names=p['methods']
    source_hashes={str(x.relative_to(ROOT)):__import__('hashlib').sha256(x.read_bytes()).hexdigest() for folder in ['conflictqa','policies','engine','runtime'] for x in (ROOT/folder).rglob('*') if x.is_file() and x.suffix in ['.py','.json','.txt']}
    identity=dict(version='current-cli-v1',model_key=args.model,config=config,endpoint=args.base_url,tokenizer_dir=str(Path(args.tokenizer_dir).expanduser().resolve()) if args.tokenizer_dir else None,methods=names,inputs_sha256=digest(rows),sources=source_hashes)
    verify_endpoint(args.base_url,config['served_model'],args.wall_seconds)
    if config['backend']=='vllm':
        identity['tokenizer_files']={x.name:__import__('hashlib').sha256(x.read_bytes()).hexdigest() for x in Path(args.tokenizer_dir).expanduser().iterdir() if x.is_file() and (x.suffix in ['.json','.txt','.model','.jinja'] or x.name in ['merges.txt','vocab.json'])}
    out.mkdir(parents=True);save(out/'experiment.json',identity);save(out/'selected_questions.json',rows)
    rt,cost=bind_runtime(config,out,identity,args)
    import run_local as canonical
    # No old cached predictions are loaded: current canonical scheduler generates
    # every required parent chain in this fresh output and selected model.
    ours=p['parent_workflows']['ours'];external=p['parent_workflows']['external'];parents=[]
    try:
        if ours:parents+=canonical.run_ours(rows,ours,out/'parents',1,False,out/'parents')
        nontruth=[n for n in external if n!='truthful']
        if nontruth:parents+=canonical.run_engine(rows,nontruth,out,False)
        if 'truthful' in external:
            import asyncio
            parents+=asyncio.run(canonical.run_truthful(rows,out,False))
        save(out/'parent_predictions.json',parents)
        by={(r['question_id'],r['method']):r for r in parents};records=[]
        for row in rows:
            for name in names:
                if name not in NEW and name not in ROUTES:records.append(dict(by[row['question_id'],MAIN[name]]))
        if set(names)&NEW:
            import scoped_candidate_methods as scope
            import ten_methods_round2_20261203 as cardinality
            import ten_methods_20261203 as generic
            from candidate_guard_rules import choose
            from .policy_inputs import prepare,decision,guard
            client=rt.Client()
            for row in rows:
                q=row['question_id'];base=out/'parents/ours/runs';extract=read(base/'cross_dataset_v1/outputs/extract'/f'{q}.json');memory=read(base/'wrong_reduction_v1/round0/outputs/memory'/f'{q}.json')
                prepared=prepare(row,by,extract,memory,scope,by[q,'faithfulrag_adaptation'] if set(names)&{'cardinality_select','cardinality_review_control'} else None)
                save(out/'selector_inputs'/f'{q}.json',prepared);review=None
                if 'memory_guard' in names or 'review_control' in names:review=decision(prepared,'review_control',client,scope,cardinality,generic);save(out/'selector_stages/review_control'/f'{q}.json',review)
                for method in names:
                    if method not in NEW:continue
                    record=guard(prepared,review,choose) if method=='memory_guard' else review if method=='review_control' else decision(prepared,method,client,scope,cardinality,generic)
                    save(out/'outputs'/method/f'{q}.json',record);records.append(record)
        if set(names)&set(ROUTES):
            from .routes import generate
            records += generate(rows,by,[n for n in names if n in ROUTES],rt,out)
        if len(records)!=len(rows)*len(names) or len({(r['question_id'],r['method']) for r in records})!=len(records):raise RuntimeError('Incomplete prediction matrix')
        save(out/'predictions.json',records);receipt=dict(questions=len(rows),methods=[(MAIN|ROUTES).get(n,n) for n in names],predictions=len(records),failures=sum(r['status'] in ['error','parse_error'] for r in records),**cost,model=args.model,revision=config['revision'],fresh_inference=True)
        save(out/'finished.json',receipt)
        if all(r['status'] in ['error','parse_error'] for r in records):raise RuntimeError('All selected predictions failed; original failures retained')
        return receipt
    except Exception as exc:
        save(out/'Failure.json',dict(error=repr(exc),**cost,original_outputs_retained=True));raise


def verify_endpoint(base_url,served_model,timeout):
    """Check advertised alias, not a cryptographic proof of remote weights."""
    import urllib.request
    headers={}
    if os.environ.get('LOCAL_QA_API_KEY'):headers['Authorization']='Bearer '+os.environ['LOCAL_QA_API_KEY']
    request=urllib.request.Request(base_url.rstrip('/')+'/models',headers=headers)
    with urllib.request.urlopen(request,timeout=min(timeout,30)) as response:body=json.load(response)
    if not isinstance(body,dict) or not isinstance(body.get('data'),list) or served_model not in {r.get('id') for r in body['data'] if isinstance(r,dict)}:
        raise ValueError('Backend /v1/models does not advertise configured served model: '+served_model+'; zero generation requests sent')
