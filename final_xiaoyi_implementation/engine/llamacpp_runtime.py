"""Audited llama.cpp transport; original algorithms and evidence remain unchanged."""
import hashlib
import json
import os
import re
import threading
import time
import urllib.request
from pathlib import Path

CONFIG = {}
OUTPUT = None
PROTOCOL = None
REPLAY = False


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False).encode()).hexdigest()


def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix('.'+str(threading.get_ident())+'.tmp')
    temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf8');temporary.replace(path)



def backend_post(path, payload):
    if REPLAY:
        raise RuntimeError('Replay cannot contact the backend')
    base=CONFIG['base_url'].removesuffix('/v1')
    headers={'Content-Type':'application/json'}
    if os.environ.get('LOCAL_QA_API_KEY'):headers['Authorization']='Bearer '+os.environ['LOCAL_QA_API_KEY']
    request=urllib.request.Request(base+path,data=json.dumps(payload).encode(),headers=headers)
    with urllib.request.urlopen(request,timeout=1800) as response:
        return json.load(response)


class BackendTokenizer:
    def apply_chat_template(self,messages,**kwargs):
        identity=dict(config=CONFIG,messages=messages,enable_thinking=CONFIG['thinking'],reasoning_effort='none')
        key=digest(identity)
        path=OUTPUT/'tokenization'/(key+'.json')
        if path.exists():
            item=json.loads(path.read_text(encoding='utf-8'))
            if item['identity']!=identity:raise ValueError('Tokenizer cache identity mismatch')
            return item['tokens']
        if REPLAY:raise RuntimeError('Missing offline tokenizer record:'+key)
        formatted=backend_post('/apply-template',dict(messages=messages,chat_template_kwargs={'enable_thinking':CONFIG['thinking']},reasoning_effort='none'))
        tokenized=backend_post('/tokenize',dict(content=formatted['prompt'],add_special=True,parse_special=True))
        save(path,dict(identity=identity,formatted=formatted,tokens=tokenized['tokens'],source='same loaded GGUF as inference'))
        return tokenized['tokens']


def compact_grammar(schema):
    import importlib.util
    source=Path(__file__).resolve().parent.parent/'runtime/json_schema_to_grammar.py'
    if hashlib.sha256(source.read_bytes()).hexdigest()!='ee451dc460aa31185226e58988626f64e75ab735169fa3e484fcf16889475ae3':
        raise ValueError('Official schema converter changed; use a new protocol')
    spec=importlib.util.spec_from_file_location('official_schema_converter',source)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    converter=module.SchemaConverter(prop_order={},allow_fetch=False,dotall=False,raw_pattern=False)
    resolved=converter.resolve_refs(schema,'local-schema')
    converter.visit(resolved,'')
    converter._rules['space']='""'
    return converter.format_grammar()


class Client:
    compact=False
    tokenizer=None
    guard=threading.Lock()
    token_guard=threading.Lock()
    locks={}

    def __init__(self):
        if not CONFIG['tokenizer'].startswith('llamacpp://'):
            raise ValueError('This launcher requires the exact tokenizer embedded in the served GGUF')
        with self.guard:
            if Client.tokenizer is None:
                Client.tokenizer = BackendTokenizer()
        self.records=[]

    def request(self,messages,max_tokens=1024,schema=False,penalty=1.05,**extra):
        with self.token_guard:
            ids=self.tokenizer.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,enable_thinking=CONFIG['thinking'])
        if len(ids)+max_tokens>CONFIG['max_model_len']:
            raise ValueError(f'context_overflow:{len(ids)}+{max_tokens};no truncation')
        payload=dict(model=CONFIG['model'],messages=messages,temperature=0,top_p=1.0,seed=576,
                     max_tokens=max_tokens,repeat_penalty=penalty,cache_prompt=False,
                     chat_template_kwargs={'enable_thinking':CONFIG['thinking']},**extra)
        if isinstance(schema,dict):
            payload['response_format']={'type':'json_schema','json_schema':{'name':'decision','schema':schema}}
            from answer_format import SCHEMA
            if self.compact and schema!=SCHEMA:
                payload.pop('response_format')
                payload['grammar']=compact_grammar(schema)
        elif schema:payload['response_format']={'type':'json_object'}
        key=digest(dict(config=CONFIG,protocol=PROTOCOL,payload=payload))
        path=OUTPUT/'requests'/(key+'.json');failure=OUTPUT/'request_failures'/(key+'.json')
        with self.guard:lock=self.locks.setdefault(key,threading.Lock())
        with lock:
            cached=path.exists()
            if cached:
                result=json.loads(path.read_text(encoding='utf8'))
                if result['request']!=payload or result['prompt_token_ids']!=ids:raise ValueError('Cache identity mismatch')
            else:
                if failure.exists():raise RuntimeError('Previous request failure retained:'+key)
                if REPLAY:raise RuntimeError('Replay request missing:'+key)
                start=time.monotonic()
                headers={'Content-Type':'application/json'}
                if os.environ.get('LOCAL_QA_API_KEY'):headers['Authorization']='Bearer '+os.environ['LOCAL_QA_API_KEY']
                native=dict(prompt=ids,n_predict=max_tokens,temperature=0,top_p=1.0,seed=576,
                            repeat_penalty=penalty,cache_prompt=False,stream=False)
                if payload.get('grammar'):native['grammar']=payload['grammar']
                elif payload.get('response_format'):
                    fmt=payload['response_format']
                    native['json_schema']=fmt.get('json_schema',{}).get('schema',fmt.get('schema',{}))
                if payload.get('logprobs'):native['n_probs']=payload.get('top_logprobs',1)
                request=urllib.request.Request(CONFIG['base_url'].removesuffix('/v1')+'/completion',data=json.dumps(native).encode(),headers=headers)
                try:
                    with urllib.request.urlopen(request,timeout=1800) as response:raw_body=json.load(response)
                    if raw_body.get('truncated'):raise ValueError('Backend reported input truncation')
                    probabilities=raw_body.get('completion_probabilities',raw_body.get('probs',[]))
                    text=raw_body['content']
                    reasoning=None
                    if CONFIG['model']=='local-deepseek-llama-8b' and text.lstrip().startswith('<think>'):
                        match=re.match(r'^\s*<think>(.*?)</think>\s*(.*)$',text,re.S)
                        if match:
                            reasoning,text=match.groups()
                        else:
                            reasoning,text=text,''
                    choice=dict(message=dict(role='assistant',content=text),
                                finish_reason='length' if raw_body.get('stop_type')=='limit' else 'stop')
                    if reasoning is not None:choice['message']['reasoning_content']=reasoning
                    if payload.get('logprobs'):
                        if not probabilities:raise ValueError('Missing native token probabilities')
                        choice['logprobs']=dict(content=probabilities)
                    usage=dict(prompt_tokens=raw_body['tokens_evaluated'],completion_tokens=raw_body['tokens_predicted'],
                               total_tokens=raw_body['tokens_evaluated']+raw_body['tokens_predicted'])
                    body=dict(model=raw_body['model'],choices=[choice],usage=usage)
                    if body.get('model')!=CONFIG['model']:raise ValueError('Served model name differs from configuration')
                    choice=body['choices'][0];text=choice['message']['content']
                    if not isinstance(text,str):raise ValueError('Missing assistant text')
                    usage=body.get('usage',{})
                    if usage.get('prompt_tokens')!=len(ids):raise ValueError('Tokenizer/server prompt-token mismatch')
                    result=dict(key=key,request=payload,response=body,text=text,finish_reason=choice['finish_reason'],usage=usage,
                                prompt_token_ids=ids,preflight_tokens=len(ids),model_revision=CONFIG['revision'],native_request=native,native_response=raw_body,
                                latency_seconds=time.monotonic()-start,attempts=1,is_model_inference=True)
                    save(path,result)
                except Exception as exc:
                    detail=exc.read().decode(errors='replace') if hasattr(exc,'read') else ''
                    save(failure,dict(key=key,request=payload,error=repr(exc),body=detail,attempts=1));raise
        result=result|{'cache_hit':cached}
        self.records.append(result)
        return result

    def chat(self,prompt,max_tokens=768,json_mode=False,penalty=1.0):
        return self.request([dict(role='user',content=prompt)],max_tokens,json_mode,penalty)


class CompactClient(Client):
    compact=True
