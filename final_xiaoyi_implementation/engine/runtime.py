"""One configurable local endpoint; separate immutable cache for every experiment."""
import hashlib
import json
import os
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


class Client:
    compact=False
    tokenizer=None
    guard=threading.Lock()
    token_guard=threading.Lock()
    locks={}

    def __init__(self):
        from transformers import AutoTokenizer
        with self.guard:
            if Client.tokenizer is None:
                source=CONFIG['tokenizer']
                kwargs={'local_files_only':Path(source).exists()}
                if not kwargs['local_files_only']:kwargs['revision']=CONFIG.get('tokenizer_revision',CONFIG['revision'])
                Client.tokenizer=AutoTokenizer.from_pretrained(source,**kwargs)
        self.records=[]

    def request(self,messages,max_tokens=1024,schema=False,penalty=1.05,**extra):
        with self.token_guard:
            ids=self.tokenizer.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,enable_thinking=CONFIG['thinking'])
        if len(ids)+max_tokens>CONFIG['max_model_len']:
            raise ValueError(f'context_overflow:{len(ids)}+{max_tokens};no truncation')
        payload=dict(model=CONFIG['model'],messages=messages,temperature=0,top_p=1.0,seed=576,
                     max_tokens=max_tokens,repetition_penalty=penalty,
                     chat_template_kwargs={'enable_thinking':CONFIG['thinking']},**extra)
        if isinstance(schema,dict):
            payload['response_format']={'type':'json_schema','json_schema':{'name':'decision','schema':schema}}
            from answer_format import SCHEMA
            if self.compact and schema!=SCHEMA:
                payload.pop('response_format')
                payload['structured_outputs']={'json':schema,'disable_any_whitespace':True}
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
                request=urllib.request.Request(CONFIG['base_url'].rstrip('/')+'/chat/completions',data=json.dumps(payload).encode(),headers=headers)
                try:
                    with urllib.request.urlopen(request,timeout=1800) as response:body=json.load(response)
                    if body.get('model')!=CONFIG['model']:raise ValueError('Served model name differs from configuration')
                    choice=body['choices'][0];text=choice['message']['content']
                    if not isinstance(text,str):raise ValueError('Missing assistant text')
                    usage=body.get('usage',{})
                    if usage.get('prompt_tokens')!=len(ids):raise ValueError('Tokenizer/server prompt-token mismatch')
                    result=dict(key=key,request=payload,response=body,text=text,finish_reason=choice['finish_reason'],usage=usage,
                                prompt_token_ids=ids,preflight_tokens=len(ids),model_revision=CONFIG['revision'],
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
