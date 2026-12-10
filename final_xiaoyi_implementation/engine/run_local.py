"""Run the six project workflows and all transferable external adapters locally."""
import argparse
import asyncio
import csv
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parent
LIB=ROOT/'library'
sys.path[:0]=[str(LIB),str(LIB/'src')]
OURS={'cards':'ours_1024','evidence_prune':'FR4_M03','memory_cards':'WR5_M02','context_review':'WR3_M01','answer_agreement':'WR2_M08','dual_review':'WR1_M05'}
EXTERNAL={'plain':'plain_1024','madam':'madam','reflection':'self_reflection','astute':'astute_structured1024','faithful':'faithfulrag_adaptation','trust':'trust','robust':'robust_keyword','truthful':'truthfulrag_label_free'}
TEAM={'evidence_map':'evidence_map','evidence_map_memory':'evidence_map_memory','teammate_plain':'teammate_plain'}


def rows_for(dataset,limit=None):
    import run
    rows=run.validate_inputs(json.loads((ROOT/'data/inputs.json').read_text(encoding='utf8')))
    prefixes={'RAMDocs':'ramdocs-','RGB':'rgb-','ConflictBank-500':'cb-'}
    if dataset!='all':rows=[x for x in rows if x['question_id'].startswith(prefixes[dataset])]
    if limit is not None:
        if limit<1:raise ValueError('limit must be positive')
        rows=rows[:limit]
    return rows


def run_ours(rows,methods,out,workers,replay,workout):
    import runtime as rt
    import run,card_pipeline as cards,answer_review as review
    from source_cards import SourceCards
    cards.Client=review.Client=rt.Client
    cards.CompactClient=review.CompactClient=rt.CompactClient
    class SavedCards(SourceCards):
        def run(self,row,method=None):
            result=super().run(row,method)
            doc=row['documents'][0]
            rt.save(rt.OUTPUT/'document_cards'/row['question_id']/(rt.digest(doc['doc_id'])+'.json'),dict(input=row,output=result,model=rt.CONFIG['model'],revision=rt.CONFIG['revision']))
            return result
    cards.SourceCards=SavedCards
    run.METHODS=[OURS[m] for m in methods]
    run.check_servers=lambda:None # check command and first request validate the actual endpoint.
    def identity(data,replay,metric):
        value=dict(input_hash=rt.digest(data),methods=run.METHODS,model=rt.CONFIG,protocol=rt.PROTOCOL)
        return value|{'fingerprint':rt.digest(value)}
    run.generation_identity=identity
    input_path=workout/'selected_inputs.json';rt.save(input_path,rows)
    # Exact-response replay uses this experiment's cache, never old7B archives.
    # The historical scheduler's --replay flag addresses its7B archive, so leave
    # it false here. rt.REPLAY independently prevents all endpoint calls.
    args=SimpleNamespace(workers=workers,input=str(input_path),dataset='all',limit=None,output=str(workout/'ours'),replay=False,metric='answer_boundary_v2')
    old=out/'ours/predictions.json'
    previous=json.loads(old.read_text(encoding='utf8')) if replay and old.exists() else None
    run.generate(args)
    result=json.loads((workout/'ours/predictions.json').read_text(encoding='utf8'))
    if replay:
        if previous is None or result!=previous:raise ValueError('Project replay differs')
    return result


def run_engine(rows,methods,out,replay):
    import runtime as rt
    from baseline_engine import BaselineEngine
    from baseline_nlp import Preprocessor
    client=rt.Client();engine=BaselineEngine(client,Preprocessor())
    results=[]
    for name in methods:
        method=EXTERNAL[name]
        for i,row in enumerate(rows,1):
            path=out/'external'/method/(row['question_id']+'.json')
            if path.exists() and not replay:
                result=json.loads(path.read_text(encoding='utf8'))
                if result['input_hash']!=rt.digest(row):raise ValueError('Changed question')
            else:
                result=engine.one(row,method);result['input_hash']=rt.digest(row)
                if replay:
                    previous=json.loads(path.read_text(encoding='utf8'))
                    if canonical(result)!=canonical(previous):raise ValueError('External replay differs:'+row['question_id'])
                else:rt.save(path,result)
            results.append(result);print(name,i,len(rows),result['status'],flush=True)
    return results


def canonical(value):
    if isinstance(value,dict):return {k:canonical(v) for k,v in value.items() if k not in ('cache_hit','wall_seconds')}
    if isinstance(value,list):return [canonical(x) for x in value]
    return value


async def run_truthful(rows,out,replay):
    import runtime as rt
    path=ROOT/'third_party/TruthfulRAG'
    sys.path[:0]=[str(path),str(path/'truthfulrag')]
    import truthful_adapter as tr
    tr.ROOT=ROOT;tr.RUN=out/'truthful'
    class Transport:
        def __init__(self):self.client=rt.Client()
        async def call(self,prompt,system_prompt=None,history_messages=None,**kwargs):
            messages=([dict(role='system',content=system_prompt)] if system_prompt else [])+(history_messages or [])+[dict(role='user',content=prompt)]
            extra={k:kwargs[k] for k in ('logprobs','top_logprobs','response_format') if k in kwargs}
            result=await asyncio.to_thread(self.client.request,messages,kwargs.get('max_tokens',1000),False,1.05,**extra)
            tr.CURRENT.get()['requests'].append(dict(key=result['key'],stage=tr.STAGE.get(),cache_hit=result['cache_hit'],finish_reason=result['finish_reason'],usage=result['usage'],seconds=result['latency_seconds']))
            if kwargs.get('logprobs'):
                content=result['response']['choices'][0].get('logprobs',{}).get('content')
                if not content:raise ValueError('Missing entropy logprobs')
                return [x['top_logprobs'] for x in content]
            return result['text'].strip()
    tr.Transport=Transport
    results=[];exp=None
    for i,row in enumerate(rows,1):
        path=tr.RUN/'outputs'/row['question_id']/'prediction.json'
        if path.exists():
            result=json.loads(path.read_text(encoding='utf8'))
            if result['input_hash']!=tr.digest(row):raise ValueError('Changed Truthful input')
        else:
            if replay:raise ValueError('Missing saved Truthful graph/output')
            if exp is None:exp=tr.Experiment()
            result=await exp.one(row)
        results.append(result);print('truthful',i,len(rows),result['status'],flush=True)
    return results


def run_teammate(rows,methods,out,replay):
    import runtime as rt
    import teammate_adapter as adapter
    pipeline=adapter.load_pipeline()
    results=[]
    for method in methods:
        for i,row in enumerate(rows,1):
            path=out/'teammate'/method/(row['question_id']+'.json')
            if path.exists() and not replay:result=json.loads(path.read_text(encoding='utf8'))
            else:
                result=dict(question_id=row['question_id'],method=method,accepted_answers=[],status='pending')
                try:
                    value=adapter.compute(pipeline,adapter.Client(),row,method)
                    result.update(value)
                    if result['status']=='abstained':result['status']='abstain'
                except Exception as exc:result.update(status='error',error=repr(exc))
                if replay:
                    if canonical(result)!=canonical(json.loads(path.read_text(encoding='utf8'))):raise ValueError('Teammate replay differs')
                else:rt.save(path,result)
            results.append(result);print(method,i,len(rows),result['status'],flush=True)
    return results


def execute(args):
    import runtime as rt
    out=Path(args.output).resolve()
    if out==ROOT or out.is_relative_to(ROOT/'data') or out.is_relative_to(LIB) or out.is_relative_to(ROOT/'third_party'):
        raise ValueError('Use a separate output folder')
    config=json.loads(Path(args.config).read_text(encoding='utf8'))
    required={'model','revision','tokenizer','base_url','max_model_len','thinking'}
    if set(config)!=required:raise ValueError('Configuration fields must be:'+','.join(sorted(required)))
    if type(config['thinking']) is not bool or config['max_model_len']<1024:raise ValueError('Invalid thinking/context configuration')
    if not config['revision'] or 'REPLACE' in config['revision']:raise ValueError('Set the actual model checkpoint revision')
    names=list(OURS)+list(EXTERNAL) if args.methods=='all' else list(OURS) if args.methods=='ours' else list(EXTERNAL) if args.methods=='external' else args.methods.split(',')
    if not names or len(set(names))!=len(names) or set(names)-set(OURS|EXTERNAL|TEAM):raise ValueError('Unknown or duplicate methods')
    rows=rows_for(args.dataset,args.limit)
    source_hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for folder in [ROOT,LIB,LIB/'src'] for p in folder.glob('*.py')}
    source_hashes.update({str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for folder in [LIB/'planning',LIB/'configs',LIB/'upstream',ROOT/'third_party'] for p in folder.rglob('*') if p.is_file() and p.suffix in ['.py','.json','.txt']})
    identity=dict(config=config,methods=names,input_hash=rt.digest(rows),source_hashes=source_hashes)
    manifest=out/'experiment.json'
    if manifest.exists() and json.loads(manifest.read_text(encoding='utf8'))!=identity:raise ValueError('Use a new output folder for changed model,methods,inputs or source')
    if args.replay and not manifest.exists():raise ValueError('Replay requires an existing experiment')
    if not args.replay:rt.save(manifest,identity)
    if not args.replay:rt.save(out/'selected_questions.json',rows)
    rt.CONFIG=config;rt.OUTPUT=out;rt.PROTOCOL=rt.digest(identity);rt.REPLAY=args.replay
    import tempfile
    scratch=tempfile.TemporaryDirectory(prefix='replay-',dir=out) if args.replay else None
    workout=Path(scratch.name) if scratch else out
    os.environ.update(SIX_METHOD_ROOT=str(workout/'ours'),QA_NLP_MODELS=str(ROOT/'models'),NLTK_DATA=str(LIB/'assets/nltk'),TOKENIZERS_PARALLELISM='false',TIKTOKEN_CACHE_DIR=str(ROOT/'assets/tiktoken'),COSINE_THRESHOLD='0.2',TOP_K='10')
    result=[]
    selected=[m for m in names if m in OURS]
    if selected:result+=run_ours(rows,selected,out,args.workers,args.replay,workout)
    selected=[m for m in names if m in EXTERNAL and m!='truthful']
    if selected:result+=run_engine(rows,selected,out,args.replay)
    if 'truthful' in names:result+=asyncio.run(run_truthful(rows,out,args.replay))
    selected=[m for m in names if m in TEAM]
    if selected:result+=run_teammate(rows,selected,out,args.replay)
    expected=len(rows)*len(names)
    if len(result)!=expected:raise ValueError('Missing predictions')
    raw_files={str(p.relative_to(out)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (out/'requests').glob('*.json')}
    if args.replay:
        if raw_files!=json.loads((out/'request_hashes.json').read_text(encoding='utf8')):raise ValueError('Raw requests or responses changed')
    else:rt.save(out/'request_hashes.json',raw_files)
    if scratch:scratch.cleanup()
    if not args.replay:rt.save(out/'predictions.json',result)
    elif canonical(result)!=canonical(json.loads((out/'predictions.json').read_text(encoding='utf8'))):raise ValueError('Combined replay differs')
    rt.save(out/('replay_check.json' if args.replay else 'finished.json'),dict(questions=len(rows),methods=names,predictions=len(result),failures=sum(x['status'] in ['error','parse_error'] for x in result),truthful_replay='Saved graph/output plus raw request hashes;not graph regeneration'))
    if all(x['status'] in ['error','parse_error'] for x in result):raise RuntimeError('Every prediction failed;inspect outputs')
    print('Saved:',out/'predictions.json')


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    sub.add_parser('list');sub.add_parser('verify')
    s=sub.add_parser('score');s.add_argument('--output',required=True)
    r=sub.add_parser('run');r.add_argument('--config',required=True);r.add_argument('--output',required=True);r.add_argument('--methods',default='all');r.add_argument('--dataset',choices=['all','RAMDocs','RGB','ConflictBank-500'],default='all');r.add_argument('--limit',type=int);r.add_argument('--workers',type=int,default=1);r.add_argument('--replay',action='store_true')
    args=p.parse_args()
    if args.command=='list':
        print('Project:',','.join(OURS));print('External:',','.join(EXTERNAL));print('Additional evidence-map:',','.join(TEAM));print('SPARK/SFT: extensions/spark (fixed checkpoints)')
    elif args.command=='verify':
        import package_check;package_check.main()
    elif args.command=='score':
        import score_local;score_local.main(Path(args.output).resolve())
    else:
        if args.workers<1:raise ValueError('workers must be positive')
        execute(args)


if __name__=='__main__':
    if os.environ.get('PYTHONHASHSEED')!='576':
        env=os.environ.copy();env['PYTHONHASHSEED']='576'
        os.execvpe(sys.executable,[sys.executable,str(Path(__file__).resolve()),*sys.argv[1:]],env)
    main()
