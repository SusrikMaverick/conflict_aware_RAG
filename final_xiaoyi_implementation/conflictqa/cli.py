"""One entry point for registry, cached demonstration, scoring and fresh workflows."""
import argparse
import json
import subprocess
import sys
from pathlib import Path
from .common import ROOT,MAIN,CONTROLS,ROUTES,DATASETS,read,save,profiles,fresh_output

def demo(args):
    registry=profiles()
    if args.model not in registry:raise ValueError('Unknown model: '+args.model)
    if not registry[args.model]['cached_demo']:raise ValueError('Cached demo exists only for qwen35_35b; no cross-model fallback')
    index=read(ROOT/'cached_demo/evaluation/Evaluation_Index.json')
    chosen=[x for x in index if (args.dataset=='all' or x['dataset']==args.dataset) and (not args.question_id or x['question_id']==args.question_id)]
    if args.limit is not None:
        if args.limit<1:raise ValueError('--limit must be positive')
        chosen=chosen[:args.limit]
    if not chosen:raise ValueError('No cached question matches selection')
    cache_methods={'all':['complete_routes','quote_route','memory_copy'],'complete_routes':['complete_routes'],'quote_route':['quote_route'],'memory_cards':['memory_copy'],'memory_copy':['memory_copy']}
    if args.method not in cache_methods:raise ValueError('Demo methods: all, quote_route, complete_routes, memory_cards')
    if not args.output:
        from datetime import datetime,timezone
        import uuid
        args.output=str(ROOT.parent/'outputs'/('demo-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid.uuid4().hex[:8]))
    out=fresh_output(args.output)
    entry=ROOT/'cached_demo/run.py'
    subprocess.run([sys.executable,'-B','-S',str(entry),'replay','--output',str(out)],check=True)
    subprocess.run([sys.executable,'-B','-S',str(entry),'verify','--output',str(out)],check=True)
    mapping={r['record_index']:r for r in chosen};wanted=cache_methods[args.method]
    shown=[dict(question_id=mapping[r['record_index']]['question_id'],dataset=mapping[r['record_index']]['dataset'],**r) for r in read(out/'predictions_opaque.json') if r['record_index'] in mapping and r['method'] in wanted]
    save(out/'Selected_Demo.json',shown)
    return dict(mode='cached_selector_replay',model=args.model,replayed_questions=60,replayed_records=180,displayed_records=len(shown),new_model_calls=0,fallback_records=3,selected=shown if args.question_id else str(out/'Selected_Demo.json'))

def verify(args):
    import hashlib
    m=read(ROOT/'MANIFEST.json')
    for rel,sha in m['files'].items():
        p=(ROOT/rel).resolve()
        if not p.is_relative_to(ROOT) or not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest()!=sha:raise ValueError('Integrity mismatch: '+rel)
    return {'verified_files':len(m['files']),'network_calls':0}

def parser():
    p=argparse.ArgumentParser(description='Current ConflictQA: cached demo, accepted CPU scores, and selectable fresh workflows.')
    sub=p.add_subparsers(dest='command',required=True)
    sub.add_parser('list',help='Show models, main methods and capability boundaries')
    sub.add_parser('verify',help='Verify packaged file fingerprints offline')
    for command in ['demo','score','generate']:
        q=sub.add_parser(command,help={'demo':'Run cached 60-question selectors; no model calls','score':'Rescore accepted saved main-panel predictions','generate':'Run current methods against an already running backend'}[command])
        q.add_argument('--model',default='qwen35_35b' if command=='demo' else 'all' if command=='score' else None,required=command=='generate')
        q.add_argument('--method',default='all' if command!='generate' else 'plain',help='One method or comma-separated methods; all selects the 13 main configurations')
        q.add_argument('--dataset',choices=DATASETS,default='all');q.add_argument('--limit',type=int);q.add_argument('--question-id');q.add_argument('--output',required=command=='score',help='New output directory; demo defaults to a unique sibling outputs directory')
        if command=='score':
            q.add_argument('--run-dir',help='Score a completed generated run using its own exact question/method/model manifest')
            q.add_argument('--labels',help='Optional separate labels JSON for custom inputs; evaluation only')
        if command=='generate':
            q.add_argument('--base-url',help='Explicit already-running service URL ending /v1; no server is launched')
            q.add_argument('--tokenizer-dir',help='Existing local exact tokenizer snapshot for vLLM')
            q.add_argument('--encoder-dir',help='Existing directory containing pinned CPU encoder snapshots')
            q.add_argument('--model-config',help='Explicit JSON identity for --model custom')
            q.add_argument('--input',help='Custom gold-free questions JSON')
            q.add_argument('--dry-run',action='store_true',help='Plan dependency closure; zero imports of ML models, HTTP or writes')
            q.add_argument('--logprobs',action='store_true',help='Attest backend supports top-logprob requests required by Truthful')
            q.add_argument('--max-calls',type=int,default=1000,help='Finite logical model-request bound (default: 1000) for fresh generation')
            q.add_argument('--wall-seconds',type=float,default=1800,help='Finite whole-run wall limit in seconds (default: 1800) for fresh generation')
    return p

def main(argv=None):
    args=parser().parse_args(argv)
    try:
        if args.command=='list':result={'models':profiles(),'main_methods':MAIN,'matched_controls':CONTROLS,'additional_routes':ROUTES,'fresh_status':'Implemented dispatch; local protocol tests only, no fresh GPU certification','demo':'qwen35_35b cached60; other model caches rejected','score':'m12 and p14 accepted current13 full1100 saved outputs'}
        elif args.command=='demo':result=demo(args)
        elif args.command=='verify':result=verify(args)
        elif args.command=='score':
            from .scoring import run
            result=run(args)
        else:
            from .generation import plan,execute
            result=plan(args) if args.dry_run else execute(args)
        print(json.dumps(result,ensure_ascii=False,indent=2));return 0
    except (ValueError,RuntimeError,OSError,ImportError,KeyError) as exc:
        print('Error: '+str(exc),file=sys.stderr);return 2
    except subprocess.CalledProcessError as exc:
        print('Error: cached replay/verification failed; preserved output: '+str(exc),file=sys.stderr);return 2
