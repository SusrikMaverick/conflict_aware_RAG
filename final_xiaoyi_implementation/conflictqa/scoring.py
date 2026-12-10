"""Rescore accepted saved predictions with the unchanged project metrics."""
import csv
import sys
from collections import defaultdict
from .common import ROOT,read,save,fresh_output,selected_inputs,MAIN,CONTROLS,ROUTES,methods,profiles

def score_records(records,labels):
    # Import only CPU, standard-library scorer modules. No generation dependency.
    sys.path[:0]=[str(ROOT/'engine/library'),str(ROOT/'engine')]
    from evaluation import score
    from precision_recall import exact_pr
    seen=set();per=[];groups=defaultdict(list)
    for r in records:
        if not isinstance(r,dict) or not {'question_id','method','status','accepted_answers'}<=set(r):raise ValueError('Malformed prediction record')
        q=r['question_id'];m=r['method']
        if not isinstance(q,str) or not isinstance(m,str):raise ValueError('Prediction question/method must be strings')
        pair=(q,m)
        if pair in seen or q not in labels:raise ValueError('Duplicate or unknown prediction: '+str(pair))
        seen.add(pair)
        if r['status'] not in {'answered','abstain','error','parse_error'}:raise ValueError('Invalid saved status')
        lab=labels[q]
        if not isinstance(lab,dict) or not isinstance(lab.get('dataset'),str) or not lab['dataset'].strip() or lab['dataset']=='All':raise ValueError('Label dataset must be a nonempty name other than reserved aggregate All')
        row=dict(question_id=q,method=m,dataset=lab['dataset'],**score(r['accepted_answers'],r['status'],lab['groups'],lab['wrong_groups']),**exact_pr(r['accepted_answers'],r['status'],lab['groups']))
        per.append(row);groups[m,lab['dataset']].append(row);groups[m,'All'].append(row)
    summary=[]
    for (m,ds),rs in sorted(groups.items()):
        n=len(rs);tp=sum(r['tp'] for r in rs);pred=sum(r['predicted_count'] for r in rs);gold=sum(r['gold_count'] for r in rs);app=[r['precision'] for r in rs if r['precision'] is not None]
        summary.append(dict(method=m,dataset=ds,n=n,**{k:sum(r[k] for r in rs) for k in ['answer_match','strict_set','labeled_wrong','failed','abstained']},
            **{k+'_pct':100*sum(r[k] for r in rs)/n for k in ['answer_match','strict_set','labeled_wrong']},
            micro_precision_pct=100*tp/pred if pred else None,micro_recall_pct=100*tp/gold,micro_f1_pct=200*tp/(pred+gold),
            macro_precision_nonempty_pct=100*sum(app)/len(app) if app else None,precision_applicable_questions=len(app),macro_recall_pct=100*sum(r['recall'] for r in rs)/n,macro_f1_pct=100*sum(r['f1'] for r in rs)/n))
    return summary,per

def csvwrite(path,rows):
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def run(args):
    if args.run_dir:return score_generated(args)
    if args.labels:raise ValueError('--labels is only used with --run-dir; bundled benchmark labels are fixed')
    out=fresh_output(args.output);names=methods(args.method)
    models=['m12','p14'] if args.model=='all' else [args.model]
    known=profiles()
    for m in models:
        if m not in known:raise ValueError('Unknown model: '+m)
        if not known[m]['saved_score']:raise ValueError('No accepted main-panel saved predictions for model: '+m)
    selected=selected_inputs(args.dataset,args.limit,args.question_id);ids={r['question_id'] for r in selected};labels=read(ROOT/'evaluation/labels.json');outputs={}
    for m in models:
        archive=read(ROOT/'records'/f'{m}.json')
        if archive['model']!=m or archive['revision']!=known[m]['revision']:raise ValueError('Saved prediction/model identity mismatch')
        records=[r for r in archive['records'] if r['question_id'] in ids and r['method'] in {(MAIN|CONTROLS|ROUTES)[n] for n in names}]
        expected={(q,(MAIN|CONTROLS|ROUTES)[n]) for q in ids for n in names}
        if {(r['question_id'],r['method']) for r in records}!=expected or len(records)!=len(expected):raise ValueError('Incomplete saved prediction matrix')
        summary,per=score_records(records,labels);outputs[m]=(summary,per)
    out.mkdir(parents=True)
    for m,(summary,per) in outputs.items():
        dest=out/m;dest.mkdir();csvwrite(dest/'summary.csv',summary);csvwrite(dest/'per_question.csv',per)
    receipt=dict(mode='accepted_saved_prediction_scoring',models=models,questions=len(ids),methods=names,new_model_calls=0,scientific_new_results=False)
    save(out/'Score_Receipt.json',receipt);return receipt


def score_generated(args):
    out=fresh_output(args.output);run=__import__('pathlib').Path(args.run_dir).resolve()
    if out==run or out.is_relative_to(run):raise ValueError('Scoring output must be outside the immutable generated run')
    identity=read(run/'experiment.json');finished=read(run/'finished.json');records=read(run/'predictions.json');inputs=selected_inputs(custom=run/'selected_questions.json')
    from .common import digest
    if identity.get('version')!='current-cli-v1' or digest(inputs)!=identity['inputs_sha256']:raise ValueError('Generated-run identity/input mismatch')
    model=identity['model_key'];revision=identity['config']['revision']
    if args.model not in ['all',model]:raise ValueError('Requested score model differs from generated run')
    if finished['model']!=model or finished['revision']!=revision:raise ValueError('Finished/run model identity mismatch')
    declared=[(MAIN|CONTROLS|ROUTES)[n] for n in identity['methods']]
    if finished['methods']!=declared or finished['questions']!=len(inputs) or finished['predictions']!=len(records):raise ValueError('Generated-run completion matrix mismatch')
    matrix={(r['question_id'],r['method']) for r in records};expected={(r['question_id'],m) for r in inputs for m in declared}
    if matrix!=expected or len(records)!=len(expected):raise ValueError('Incomplete/duplicate generated prediction matrix; missing records cannot disappear from denominators')
    # A benchmark ID alone is not evidence that the generated question/context
    # was the frozen benchmark. Check the whole run before any subset filter.
    if not args.labels:
        frozen={r['question_id']:r for r in read(ROOT/'data/inputs.json')}
        if any(frozen.get(r['question_id'])!=r for r in inputs):raise ValueError('Generated questions/documents differ from the frozen benchmark; supply explicit separate --labels for custom inputs')
    labels=read(args.labels if args.labels else ROOT/'evaluation/labels.json')
    if not isinstance(labels,dict) or any(r['question_id'] not in labels for r in inputs):raise ValueError('Every generated question needs a label entry before dataset/method/limit filtering')
    if any(not isinstance(labels[r['question_id']],dict) or not isinstance(labels[r['question_id']].get('dataset'),str) or not labels[r['question_id']]['dataset'].strip() or labels[r['question_id']]['dataset']=='All' for r in inputs):raise ValueError('Every generated label needs a nonempty dataset other than reserved aggregate All before filtering')
    ids=[r['question_id'] for r in inputs if args.dataset=='all' or labels.get(r['question_id'],{}).get('dataset')==args.dataset]
    if args.question_id:ids=[q for q in ids if q==args.question_id]
    if args.limit is not None:
        if args.limit<1:raise ValueError('--limit must be positive')
        ids=ids[:args.limit]
    if not ids:raise ValueError('No generated questions match selection')
    if any(q not in labels for q in ids):raise ValueError('Custom generated inputs need explicit separate --labels; no labels were used in generation')
    wanted=declared if args.method=='all' else [(MAIN|CONTROLS|ROUTES)[n] for n in methods(args.method)]
    if set(wanted)-set(declared):raise ValueError('Requested method was not generated in this run')
    selected=[r for r in records if r['question_id'] in set(ids) and r['method'] in wanted]
    summary,per=score_records(selected,labels);out.mkdir(parents=True);csvwrite(out/'summary.csv',summary);csvwrite(out/'per_question.csv',per)
    receipt=dict(mode='generated_run_posthoc_scoring',model=model,revision=revision,questions=len(ids),methods=wanted,predictions=len(selected),new_model_calls=0,labels_loaded_only_for_evaluation=True)
    save(out/'Score_Receipt.json',receipt);return receipt
