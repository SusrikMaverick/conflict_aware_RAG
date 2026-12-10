"""Static local resource completeness checks; never load or download a model."""
import json
from pathlib import Path

def _nonempty(path):
    return path.is_file() and path.stat().st_size>0

def _object(path,issues):
    if not _nonempty(path):
        issues.append('Missing or empty local resource: '+str(path));return {}
    try:
        value=json.loads(path.read_text(encoding='utf-8'))
        if not isinstance(value,dict):raise ValueError('JSON object required')
        return value
    except (ValueError,UnicodeError,OSError) as exc:
        issues.append('Invalid local resource JSON: '+str(path)+' ('+str(exc)+')');return {}

def tokenizer_issues(directory,label='tokenizer'):
    root=Path(directory).expanduser() if directory else None;issues=[]
    if root is None or not root.is_dir():return ['Missing local '+label+' directory: '+str(directory)]
    config={};tc={}
    if (root/'config.json').exists():config=_object(root/'config.json',issues)
    if (root/'tokenizer_config.json').exists():tc=_object(root/'tokenizer_config.json',issues)
    if not (isinstance(config.get('model_type'),str) and config['model_type'].strip()) and not (isinstance(tc.get('tokenizer_class'),str) and tc['tokenizer_class'].strip()):
        issues.append('Local '+label+' needs config.json model_type or tokenizer_config.json tokenizer_class: '+str(root))
    fast=root/'tokenizer.json';has_vocab=False
    if fast.exists():
        value=_object(fast,issues)
        if not isinstance(value.get('model'),dict) or not isinstance(value['model'].get('type'),str):issues.append('Local tokenizer.json lacks a serialized model: '+str(fast))
        else:has_vocab=True
    has_vocab=has_vocab or (_nonempty(root/'vocab.json') and _nonempty(root/'merges.txt')) or any(_nonempty(root/n) for n in ['vocab.txt','spiece.model','tokenizer.model','sentencepiece.bpe.model'])
    if not has_vocab:issues.append('Local '+label+' lacks tokenizer.json or complete vocabulary/SentencePiece files: '+str(root))
    return issues

def encoder_issues(directory,name):
    root=Path(directory).expanduser()/name if directory else None
    if root is None or not root.is_dir():return ['Missing local encoder snapshot: '+name]
    issues=tokenizer_issues(root,'encoder tokenizer');config=_object(root/'config.json',issues)
    if not isinstance(config.get('model_type'),str) or not config['model_type'].strip():issues.append('Encoder config.json needs model_type: '+str(root))
    if any(_nonempty(root/n) for n in ['model.safetensors','pytorch_model.bin']):return issues
    indexes=[root/n for n in ['model.safetensors.index.json','pytorch_model.bin.index.json'] if (root/n).exists()]
    if not indexes:return issues+['Local encoder lacks weights or a sharded weight index: '+str(root)]
    for index in indexes:
        value=_object(index,issues);mapping=value.get('weight_map')
        if not isinstance(mapping,dict) or not mapping or any(not isinstance(v,str) or not v for v in mapping.values()):
            issues.append('Invalid encoder weight_map: '+str(index));continue
        for shard in set(mapping.values()):
            candidate=(root/shard).resolve()
            if not candidate.is_relative_to(root.resolve()) or not _nonempty(candidate):issues.append('Missing/unsafe encoder weight shard: '+shard)
    return issues
