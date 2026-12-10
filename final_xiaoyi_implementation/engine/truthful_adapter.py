"""Label-free TruthfulRAG adaptation; fixed32-token entropy probes, fresh graphs."""
import asyncio,contextvars,functools,hashlib,json,time,traceback,os
from pathlib import Path
import torch
from transformers import AutoModel,AutoTokenizer
from truthfulrag import TruthfulRAG
import truthfulrag.modules as modules
from truthfulrag.llm.backend import LLMBackend
from truthfulrag.llm.hf import hf_embed
from truthfulrag.utils import EmbeddingFunc
from truthfulrag.prompts import PromptGenerator
from answer_format import SCHEMA,parse
from prompt_parts import CONTRACT
CURRENT=contextvars.ContextVar('current')
STAGE=contextvars.ContextVar('stage',default='unknown')
ROOT=Path(__file__).resolve().parent
MODEL_ROOT=Path(os.environ.get("QA_NLP_MODELS",ROOT/"models"))
SERVED_MODEL=os.environ.get("QA_SERVED_MODEL","nlp576-qwen7b")
RUN=None
Transport=None
def digest(obj):return hashlib.sha256(json.dumps(obj,ensure_ascii=False,sort_keys=True).encode()).hexdigest()
def write(path,obj):
 path.parent.mkdir(parents=True,exist_ok=True)
 path.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
def backend_class(transport):
    class AuditedBackend(LLMBackend):
        def __init__(self, backend_type, model_name, **config):
            assert backend_type == 'openai'
            self.backend_type = backend_type
            self.model_name = model_name
            self.backend_config = config
            self.default_sampling_params = {'max_tokens':1000,'top_p':1.0}
            self.complete_fn = transport.call
    return AuditedBackend

class Experiment:
    def __init__(self):
        self.transport = Transport()
        modules.LLMBackend = backend_class(self.transport)
        # The upstream constructors here are unused, but cache them without changing their behavior.
        modules.SentenceTransformer = functools.lru_cache(maxsize=1)(functools.partial(modules.SentenceTransformer, device='cpu'))
        self.encoder_tokenizer = AutoTokenizer.from_pretrained(MODEL_ROOT/'all-MiniLM-L6-v2',local_files_only=True)
        self.encoder = AutoModel.from_pretrained(MODEL_ROOT/'all-MiniLM-L6-v2',local_files_only=True).eval()
        # A closure survives upstream dataclasses.asdict without deep-copying HTTP locks.
        self.embedding = EmbeddingFunc(384,1000,lambda texts: self.embed(texts))

    async def embed(self,texts):
        # Match upstream unmasked mean pooling exactly; do not substitute SentenceTransformer pooling.
        return await hf_embed(texts,self.encoder_tokenizer,self.encoder)

    async def one(self,row,pilot=False):
        assert set(row)=={'question_id','question','documents'}
        assert all(set(d)=={'doc_id','text'} for d in row['documents'])
        qid=row['question_id']
        directory=RUN/('pilot' if pilot else 'outputs')/qid
        out_path=directory/'prediction.json'
        if out_path.exists():
            old=json.loads(out_path.read_text())
            assert old['input_hash']==digest(row)
            return old
        output={'question_id':qid,'method':'truthfulrag_label_free','input_hash':digest(row),'status':'pending','accepted_answers':[],'requests':[]}
        CURRENT.set(output)
        start=time.time()
        directory.mkdir(parents=True,exist_ok=True)
        sample={'id':qid,'question':row['question'],'context':'\n'.join(f'Document {i}: {d["text"]}' for i,d in enumerate(row['documents'],1))}
        # A separate graph for every question prevents cross-question contamination.
        try:
            rag=TruthfulRAG(dataset=[],backend_type='openai',model_name=SERVED_MODEL,similarity_model=str(MODEL_ROOT/'all-MiniLM-L6-v2'),threshold=1,embedding_func=self.embedding,working_dir=str(directory/'graph'),output_dir=str(directory))
            STAGE.set('graph')
            await rag.make_knowledge_graph(sample)
            STAGE.set('retrieve')
            elements=await rag.knowledge_graph_retrieve(sample)
            if not isinstance(elements,list) or any(not isinstance(e,str) for e in elements):
                raise ValueError('Invalid graph retrieval output')
            output['retrieved_elements']=elements
            STAGE.set('entropy')
            filtered=await rag.entropy_based_filter(sample=sample,elements=elements[:30],threshold=1)
            filtered=filtered[:10]
            output['filtered_elements']=filtered
            pg=PromptGenerator(llm_type='openai',task='qa-cot')
            prompt=pg.generate_qa_prompt_normal_cot(context=sample['context'],question=sample['question'],facts='\n\n'.join(filtered)) + CONTRACT
            STAGE.set('final')
            raw=await self.transport.call(prompt,system_prompt=pg.system_prompt,max_tokens=1024,response_format={'type':'json_schema','json_schema':{'name':'decision','schema':SCHEMA}})
            output['raw_output']=raw
            try:
                output['accepted_answers']=parse(raw)
                output['status']='answered' if output['accepted_answers'] else 'abstain'
            except (ValueError,TypeError):
                output['status']='parse_error'
        except Exception as exc:
            output.update(status='error',error=str(exc),traceback=traceback.format_exc())
        output['wall_seconds']=time.time()-start
        write(out_path,output)
        return output
