"""Start the query server.

With --state-dir/--limit-micro-rmb the final answer uses the budgeted cloud model
(the evaluated configuration). Without them the server still starts: it answers
with the OpenAI-compatible LLM/VLM, embedding and rerank services named in the
caller's DOTENV_FILE (the official test flow), and no private credential is needed.
The index served is RAG_STORAGE and the corpus is DOC_FILE_PATH from that env file;
a relocated runtime copy is prepared automatically (the index itself is not modified).
"""
import hashlib,argparse,fcntl,importlib.util,json,os,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--runtime',type=Path)
 p.add_argument('--state-dir',type=Path)
 p.add_argument('--limit-micro-rmb',type=int)
 p.add_argument('--check',action='store_true')
 a=p.parse_args();a.runtime_given=a.runtime is not None
 if (a.state_dir is None)!=(a.limit_micro_rmb is None):raise ValueError('--state-dir and --limit-micro-rmb must be given together.')
 from dotenv import dotenv_values,load_dotenv
 # Service endpoints supplied by the caller (official flow: DOTENV_FILE=.env) are read
 # before this process switches to the runtime profile.
 caller_env=os.environ.get('DOTENV_FILE','')
 caller=dotenv_values(caller_env) if caller_env and Path(caller_env).is_file() else {}
 # Index and corpus come from the caller's env file (official flow: RAG_STORAGE / DOC_FILE_PATH),
 # so a freshly built index is always the one that is served.
 if not caller_env:
  caller_env=str(ROOT/'.env');caller=dotenv_values(caller_env) if Path(caller_env).is_file() else {}
 index=Path(caller.get('RAG_STORAGE') or (ROOT/'RAG_STORAGE'))
 index=(index if index.is_absolute() else (Path.cwd()/index)).resolve()
 if not (index/'vdb_chunks.json').is_file():
  bundled=(ROOT/'RAG_STORAGE').resolve()
  if not (bundled/'vdb_chunks.json').is_file():raise FileNotFoundError('RAG_STORAGE has no built index (vdb_chunks.json): '+str(index))
  print(json.dumps({'warning':'RAG_STORAGE has no built index; serving the bundled index','requested':str(index),'index':str(bundled)}),flush=True)
  index=bundled
 parsed=Path(caller.get('DOC_FILE_PATH') or (ROOT/'mineru-parsed'))
 parsed=(parsed if parsed.is_absolute() else (Path.cwd()/parsed)).resolve()
 if a.runtime_given:
  runtime=a.runtime.resolve()
 else:
  status=index/'kv_store_doc_status.json'
  key=hashlib.sha1('|'.join([str(index),str(status.stat().st_mtime_ns) if status.is_file() else '',str(parsed)]).encode()).hexdigest()[:12]
  runtime=(ROOT/'runtime'/key).resolve()
 if not (runtime/'profile.env').is_file():
  if runtime.exists():raise ValueError('Runtime directory exists without profile.env: '+str(runtime))
  print(json.dumps({'auto_prepare_runtime':str(runtime),'index':str(index),'parsed':str(parsed)}),flush=True)
  subprocess.run([sys.executable,str(ROOT/'prepare_runtime.py'),'--index',str(index),'--parsed-root',str(parsed),'--runtime',str(runtime),'--env-file',caller_env],check=True,cwd=str(ROOT))
 state=a.state_dir.resolve(strict=True) if a.state_dir else None
 profile=runtime/'profile.env'
 settings=dotenv_values(profile)
 for name in ['RAG_STORAGE','DOC_FILE_PATH','PARSER_OUTPUT_DIR']:
  if not Path(settings[name]).is_dir():raise ValueError('Missing runtime path: '+name)
 if state is not None:
  ledger_path=state/'shared_budget.json'
  if not ledger_path.is_file():raise ValueError('Existing shared_budget.json required; no ledger will be created.')
  ledger=json.loads(ledger_path.read_text())
  if not 0<a.limit_micro_rmb==ledger['limit_micro_rmb']:raise ValueError('Explicit cap must equal the existing authorized ledger cap.')
  if ledger['charged_or_reserved_micro_rmb']>a.limit_micro_rmb:raise ValueError('Existing ledger has no authorized balance.')
  if any(x.get('state')=='pending' for x in ledger.get('events',[])):raise ValueError('Existing ledger contains a pending request.')
 os.chdir(ROOT);sys.path.insert(0,str(ROOT))
 if state is None:
  # Local-model mode: no private credential, no cloud request, caller's services.
  # The server re-reads DOTENV_FILE itself, so the effective values go into a derived profile file.
  local={k:v for k,v in settings.items() if v is not None}
  local.update(QUERY_CLOUD_GENERATION='false',QUERY_CLOUD_VERIFY_VISUAL='false')
  # Keep the whole prompt inside a 50k-token local VLM context: retrieved context, raw evidence and at most six images.
  local.update(QUERY_MAX_TOTAL_TOKENS='20000',QUERY_STRUCTURED_EVIDENCE_MAX_CHARS='12000',QUERY_RAW_TEXT_MAX_CHARS='9000',QUERY_RAW_TEXT_MAX_PAGES='4',QUERY_RAW_TEXT_PER_PAGE='3000',QUERY_MAX_VLM_IMAGES='6')
  for key in ['LLM_BINDING_HOST','LLM_MODEL','LLM_MODEL_API_KEY','VLLM_BINDING_HOST','VLLM_MODEL','VLLM_MODEL_API_KEY','EMBEDDING_BINDING_HOST','EMBEDDING_MODEL','EMBEDDING_MODEL_API_KEY','RERANK_ENDPOINT','RERANK_MODEL','RERANK_API_KEY','RERANK_TOP_N','RAG_IP','RAG_PORT','RAG_BINDING_HOST','LOG_DIR','QUERY_LOCAL_ANSWER_RULES','QUERY_MAX_TOKENS','QUERY_MAX_VLM_IMAGES','QUERY_MAX_TOTAL_TOKENS','QUERY_STRUCTURED_EVIDENCE_MAX_CHARS','QUERY_RAW_TEXT_MAX_CHARS','QUERY_DETERMINISTIC_KEYWORDS']:
   if caller.get(key):local[key]=caller[key]
  profile=runtime/'profile.local.env'
  profile.write_text('\n'.join(k+'='+json.dumps(v,ensure_ascii=False) for k,v in local.items())+'\n')
 os.environ['DOTENV_FILE']=str(profile);os.environ['TIKTOKEN_CACHE_DIR']=str(ROOT/'tiktoken_cache');os.environ['SUBMISSION_RUNTIME_READY']='1'
 load_dotenv(profile,override=True)
 from scripts import bailian_api as api
 if state is not None:
  from local_services import cloud_generation as cloud
  assert Path(api.__file__).resolve().is_relative_to(ROOT) and Path(cloud.__file__).resolve().is_relative_to(ROOT)
  api.STATE_DIR=state;api.CREDENTIALS=state/'credentials.json';cloud.AUTHORIZED_LIMIT_MICRO_RMB=a.limit_micro_rmb
  api.load_credentials() # Local validation only; never print the credential.
 from local_services.streaming_vector_loader import install
 install(runtime/'vector_cache')
 server_path=ROOT/'rag-anything-experiments/rag_scripts/rag_uvicorn_server_vllm.py'
 sys.path.insert(0,str(server_path.parent))
 spec=importlib.util.spec_from_file_location('submission188_query_server',server_path)
 server=importlib.util.module_from_spec(spec);sys.modules[spec.name]=server;spec.loader.exec_module(server)
 if a.check:
  print(json.dumps({'ready':True,'mode':'cloud' if state is not None else 'local_models','model':api.MODEL if state is not None else os.getenv('VLLM_MODEL'),'network_calls':0,'ledger_modified':False}));return
 with ((state or runtime)/'competition_evaluation.lock').open('a+') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  Path(os.getenv('LOG_DIR') or '.').mkdir(parents=True,exist_ok=True)
  server.configure_logging()
  import uvicorn
  uvicorn.run(server.app,host=os.getenv('RAG_IP','127.0.0.1'),port=int(os.getenv('RAG_PORT','8080')),workers=1,reload=False)
if __name__=='__main__':main()
