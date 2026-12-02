"""Create a relocated evaluation copy; never alter the archived index or parsed corpus."""
import argparse,hashlib,json,shutil,xml.etree.ElementTree as ET
from pathlib import Path
from dotenv import dotenv_values
HERE=Path(__file__).resolve().parent
OLD_PARSED='/home/kevin/code/massive-storage/.run/competition_runtime_20261029/inputs/mineru-parsed-300QAs'
OLD_PREPARED='/home/kevin/code/massive-storage/.run/speed_first_build_20261102/gpu188_sourcegraph_full/inputs'
OLD_STORAGE='/home/kevin/code/massive-storage/.run/speed_first_build_20261102/gpu188_sourcegraph_full/benchmarks/measured/storage'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--index',type=Path,required=True);p.add_argument('--parsed-root',type=Path,required=True);p.add_argument('--runtime',type=Path,required=True)
 p.add_argument('--env-file',type=Path);p.add_argument('--ollama-url',default='http://127.0.0.1:11434/v1');p.add_argument('--rerank-url',default='http://127.0.0.1:8002/v1/rerank')
 a=p.parse_args();index=a.index.resolve(strict=True);parsed=a.parsed_root.resolve(strict=True);runtime=a.runtime.resolve()
 if runtime.exists() or runtime.is_relative_to(index) or runtime.is_relative_to(parsed):raise ValueError('Use a new runtime directory outside source assets')
 files=sorted(parsed.rglob('*_content_list.json'));byname={f.stem.removesuffix('_content_list'):f for f in files}
 if not files:raise ValueError('No *_content_list.json under DOC_FILE_PATH: '+str(parsed))
 if len(byname)!=len(files):raise ValueError('Duplicate document names under DOC_FILE_PATH')
 runtime.mkdir(parents=True);target=runtime/'index';shutil.copytree(index,target)
 derived=runtime/'parsed';derived.mkdir();content_map={};image_count=0;missing_images=0
 for name,source in byname.items():
  items=json.loads(source.read_text())
  for item in items:
   for key in ['img_path','image_path']:
    if not item.get(key):continue
    raw=Path(str(item[key]).replace('\\','/'))
    options=[source.parent/raw,parsed.parent/raw,parsed/raw,source.parent/'images'/raw.name]
    found=next((x.resolve() for x in options if x.is_file()),None)
    if found is None:missing_images+=1;continue
    item[key]=str(found);image_count+=1
  dst=derived/name/'auto'/source.name;dst.parent.mkdir(parents=True);dst.write_text(json.dumps(items,ensure_ascii=False))
  content_map[source.name]=str(dst)
 # An index rebuilt elsewhere records its own build-time locations beside the vectors.
 moved=[(OLD_PARSED,str(parsed)),(OLD_PREPARED,str(derived)),(OLD_STORAGE,str(target))]
 relocation=index/'relocation.json'
 if relocation.is_file():
  old=json.loads(relocation.read_text())
  moved=[(old['parsed'],str(parsed)),(old['prepared'],str(derived)),(old['storage'],str(target))]+moved
 def text(s):
  if s.endswith('_content_list.json') and Path(s).name in content_map:return content_map[Path(s).name]
  for before,after in moved:s=s.replace(before,after)
  return s
 def walk(v):
  if isinstance(v,str):return text(v)
  if isinstance(v,list):return [walk(x) for x in v]
  if isinstance(v,dict):return {k:(x if k in ['matrix','vector'] else walk(x)) for k,x in v.items()}
  return v
 vectors={}
 for file in target.glob('*.json'):
  if file.name=='kv_store_llm_response_cache.json':file.write_text('{}');continue
  value=json.loads(file.read_text())
  if file.name.startswith('vdb_'):
   vectors[file.name]=dict(matrix_sha256=hashlib.sha256(value['matrix'].encode()).hexdigest(),ids=[r['__id__'] for r in value['data']])
  relocated=walk(value)
  if file.name in vectors:
   assert vectors[file.name]['matrix_sha256']==hashlib.sha256(relocated['matrix'].encode()).hexdigest()
   assert vectors[file.name]['ids']==[r['__id__'] for r in relocated['data']]
  file.write_text(json.dumps(relocated,ensure_ascii=False,separators=(',',':')))
 for file in (target/'structural_source_inventory').glob('*.json'):
  file.write_text(json.dumps(walk(json.loads(file.read_text())),ensure_ascii=False))
 graph=target/'graph_chunk_entity_relation.graphml';tree=ET.parse(graph)
 for node in tree.iter():
  if node.text:node.text=text(node.text)
  if node.tail:node.tail=text(node.tail)
  for key,value in list(node.attrib.items()):node.attrib[key]=text(value)
 tree.write(graph,encoding='utf-8',xml_declaration=True)
 for file in target.glob('structured_evidence_index*.gz'):file.unlink()
 env={k:v for k,v in dotenv_values(a.env_file or (HERE/'.env')).items() if v is not None}
 for key,value in list(env.items()):
  if value.startswith(('/home/kevin/','/mnt/d/storage/')):env[key]=str(runtime/'unused_legacy_paths'/key.lower())
 env.update(RAG_STORAGE=str(target),DOC_FILE_PATH=str(parsed),PARSER_OUTPUT_DIR=str(derived),BENCH_QUERIES='',LOG_DIR=str(runtime/'logs'),QUERY_CLOUD_RECORD_DIR=str(runtime/'cloud_calls'),QUERY_PDF_PAGE_CACHE_DIR=str(runtime/'page_cache'),QUERY_STRUCTURED_EVIDENCE_CACHE_PATH=str(runtime/'structured_cache/index.json.gz'))
 for key in ['LLM_BINDING_HOST','VLLM_BINDING_HOST','EMBEDDING_BINDING_HOST']:env[key]=a.ollama_url
 env['RERANK_ENDPOINT']=a.rerank_url
 profile=runtime/'profile.env';profile.write_text('\n'.join(k+'='+json.dumps(v,ensure_ascii=False) for k,v in env.items())+'\n')
 report=dict(runtime=str(runtime),index=str(target),parsed=str(derived),profile=str(profile),source_root=str(HERE),documents=len(byname),missing_images=missing_images,image_references_resolved=image_count,vector_matrix_and_ids_preserved=vectors,old_answers_not_copied=True,cache_policy='Fresh runtime per evaluation; original response cache cleared and structured cache rebuilt using fixed source v4; normal within-run cache behavior retained.')
 (runtime/'paths.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
 print(json.dumps(dict(prepared=True,runtime=str(runtime),documents=len(byname),images=image_count,missing_images=missing_images,model_calls=0),ensure_ascii=False))
if __name__=='__main__':main()
