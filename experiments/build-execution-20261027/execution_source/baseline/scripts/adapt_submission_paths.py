"""Relocate copied submission data only; never sends an API request."""
import argparse, gzip, json, os
from pathlib import Path
BASE=Path(__file__).resolve().parents[1]
PREFIXES=[('/mnt/d/storage/massive-storage-runtime/mineru-parsed',str((BASE/'mineru-parsed').resolve()).replace('\\','/')),('/mnt/d/storage/mineru-parsed',str((BASE/'mineru-parsed').resolve()).replace('\\','/')),('D:/storage/massive-storage-runtime/mineru-parsed',str((BASE/'mineru-parsed').resolve()).replace('\\','/')),('D:/storage/mineru-parsed',str((BASE/'mineru-parsed').resolve()).replace('\\','/')),(r'D:\storage\massive-storage-runtime\mineru-parsed',str((BASE/'mineru-parsed').resolve()).replace('\\','/')),(r'D:\storage\mineru-parsed',str((BASE/'mineru-parsed').resolve()).replace('\\','/'))]
PAIRS=[]
for old,new in PREFIXES:
    for a,b in [(old,new),(json.dumps(old)[1:-1],json.dumps(new,ensure_ascii=False)[1:-1])]:
        pair=(a.encode(),b.encode())
        if pair not in PAIRS:PAIRS.append(pair)
KEEP=max(len(a) for a,b in PAIRS)+16

def transform(src,dst):
    carry=b'';count=0
    while True:
        chunk=src.read(8*1024*1024)
        if not chunk:break
        data=carry+chunk
        for old,new in PAIRS:
            count+=data.count(old);data=data.replace(old,new)
        cut=max(0,len(data)-KEEP);dst.write(data[:cut]);carry=data[cut:]
    for old,new in PAIRS:
        count+=carry.count(old);carry=carry.replace(old,new)
    dst.write(carry);return count

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--check',action='store_true',help='Check included content-list image paths only.');args=parser.parse_args()
    parsed=BASE/'mineru-parsed';assert parsed.is_dir(),'mineru-parsed missing'
    checked=0;missing=[]
    for p in parsed.rglob('*_content_list.json'):
        for item in json.loads(p.read_text(encoding='utf-8')):
            raw=item.get('img_path')
            if not raw:continue
            q=Path(raw.replace('\\','/'))
            if not q.is_absolute():q=BASE/q if str(q).startswith('mineru-parsed/') else p.parent/q
            checked+=1
            if not q.is_file():missing.append(str(q))
    assert not missing,f'Missing original images: {missing[:5]}'
    print('Source image paths verified:',checked)
    if args.check:return
    index=BASE/'RAG_STORAGE';assert index.is_dir(),'Copy RAG_STORAGE from the complete package before adapting paths.'
    backups=BASE/'.run/path_backups';backups.mkdir(parents=True,exist_ok=True)
    changed={}
    for p in sorted(index.iterdir()):
        if p.suffix not in ('.json','.graphml','.gz'):continue
        temporary=p.with_name(p.name+'.relocating')
        if p.name.endswith('.json.gz'):
            with gzip.open(p,'rb') as src,gzip.open(temporary,'wb') as dst:count=transform(src,dst)
        else:
            with p.open('rb') as src,temporary.open('wb') as dst:count=transform(src,dst)
        if count:
            backup=backups/p.name
            assert not backup.exists(),f'Backup already exists: {backup}; inspect before rerunning.'
            p.rename(backup);temporary.replace(p);changed[p.name]=count
        else:temporary.unlink()
    (backups/'relocation.json').write_text(json.dumps({'parsed_root':str(parsed.resolve()),'path_replacements':changed,'source_index_backups_retained':True},ensure_ascii=False,indent=2))
    print('Relocated paths; original files retained:',changed)
if __name__=='__main__':main()
