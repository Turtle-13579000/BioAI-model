"""Check this release locally, or pass --start to submit the chosen profile to Fireworks."""
from pathlib import Path
import argparse, csv, hashlib, json, os, sys

HERE=Path(__file__).resolve().parent
BASE='accounts/fireworks/models/qwen3p6-35b-a3b'
def filehash(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile',choices=['mixed','text'],default='mixed')
    parser.add_argument('--start',action='store_true',help='Submit a paid training job')
    parser.add_argument('--cookbook',type=Path,help='Path to the existing fireworks-cookbook checkout')
    args=parser.parse_args();suffix='.text-only' if args.profile=='text' else ''
    paths={s:HERE/'training'/(s+suffix+'.jsonl') for s in ('train','validation')}
    meta=json.loads((HERE/'manifest.json').read_text())
    for split,p in paths.items():
        if filehash(p)!=meta['training_files'][p.name]['sha256']:
            parser.error('Release checksum differs for '+p.name)
        with p.open() as f:
            n=sum(1 for line in f if json.loads(line)['messages'][-1]['role']=='assistant')
        if n!=meta['training_files'][p.name]['rows']:parser.error('Unexpected record count for '+p.name)
    model_id='biology9700-qwen36-v2'+('-text' if args.profile=='text' else '')
    settings=dict(serverless=True,log_path=str(HERE/'runs'/model_id),base_model=BASE,tokenizer_model='Qwen/Qwen3.6-35B-A3B',
                  dataset=str(paths['train']),evaluation_dataset=str(paths['validation']),output_model_id=model_id,
                  epochs=1,learning_rate=1e-4,lora_rank=16,lora_alpha=32,batch_size=16,max_seq_len=8192,max_eval_seqs=meta['training_files'][paths['validation'].name]['rows'])
    print(json.dumps(settings,indent=2),flush=True)
    if not args.start:
        print('Dataset checks passed. Training requires --start.');return
    if not os.getenv('FIREWORKS_API_KEY'):parser.error('Export FIREWORKS_API_KEY in this terminal before submitting a run.')
    candidates=([args.cookbook] if args.cookbook else [])+[p/'fireworks-cookbook' for p in (HERE,*HERE.parents)]
    checkout=next((p for p in candidates if (p/'training/recipes/sft_loop.py').is_file()),None)
    if not checkout:parser.error('Specify --cookbook with the path of your existing Fireworks cookbook checkout.')
    sys.path.insert(0,str(checkout.resolve()))
    import logging
    from training.recipes import sft_loop
    logging.basicConfig(level=logging.INFO)
    sft_loop.main(sft_loop.Config(**settings))
if __name__=='__main__':main()
