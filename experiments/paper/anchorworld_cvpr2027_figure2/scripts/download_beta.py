#!/usr/bin/env python3
"""Resumable public checkpoint download with bounded HTTP ranges and SHA-256."""
from concurrent.futures import ThreadPoolExecutor,as_completed
import hashlib
import json
import os
from pathlib import Path
import shutil
import time
import requests

ROOT=Path('/root/gpufree-data/models/FLUX.1-dev-Controlnet-Inpainting-Beta')
URL='https://huggingface.co/alimama-creative/FLUX.1-dev-Controlnet-Inpainting-Beta/resolve/4c71e88b32ab247b3c2518803224c7c6473dbeb9/diffusion_pytorch_model.safetensors'
SIZE=4281803800
SHA='ca46c5f7b5de02caee7c069f2aedbf628af8def8578319ceae3be1588d448448'
BLOCK=16*1024*1024

def main():
    target=ROOT/'diffusion_pytorch_model.safetensors'
    temporary=ROOT/'beta.weights.download';progress=ROOT/'beta.download.json'
    if target.exists():return
    if progress.exists():done=set(json.loads(progress.read_text())['completed'])
    else:
        partial=list(ROOT.glob('.cache/huggingface/download/*.incomplete'))
        count=0
        if partial:
            count=partial[0].stat().st_size//BLOCK
            shutil.copy2(partial[0],temporary)
        done=set(range(count))
    fd=os.open(temporary,os.O_CREAT|os.O_RDWR,0o600);os.ftruncate(fd,SIZE)
    def get(i):
        start=i*BLOCK;end=min(SIZE,start+BLOCK)-1
        for retry in range(12):
            try:
                url=URL+f'?download=true&range_start={start}&attempt={retry}'
                r=requests.get(url,headers={'Range':f'bytes={start}-{end}'},timeout=(15,90))
                assert r.status_code==206,(r.status_code,i)
                assert r.headers.get('content-range')==f'bytes {start}-{end}/{SIZE}'
                assert len(r.content)==end-start+1
                data=r.content;written=0
                while written<len(data):written+=os.pwrite(fd,data[written:],start+written)
                return i
            except Exception as exc:
                print('retry',i,retry,type(exc).__name__,flush=True);time.sleep(min(2**retry,16))
        raise RuntimeError(f'Chunk {i} failed')
    total=(SIZE+BLOCK-1)//BLOCK
    try:
        failed=[]
        with ThreadPoolExecutor(max_workers=4) as pool:
            for future in as_completed([pool.submit(get,i) for i in range(total) if i not in done]):
                try:done.add(future.result())
                except RuntimeError as exc:
                    failed.append(str(exc));continue
                tmp=progress.with_suffix('.tmp')
                tmp.write_text(json.dumps({'completed':sorted(done),'total':total,'sha256':SHA})+'\n');tmp.replace(progress)
                print(f'{len(done)}/{total} chunks',flush=True)
        assert not failed,failed
    finally:os.close(fd)
    digest=hashlib.sha256()
    with temporary.open('rb') as stream:
        for block in iter(lambda:stream.read(8*1024*1024),b''):digest.update(block)
    assert digest.hexdigest()==SHA,'Checkpoint SHA-256 mismatch'
    temporary.replace(target)
    (ROOT/'verified_sha256.txt').write_text(SHA+'  '+target.name+'\n')
    print('Official Beta checkpoint verified',flush=True)

if __name__=='__main__':main()
