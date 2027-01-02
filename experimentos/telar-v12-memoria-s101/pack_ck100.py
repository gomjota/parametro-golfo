import json, os, shutil, torch, sys
root='/mnt/persist/telar-v12-final'
ck=os.path.join(root,'ck_100')
# restore intermediates originals / clean backups
for c in ['ck_010','ck_025']:
    d=os.path.join(root,c)
    if os.path.exists(os.path.join(d,'model_telar.py.orig')):
        shutil.copyfile(os.path.join(d,'model_telar.py.orig'), os.path.join(d,'model_telar.py'))
    for fn in ['model_telar.py.orig']:
        p=os.path.join(d,fn)
        if os.path.exists(p): os.remove(p)
for c in ['ck_050','ck_075']:
    d=os.path.join(root,c)
    for fn in ['model_telar.py.orig']:
        p=os.path.join(d,fn)
        if os.path.exists(p): os.remove(p)
# final model code & modules
shutil.copyfile('/home/ubuntu/telar-final-model.py', os.path.join(ck,'model_telar.py'))
shutil.copyfile('/home/ubuntu/ngmem.py', os.path.join(ck,'ngmem.py'))
shutil.copyfile('/home/ubuntu/phrase.py', os.path.join(ck,'phrase.py'))
# remove backups
for fn in ['model_telar.py.orig']:
    p=os.path.join(ck,fn)
    if os.path.exists(p): os.remove(p)
# hardlink or copy data files with allowed names
def link_or_copy(src,dst):
    if os.path.exists(dst): os.remove(dst)
    try:
        os.link(src,dst)
    except OSError:
        shutil.copyfile(src,dst)
for o in [3,4,5,6,7]:
    link_or_copy(f'/mnt/persist/ngmem_full/order{o}.bin', os.path.join(ck, f'ngmem_order{o}.safetensors.bin'))
link_or_copy('/mnt/persist/phrase_full.bin', os.path.join(ck,'phrase_index.safetensors.bin'))
link_or_copy('/mnt/persist/bpe_bad.bin', os.path.join(ck,'bpe_bad.safetensors.bin'))
link_or_copy('/home/ubuntu/pg_cache/shard_0_tokens.uint16', os.path.join(ck,'corpus_tokens.safetensors.bin'))
# config patch
cp=os.path.join(ck,'config.json')
cfg=json.load(open(cp))
sd=torch.load('/mnt/persist/gate_final.pt',map_location='cpu',weights_only=False)
def nested(d):
    out={}
    for k,v in d.items():
        out[k]=v.detach().cpu().float().tolist()
    return out
cfg['ngmem']=True
cfg['ngmem_cfg']={
    'files':{f'order{o}':f'ngmem_order{o}.safetensors.bin' for o in [3,4,5,6,7]},
    'phrase_index':'phrase_index.safetensors.bin',
    'corpus':'corpus_tokens.safetensors.bin',
    'corpus_rows':500000,
    'bpe':'bpe_bad.safetensors.bin',
}
cfg['ngmem_gate']=nested(sd['ngmem'])
cfg['phrase_gate']=nested(sd['phrase'])
json.dump(cfg,open(cp,'w'),indent=2)
print('packed', ck, os.path.getsize(cp))
print(sorted(os.listdir(ck)))
