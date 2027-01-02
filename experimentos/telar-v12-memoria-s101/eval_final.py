import sys, math, time, torch, numpy as np, json
sys.path.insert(0,'/home/ubuntu')
from transformers import AutoModelForCausalLM
from ngmem import NgramMemory, NgramGate, BpeBadPairs, apply_mixture_logprobs
from phrase import PhraseIndex, PhraseGate, prepare_phrase_data
from eval_ckpt_count import load_windows, token_bytes, LANGS, W
CK=sys.argv[1] if len(sys.argv)>1 else '/mnt/persist/telar-v12-final/ck_100'
GATEFILE=sys.argv[2] if len(sys.argv)>2 else '/mnt/persist/gate_final.pt'
OUT=sys.argv[3] if len(sys.argv)>3 else ''
BPE=sys.argv[4] if len(sys.argv)>4 else '/mnt/persist/bpe_bad.bin'
PH=sys.argv[5] if len(sys.argv)>5 else '/mnt/persist/phrase_full.bin'
model=AutoModelForCausalLM.from_pretrained(CK, trust_remote_code=True, dtype=torch.float32).to('cuda').eval()
sd=torch.load(GATEFILE,map_location='cpu',weights_only=False)
gate=NgramGate(512,11,5,16,64); gate.load_state_dict(sd['ngmem']); gate.cuda().eval()
pgate=PhraseGate(10,32); pgate.load_state_dict(sd['phrase']); pgate.cuda().eval()
mem=NgramMemory('/mnt/persist/ngmem_full',device='cuda')
pidx=PhraseIndex(PH)
bpe=BpeBadPairs(BPE,device='cuda') if BPE else None
lut=token_bytes('/home/ubuntu/pg_cache/tokenizer.json')
wins=load_windows('/home/ubuntu/exam_windows.bin')
wins.sort(key=lambda w: len(w[2]), reverse=True)
bits0=[0.0]*4; bits1=[0.0]*4; bytes_l=[0.0]*4; t0=time.time()
with torch.no_grad():
  for s in range(0,len(wins),8):
    grp=wins[s:s+8]; maxlen=max(len(w[2])-1 for w in grp)
    ids=torch.zeros((len(grp),maxlen),dtype=torch.long,device='cuda')
    for i,(li,st,toks) in enumerate(grp): ids[i,:len(toks)-1]=torch.from_numpy(toks[:-1]).to('cuda')
    out,x_aux,mix=model(ids,return_aux=True); lp=out.logits
    for i,(li,st,toks) in enumerate(grp):
        TT=len(toks)-1; pos=torch.arange(st-1,TT,device='cuda'); y=torch.from_numpy(toks[st:]).to('cuda')
        lp0=lp[i][pos].gather(-1,y[:,None]).squeeze(-1).double()
        bits0[li]+=float((-lp0).sum().item())/math.log(2)
        bytes_l[li]+=float(lut[toks[st:]].sum())
    ids_np=ids.cpu().numpy()
    pd=prepare_phrase_data(pidx,ids_np,lp,topk=8)
    alpha=pgate(pd['feats'].float())*pd['present'].float()
    pack=(alpha,pd['top_tokens'],pd['top_counts'],pd['nmatches'],pd['missing'])
    apply_mixture_logprobs(lp,gate,x_aux,mix,ids,mem,eos_token_id=1,phrase_pack=pack,bpe=bpe)
    for i,(li,st,toks) in enumerate(grp):
        TT=len(toks)-1; pos=torch.arange(st-1,TT,device='cuda'); y=torch.from_numpy(toks[st:]).to('cuda')
        lp1=lp[i][pos].gather(-1,y[:,None]).squeeze(-1).double()
        bits1[li]+=float((-lp1).sum().item())/math.log(2)
    if (s//8+1)%40==0: print('batch',s+8,'/',len(wins),'dt',round(time.time()-t0,1),flush=True)
for name,bits in [('base',bits0),('mix',bits1)]:
    bpb={LANGS[j]:bits[j]/bytes_l[j] for j in range(4)}
    wv=sum(W[l]*bpb[l] for l in LANGS)
    print(name,round(wv,5),{k:round(v,5) for k,v in bpb.items()},flush=True)
    if OUT and name=='mix':
        json.dump({'weighted':wv,'langs':bpb,'tokens':sum(math.exp(0) for _ in [])}, open(OUT,'w'))
