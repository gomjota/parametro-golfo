import argparse, os, sys, time, math, json
import numpy as np
import torch
from transformers import AutoModelForCausalLM
sys.path.insert(0, '/home/ubuntu')
from ngmem import (NgramMemory, NgramGate, build_cached_feats, gate_weights_cached,
                   mixture_coef, mixture_target_prob, apply_mixture_logprobs, BpeBadPairs)
from eval_ckpt_count import load_windows, token_bytes, LANGS, W
from phrase import PhraseIndex, PhraseGate, prepare_phrase_data

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--prefix-mem', default='/mnt/persist/ngmem_prefix')
    ap.add_argument('--eval-mem', default='/mnt/persist/ngmem_full')
    ap.add_argument('--start-row', type=int, default=284128)
    ap.add_argument('--nrows', type=int, default=1024)
    ap.add_argument('--rows-batch', type=int, default=8)
    ap.add_argument('--epochs', type=int, default=6)
    ap.add_argument('--lr', type=float, default=0.003)
    ap.add_argument('--wd', type=float, default=0.01)
    ap.add_argument('--mb', type=int, default=8192)
    ap.add_argument('--eval-stride', type=int, default=16)
    ap.add_argument('--eval-max', type=int, default=0)
    ap.add_argument('--eval-limit', type=int, default=0)
    ap.add_argument('--out-gate', default='/mnt/persist/ngmem_gate.pt')
    ap.add_argument('--phrase-prefix', default='/mnt/persist/phrase_prefix.bin')
    ap.add_argument('--phrase-eval', default='/mnt/persist/phrase_prefix.bin')
    ap.add_argument('--no-phrase', action='store_true')
    ap.add_argument('--bpe-file', default='/mnt/persist/bpe_bad.bin')
    ap.add_argument('--no-bpe', action='store_true')
    ap.add_argument('--save-cache', default='')
    ap.add_argument('--load-cache', default='')
    ap.add_argument('--val-frac', type=float, default=0.1)
    args=ap.parse_args()
    torch.manual_seed(101); np.random.seed(101)
    t0=time.time()
    model=AutoModelForCausalLM.from_pretrained(args.model, trust_remote_code=True, dtype=torch.float32).to('cuda').eval()
    print('model loaded', round(time.time()-t0,1), flush=True)
    lut=token_bytes('/home/ubuntu/pg_cache/tokenizer.json')
    lut_t=torch.from_numpy(lut).cuda()
    toks=np.memmap('/home/ubuntu/pg_cache/shard_0_tokens.uint16', dtype=np.uint16, mode='r', shape=(500000,1001))
    T=1000; B=args.rows_batch
    pos_flat=torch.arange(T, device='cuda').repeat(B)
    t1=time.time()
    if args.load_cache and os.path.exists(args.load_cache):
        ck=torch.load(args.load_cache, map_location='cpu', weights_only=False)
        X=ck['X']; M=ck['M']; F=ck['F']; P=ck['P']; Bt=ck['Bt']; St=ck['St']
        PN=ck['PN']; AY=ck['AY']; WG=ck['WG']
        PF=ck.get('PF'); PPHY=ck.get('PPHY'); PMISS=ck.get('PMISS'); PPRES=ck.get('PPRES')
        phrase_idx=(True if PF is not None else None)
        print('loaded cache', X.shape, flush=True)
    else:
        mem=NgramMemory(args.prefix_mem, device='cuda')
        phrase_idx=None if args.no_phrase else PhraseIndex(args.phrase_prefix)
        Xs=[]; Ms=[]; Fs=[]; Ps=[]; Bs=[]; Ss=[]; PNs=[]; AYs=[]; Ws=[]
        PFeats=[]; PPhys=[]; PMiss=[]; PPres=[]
        with torch.no_grad():
            for s in range(args.start_row, args.start_row+args.nrows, B):
                e=min(s+B, args.start_row+args.nrows)
                bsz=e-s
                if bsz!=B:
                    break
                arr=np.array(toks[s:e, :-1], dtype=np.int64)
                y=np.array(toks[s:e, 1:], dtype=np.int64)
                ids=torch.from_numpy(arr).to('cuda'); yt=torch.from_numpy(y).to('cuda')
                out,x_aux,mix=model(ids, return_aux=True)
                lp=out.logits
                pnet=lp.gather(-1, yt.unsqueeze(-1)).squeeze(-1).float().exp()
                lookups,N=mem.lookup_ids(ids, eos_token_id=1)
                feats,present,Bv,Sv=build_cached_feats(pos_flat, lookups)
                Ay=mem.target_counts(lookups, yt.reshape(-1))
                wgt=(lut_t[yt.reshape(-1)]>0).float()
                Xs.append(x_aux.detach().reshape(N,-1).half().cpu())
                Ms.append(mix.detach().reshape(N,-1).half().cpu())
                Fs.append(feats.detach().half().cpu())
                Ps.append(present.detach().cpu().to(torch.uint8))
                Bs.append(Bv.detach().cpu().to(torch.int32))
                Ss.append(Sv.detach().cpu().to(torch.int32))
                PNs.append(pnet.reshape(N).detach().cpu())
                AYs.append(Ay.detach().cpu().float())
                Ws.append(wgt.detach().cpu().half())
                if phrase_idx is not None:
                    pd=prepare_phrase_data(phrase_idx, arr, lp, topk=8)
                    tt=pd['top_tokens']; tc=pd['top_counts']; nm=pd['nmatches']; validt=tt>=0
                    yflat=yt.reshape(-1)
                    match=validt & (tt==yflat[:,None])
                    phy=(tc*match.float()).sum(-1)/nm.clamp_min(1.0)
                    PFeats.append(pd['feats'].detach().half().cpu())
                    PPhys.append(phy.detach().half().cpu())
                    PMiss.append(pd['missing'].detach().half().cpu())
                    PPres.append(pd['present'].detach().cpu().to(torch.uint8))
                if ((s-args.start_row)//B)%16==0:
                    print('extract', e-args.start_row, '/', args.nrows, 't', round(time.time()-t1,1), flush=True)
        X=torch.cat(Xs); M=torch.cat(Ms); F=torch.cat(Fs); P=torch.cat(Ps)
        Bt=torch.cat(Bs); St=torch.cat(Ss); PN=torch.cat(PNs); AY=torch.cat(AYs); WG=torch.cat(Ws).float()
        if phrase_idx is not None:
            PF=torch.cat(PFeats); PPHY=torch.cat(PPhys).float(); PMISS=torch.cat(PMiss).float(); PPRES=torch.cat(PPres)
        else:
            PF=PPHY=PMISS=PPRES=None
        if args.save_cache:
            torch.save(dict(X=X,M=M,F=F,P=P,Bt=Bt,St=St,PN=PN,AY=AY,WG=WG,PF=PF,PPHY=PPHY,PMISS=PMISS,PPRES=PPRES), args.save_cache)
            print('saved cache', args.save_cache, flush=True)
    N=X.shape[0]; print('cached N', N, 'bytes', X.numel()*2/1e9, flush=True)
    nrows_cached=N//T
    ntrain_rows=int(round(nrows_cached*(1.0-args.val_frac)))
    tr_end=ntrain_rows*T
    gate=NgramGate(512,11,5,16,64).cuda()
    pgate=PhraseGate(10,32).cuda() if phrase_idx is not None else None
    opt_params=list(gate.parameters())+(list(pgate.parameters()) if pgate is not None else [])
    opt=torch.optim.AdamW(opt_params, lr=args.lr, weight_decay=args.wd)
    wg_all=WG
    def cached_final_prob(pbase, idx):
        if pgate is None:
            return pbase
        alpha=pgate(PF[idx].cuda().float())*PPRES[idx].cuda().float()
        return pbase*(1.0-alpha+alpha*PMISS[idx].cuda().float())+alpha*PPHY[idx].cuda().float()
    def eval_split(idx_slice):
        gate.eval()
        if pgate is not None: pgate.eval()
        tot=0.0; totw=0.0; bas=0.0; mem=0.0
        with torch.no_grad():
          start,stop=idx_slice
          for s in range(start, stop, args.mb):
            e=min(stop,s+args.mb)
            idx=torch.arange(s,e)
            xb=X[idx].cuda().float(); mb=M[idx].cuda().float(); fb=F[idx].cuda().float()
            pr=P[idx].cuda().bool(); Bb=Bt[idx].cuda().float(); Sb=St[idx].cuda().float()
            pn=PN[idx].cuda(); ay=AY[idx].cuda(); wg=wg_all[idx].cuda()
            w=gate_weights_cached(gate,xb,mb,fb,pr)
            pm,_=mixture_target_prob(w,pr,Bb,Sb,pn,ay)
            pf=cached_final_prob(pm, idx)
            tot+=float((-torch.log(pf.clamp_min(1e-12))*wg).sum())
            mem+=float((-torch.log(pm.clamp_min(1e-12))*wg).sum())
            bas+=float((-torch.log(pn.clamp_min(1e-12))*wg).sum())
            totw+=float(wg.sum())
        gate.train()
        if pgate is not None: pgate.train()
        return bas/max(1,totw), mem/max(1,totw), tot/max(1,totw)
    print('base/mix val before', eval_split((tr_end,N)), flush=True)
    for ep in range(args.epochs):
        gate.train()
        perm=torch.randperm(tr_end)
        for s in range(0, tr_end, args.mb):
            idx=perm[s:s+args.mb]
            xb=X[idx].cuda().float(); mb=M[idx].cuda().float(); fb=F[idx].cuda().float()
            pr=P[idx].cuda().bool(); Bb=Bt[idx].cuda().float(); Sb=St[idx].cuda().float()
            pn=PN[idx].cuda(); ay=AY[idx].cuda(); wg=wg_all[idx].cuda()
            opt.zero_grad()
            w=gate_weights_cached(gate,xb,mb,fb,pr)
            pm,_=mixture_target_prob(w,pr,Bb,Sb,pn,ay)
            pf=cached_final_prob(pm, idx)
            loss=(-torch.log(pf.clamp_min(1e-12))*wg).sum()/wg.sum().clamp_min(1.0)
            loss.backward(); opt.step()
        print('epoch',ep,'train',round(float(loss),5),'val',eval_split((tr_end,N)), 't',round(time.time()-t1,1), flush=True)
    if pgate is not None:
        torch.save({'ngmem': gate.state_dict(), 'phrase': pgate.state_dict()}, args.out_gate)
    else:
        torch.save({'ngmem': gate.state_dict()}, args.out_gate)
    print('saved gate', args.out_gate, flush=True)
    # evaluation on exam
    del mem
    torch.cuda.empty_cache()
    emem=NgramMemory(args.eval_mem, device='cuda')
    phrase_eval=None if args.no_phrase else PhraseIndex(args.phrase_eval)
    bpe=None if args.no_bpe or not os.path.exists(args.bpe_file) else BpeBadPairs(args.bpe_file, device='cuda')
    allw=load_windows('/home/ubuntu/exam_windows.bin')
    wins=[]
    if args.eval_stride>1:
        for li in range(4): wins.extend([w for w in allw if w[0]==li][::args.eval_stride])
    else:
        wins=allw
    if args.eval_max>0: wins=wins[:args.eval_max]
    if args.eval_limit>0: wins=wins[:args.eval_limit]
    wins.sort(key=lambda w: len(w[2]), reverse=True)
    gate.eval()
    bits0=[0.0]*4; bits1=[0.0]*4; bytes_l=[0.0]*4
    t2=time.time()
    with torch.no_grad():
      for s in range(0,len(wins),8):
        grp=wins[s:s+8]
        maxlen=max(len(w[2])-1 for w in grp)
        ids=torch.zeros((len(grp),maxlen),dtype=torch.long,device='cuda')
        for i,(li,st,toks_w) in enumerate(grp):
            ids[i,:len(toks_w)-1]=torch.from_numpy(toks_w[:-1]).to('cuda')
        out,x_aux,mix=model(ids, return_aux=True)
        lp=out.logits
        phrase_pack=None
        if phrase_eval is not None:
            ids_np=ids.detach().cpu().numpy()
            pd=prepare_phrase_data(phrase_eval, ids_np, lp, topk=8)
            alpha=pgate(pd['feats'].float())*pd['present'].float()
            phrase_pack=(alpha, pd['top_tokens'], pd['top_counts'], pd['nmatches'], pd['missing'])
        # gather base, then apply mixture in place
        for i,(li,st,toks_w) in enumerate(grp):
            TT=len(toks_w)-1; pos=torch.arange(st-1,TT,device='cuda'); y=torch.from_numpy(toks_w[st:]).to('cuda')
            lp0=lp[i][pos].gather(-1,y[:,None]).squeeze(-1).double()
            bits0[li]+=float((-lp0).sum().item())/math.log(2)
            bytes_l[li]+=float(lut[toks_w[st:]].sum())
        apply_mixture_logprobs(lp, gate, x_aux, mix, ids, emem, eos_token_id=1, phrase_pack=phrase_pack, bpe=bpe)
        for i,(li,st,toks_w) in enumerate(grp):
            TT=len(toks_w)-1; pos=torch.arange(st-1,TT,device='cuda'); y=torch.from_numpy(toks_w[st:]).to('cuda')
            lp1=lp[i][pos].gather(-1,y[:,None]).squeeze(-1).double()
            bits1[li]+=float((-lp1).sum().item())/math.log(2)
        if (s//8+1)%20==0 or s+8>=len(wins):
            b0=sum(W[LANGS[j]]*bits0[j]/bytes_l[j] for j in range(4))
            b1=sum(W[LANGS[j]]*bits1[j]/bytes_l[j] for j in range(4))
            print('eval', s+len(grp),'/',len(wins),'base',round(b0,5),'mix',round(b1,5),'dt',round(time.time()-t2,1), flush=True)
    b0=sum(W[LANGS[j]]*bits0[j]/bytes_l[j] for j in range(4))
    b1=sum(W[LANGS[j]]*bits1[j]/bytes_l[j] for j in range(4))
    print('FINAL base',round(b0,5),'mix',round(b1,5),flush=True)
    print('base_langs',{LANGS[j]:round(bits0[j]/bytes_l[j],4) for j in range(4)},flush=True)
    print('mix_langs',{LANGS[j]:round(bits1[j]/bytes_l[j],4) for j in range(4)},flush=True)

if __name__=='__main__':
    main()
