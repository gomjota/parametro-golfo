#include <bits/stdc++.h>
using namespace std;
static const uint64_t BASE = 31337ULL;
static const uint64_t MASK48 = (1ULL<<48)-1;
static void radix_sort(vector<uint64_t>& a, vector<uint64_t>& tmp){
    size_t n=a.size(); if(n==0) return; tmp.resize(n);
    static size_t cnt[65536];
    for(int shift=0; shift<64; shift+=16){
        memset(cnt,0,sizeof(cnt));
        for(size_t i=0;i<n;i++) cnt[(a[i]>>shift)&0xffff]++;
        size_t s=0; for(int k=0;k<65536;k++){size_t c=cnt[k]; cnt[k]=s; s+=c;}
        for(size_t i=0;i<n;i++) tmp[cnt[(a[i]>>shift)&0xffff]++]=a[i];
        a.swap(tmp);
    }
}
struct Header{ char magic[8]; uint32_t version,order,minc,nrows,nctx,nentries; };
int main(int argc,char**argv){
    if(argc<4){cerr<<"usage: input.uint16 nrows outdir\n";return 1;}
    string inpath=argv[1]; uint32_t nrows=stoul(argv[2]); string outdir=argv[3];
    uint32_t ex0 = argc>4 ? stoul(argv[4]) : UINT32_MAX;
    uint32_t ex1 = argc>5 ? stoul(argv[5]) : UINT32_MAX;
    uint64_t ntok=(uint64_t)nrows*1001ULL;
    FILE* f=fopen(inpath.c_str(),"rb"); if(!f){perror("open");return 1;}
    vector<uint16_t> toks(ntok);
    if(fread(toks.data(),2,ntok,f)!=ntok){cerr<<"short read\n";return 1;}
    fclose(f);
    cerr<<"loaded "<<ntok<<" tokens\n";
    for(uint32_t order=3; order<=7; ++order){
        vector<uint64_t> keys; keys.reserve((size_t)nrows*1000ULL);
        uint16_t hist[8]; int hlen=0;
        for(uint32_t r=0;r<nrows;r++){
            if(r>=ex0 && r<ex1) continue;
            const uint16_t* row=&toks[(uint64_t)r*1001ULL];
            hlen=0;
            for(int p=0;p<=1000;p++){
                uint16_t target=row[p];
                if(hlen>= (int)order){
                    uint64_t h=0;
                    for(int q=hlen-(int)order;q<hlen;q++) { h = h*BASE + (uint64_t)(hist[q]+1); h &= MASK48; }
                    h &= MASK48;
                    keys.push_back((h<<16) | (uint64_t)target);
                }
                if(target==1){ hlen=0; }
                else {
                    if(hlen<7){ hist[hlen++]=target; }
                    else { for(int q=1;q<7;q++) hist[q-1]=hist[q]; hist[6]=target; }
                }
            }
        }
        size_t n=keys.size();
        vector<uint64_t> tmp; radix_sort(keys,tmp);
        vector<uint64_t> hashes; vector<uint32_t> Bs, offs; vector<uint16_t> etoks; vector<uint32_t> ecnts;
        hashes.reserve(n/5); Bs.reserve(n/5); offs.push_back(0); etoks.reserve(n/10); ecnts.reserve(n/10);
        size_t i=0;
        while(i<n){
            uint64_t ctxh=keys[i]>>16;
            size_t j=i; vector<pair<uint16_t,uint32_t>> ents; uint64_t B=0;
            while(j<n && (keys[j]>>16)==ctxh){
                uint16_t tk=(uint16_t)(keys[j]&0xffff);
                size_t k=j; while(k<n && keys[k]==keys[j]) k++;
                uint64_t cnt=k-j; B+=cnt;
                if(cnt>=2) ents.push_back({tk,(uint32_t)min<uint64_t>(cnt,0xffffffffULL)});
                j=k;
            }
            if(!ents.empty()){
                hashes.push_back(ctxh);
                Bs.push_back((uint32_t)min<uint64_t>(B,0xffffffffULL));
                for(auto &e:ents){ etoks.push_back(e.first); ecnts.push_back(e.second); }
                offs.push_back((uint32_t)etoks.size());
            }
            i=j;
        }
        string op=outdir+"/order"+to_string(order)+".bin";
        FILE* out=fopen(op.c_str(),"wb");
        Header hdr; memcpy(hdr.magic,"NGMEM01",8); hdr.version=1; hdr.order=order; hdr.minc=2;
        hdr.nrows=nrows; hdr.nctx=(uint32_t)hashes.size(); hdr.nentries=(uint32_t)etoks.size();
        fwrite(&hdr,sizeof(hdr),1,out);
        if(hdr.nctx) fwrite(hashes.data(),8,hashes.size(),out);
        if(hdr.nctx) fwrite(Bs.data(),4,Bs.size(),out);
        fwrite(offs.data(),4,offs.size(),out);
        if(hdr.nentries) fwrite(etoks.data(),2,etoks.size(),out);
        if(hdr.nentries && (etoks.size()%2)){ uint16_t pad=0; fwrite(&pad,2,1,out); }
        if(hdr.nentries) fwrite(ecnts.data(),4,ecnts.size(),out);
        fclose(out);
        fprintf(stderr,"order %u nctx=%zu nentries=%zu Bavg=%.1f\n",order,hashes.size(),etoks.size(), hashes.empty()?0.0:(double)accumulate(Bs.begin(),Bs.end(),0.0)/Bs.size());
        keys.clear(); tmp.clear(); hashes.clear(); Bs.clear(); offs.clear(); etoks.clear(); ecnts.clear();
    }
    return 0;
}
