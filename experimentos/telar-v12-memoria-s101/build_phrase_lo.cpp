#include <bits/stdc++.h>
using namespace std;
static const uint64_t BASE = 31337ULL;
static const uint64_t MASK35 = (1ULL<<35)-1;
static const int POSBITS = 29;
static void radix_sort(vector<uint64_t>& a, vector<uint64_t>& tmp){
    size_t n=a.size(); if(!n) return; tmp.resize(n);
    static size_t cnt[65536];
    for(int shift=0; shift<64; shift+=16){
        memset(cnt,0,sizeof(cnt));
        for(size_t i=0;i<n;i++) cnt[(a[i]>>shift)&0xffff]++;
        size_t s=0; for(int k=0;k<65536;k++){size_t c=cnt[k]; cnt[k]=s; s+=c;}
        for(size_t i=0;i<n;i++) tmp[cnt[(a[i]>>shift)&0xffff]++]=a[i];
        a.swap(tmp);
    }
}
int main(int argc,char**argv){
    if(argc<4){cerr<<"usage: input.uint16 nrows out.bin\n";return 1;}
    string inpath=argv[1]; uint32_t nrows=stoul(argv[2]); string outpath=argv[3];
    uint32_t ex0 = argc>4 ? stoul(argv[4]) : UINT32_MAX;
    uint32_t ex1 = argc>5 ? stoul(argv[5]) : UINT32_MAX;
    uint64_t ntok=(uint64_t)nrows*1001ULL;
    FILE* f=fopen(inpath.c_str(),"rb"); if(!f){perror("open");return 1;}
    vector<uint16_t> toks(ntok);
    if(fread(toks.data(),2,ntok,f)!=ntok){cerr<<"short read\n";return 1;}
    fclose(f);
    vector<uint64_t> keys; keys.reserve((size_t)nrows*1000ULL);
    uint16_t hist[4]; int hlen=0;
    for(uint32_t r=0;r<nrows;r++){
        if(r>=ex0 && r<ex1) continue;
        const uint16_t* row=&toks[(uint64_t)r*1001ULL];
        hlen=0;
        for(int p=0;p<=1000;p++){
            uint16_t target=row[p];
            if(hlen>=4){
                uint64_t h=0;
                for(int q=0;q<4;q++){ h = h*BASE + (uint64_t)(hist[q]+1); h &= MASK35; }
                uint64_t pos=(uint64_t)r*1001ULL + (uint64_t)p;
                keys.push_back((h<<POSBITS) | pos);
            }
            if(target==1){ hlen=0; }
            else {
                if(hlen<4){ hist[hlen++]=target; }
                else { hist[0]=hist[1]; hist[1]=hist[2]; hist[2]=hist[3]; hist[3]=target; }
            }
        }
    }
    cerr<<"keys "<<keys.size()<<"\n";
    vector<uint64_t> tmp; radix_sort(keys,tmp);
    FILE* out=fopen(outpath.c_str(),"wb");
    const char* magic="PHIDX01";
    fwrite(magic,1,8,out);
    uint32_t hdr[4]={1,nrows,4,(uint32_t)keys.size()};
    fwrite(hdr,4,4,out);
    fwrite(keys.data(),8,keys.size(),out);
    fclose(out);
    fprintf(stderr,"wrote %zu keys\n",keys.size());
    return 0;
}
