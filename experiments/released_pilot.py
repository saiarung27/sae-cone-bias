"""Planted-only pilot for docs/Released-SAE-protocol.md. Hosts: rare live latents (10 to 100 firings per million tokens) that fire on at least half of the tokens given their planted directions, at their own natural strengths. No other latent is split or scanned."""
import sys, os, io, json, math, time, random, threading; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch, zstandard, multiprocessing as mp
from safetensors.torch import load_file
from transformers import AutoTokenizer, GPTNeoXForCausalLM
import gate_stream as S; from gate_lib import split, look, two_groups, agree; from conebias import degrees
from scan_decide import RULES
from scan_stats import DATA
R=os.path.join(DATA,"released",""); OUT=os.path.join(DATA,"../results/released_pilot.json"); torch.set_grad_enabled(False); torch.set_num_threads(2); t0=time.time(); say=lambda *a: print(f"[{time.time()-t0:5.0f}s]",*a,flush=True)
w=load_file(R+"el.safetensors"); E,be,D,b=w["encoder.weight"],w["encoder.bias"],w["W_dec"],w["b_dec"]; K=16
def enc(x): return torch.relu((x-b)@E.T+be).topk(K)
NSEQ,CTX=10000,128; n=NSEQ*(CTX-1); f=R+"pilot.f32"
if not os.path.exists(f):
    tok=AutoTokenizer.from_pretrained("EleutherAI/pythia-70m"); ids=[]; doc=[]
    with open(R+"pile_test.zst","rb") as h:
        for k,line in enumerate(io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(h),encoding="utf-8")):
            t=tok(json.loads(line)["text"][:6000])["input_ids"]+[0]; ids+=t; doc+=[k]*len(t)
            if len(ids)>=NSEQ*CTX: break
    ids=torch.tensor(ids[:NSEQ*CTX]).view(-1,CTX); np.save(R+"pilot_docs.npy",np.array(doc[:NSEQ*CTX]).reshape(-1,CTX)[:,1:].reshape(-1)); lm=GPTNeoXForCausalLM.from_pretrained("EleutherAI/pythia-70m",dtype=torch.float32).eval(); st={}
    lm.gpt_neox.layers[3].register_forward_hook(lambda m,i,o: st.__setitem__("x",o[0] if isinstance(o,tuple) else o))
    with open(f+".p","wb") as h:
        for s in range(0,NSEQ,64): lm.gpt_neox(ids[s:s+64]); st["x"][:,1:].reshape(-1,512).numpy().tofile(h)
    os.replace(f+".p",f); say("activations")
docs=np.load(R+"pilot_docs.npy"); x=S.Rows(f)
if not os.path.exists(R+"pilot_enc.pt"):
    idx=[];val=[]
    for i in range(0,n,8192): v,j=enc(x[slice(i,i+8192)]); idx.append(j.int()); val.append(v)
    torch.save((torch.cat(idx),torch.cat(val)),R+"pilot_enc.pt"); say("natural encoding")
idx,val=torch.load(R+"pilot_enc.pt"); cnt=torch.bincount(idx[val>0].long(),minlength=len(D)); order=torch.from_numpy(docs); say("documents",docs.max()+1,"never fired",int((cnt==0).sum()))
print("latents with at least c tokens per M:",{c:int((cnt/n*1e6>=c).sum()) for c in (100,250,500,1000,2000)}, "for 6.35M a side, latents with >=3000:",int((cnt/n*6.35e6>=3000).sum()),">=4000:",int((cnt/n*6.35e6>=4000).sum()))
rnd=random.Random(0); g=torch.Generator().manual_seed(0); rare=((cnt/n*1e6>=10)&(cnt/n*1e6<100)).nonzero()[:,0].tolist(); rnd.shuffle(rare); plan=[]
flat_i,flat_v=idx.reshape(-1),val.reshape(-1); y0=x[torch.randperm(n,generator=g)[:400]]; need={.5:24,.8:24,.9:24,None:24}; tried={c:0 for c in need}; got={c:[] for c in need}; allrates=[]
def fires(h,d,s): v,j=enc(y0+s[torch.randint(len(s),(400,),generator=g)][:,None]*d); return ((j==h)&(v>0)).any(1).float().mean().item()
for q,h in enumerate(rare):
    c=[.5,.8,.9,None][q%4]
    if len(got[c])>=need[c]: continue
    d=D[h]/D[h].norm(); z=torch.randn(512,generator=g); z-=z@d*d; z/=z.norm(); th=0 if c is None else math.acos(c)/2; s=flat_v[(flat_i==h)&(flat_v>0)]; u,v=math.cos(th)*d+math.sin(th)*z,math.cos(th)*d-math.sin(th)*z
    r=min(fires(h,u,s),fires(h,v,s)); tried[c]+=1; allrates.append(r)
    if r>=.5: got[c].append(dict(h=h,c=c,u=u,v=v,s=s))
    if all(len(got[k])>=need[k] for k in need) or q>1500: break
plan=[p for c in need for p in got[c]]; say("hosts tried",tried,"kept",{c:len(v) for c,v in got.items()},"median firing rate over all tried",round(sorted(allrates)[len(allrates)//2],2))
rate=13500/n; add=torch.zeros(0); fire=[]; sel=[]
for q,p in enumerate(plan):
    on=(torch.rand(n,generator=g)<rate).nonzero()[:,0]; side=torch.rand(len(on),generator=g)<.5; m=p["s"][torch.randint(len(p["s"]),(len(on),),generator=g)]; fire.append((on,q,side,m))
r=torch.cat([a[0] for a in fire]); which=torch.cat([torch.full((len(a[0]),),2*a[1])+(~a[2]) for a in fire]); m=torch.cat([a[3] for a in fire]); o=r.argsort(stable=True); r,which,m=r[o],which[o],m[o]; dirs=torch.stack([t for p in plan for t in (p["u"],p["v"])])
xp=R+"pilot_planted.f32"; hot=[]
with open(xp,"wb") as h:
    for i in range(0,n,8192):
        a,z=torch.searchsorted(r,torch.tensor([i,min(i+8192,n)])).tolist(); y=x[slice(i,i+8192)]; y=y+torch.zeros(len(y),len(dirs)).index_put((r[a:z]-i,which[a:z]),m[a:z],accumulate=True)@dirs; y.numpy().tofile(h); v,j=enc(y); hot.append((j.int(),v))
idx,val=torch.cat([a for a,_ in hot]),torch.cat([a for _,a in hot]); x=S.Rows(xp); say("planted and encoded")
ids=torch.unique(order); first=torch.isin(order,ids[torch.randperm(len(ids),generator=torch.Generator().manual_seed(0))[:len(ids)//2]]); sides=[S.Background(x,q) for q in (first,~first)]; g2=torch.Generator().manual_seed(1); noise=[(lambda kept:(x[kept[torch.randperm(len(kept),generator=g2)[:60000]]]-s.mean)@s.whiten)(s.keep.nonzero()[:,0]) for s in sides]; say("backgrounds")
torch.set_num_threads(1)
planted_on=[set() for _ in plan]
def stat(z,bg):
    p=split(z,bg); m=z.mean(0); m=m/m.norm(); pr=z@m; res=(z-torch.outer(pr,m))@bg.whiten; l=torch.linalg.eigvalsh(res.T@res/len(z)); return p,l[-1].item(),l[-2].item(),p["gain"]/len(z)
def one(q):
    p=plan[q]; t=time.time(); at=((idx==p["h"])&(val>0)).any(1); out=dict(c=p["c"],fires=int(at.sum()),planted_fire=round(at[fire[q][0]].float().mean().item(),2)); rows=[(at&s.keep).nonzero()[:,0] for s in sides]; out["per_side"]=[len(a) for a in rows]; out["pure"]=round(torch.isin(rows[0],fire[q][0]).float().mean().item(),2) if len(rows[0]) else 0
    for N in (1000,1500,2000,3000,4000):
        if min(map(len,rows))<N: continue
        gg=torch.Generator().manual_seed(100*q+N); cut=[a[torch.randperm(len(a),generator=gg)[:N]] for a in rows]; Z=[x[a]-s.mean for a,s in zip(cut,sides)]; A,B=(stat(z,s) for z,s in zip(Z,sides)); ra,rb=A[0]["rays"],B[0]["rays"]; c=float(ra[0]@ra[1]); sh=min(A[0]["share"][:2])
        e=dict(rep=agree(tuple(ra),tuple(rb)),lam=round(A[1],2),ratio=round(A[1]/A[2],2),gain=round(A[3],3),cos=round(c,2),share=round(sh,3),flag=A[1]>RULES["lam"] and A[3]>RULES["gain"] and sh>=RULES["share_alone"] and RULES["cos"][0]<c<RULES["cos"][1] and A[1]/A[2]>RULES["ratio_alone"])
        if p["c"] is not None: e["true15"]=agree(tuple(ra),(p["u"],p["v"]))
        if N==3000: h=[z.half().float() for z in (x[cut[0]],x[cut[1]])]; e["half_same"]=agree(tuple(split(h[0]-sides[0].mean,sides[0])["rays"]),tuple(split(h[1]-sides[1].mean,sides[1])["rays"]))==e["rep"]; tt=time.time(); e["a2"]=two_groups([Z[1]],sides[1],gg,200,190,noise[1])[0]; e["a2_s"]=round(time.time()-tt,1)
        out[N]=e
    out["s"]=round(time.time()-t,1); return out
with mp.get_context("fork").Pool(2) as pool: res=pool.map(one,range(len(plan)),chunksize=1)
json.dump(res,open(OUT,"w")); say("done")
for c in (.5,.8,.9,None):
    Q=[a for a in res if a["c"]==c]; print("== similarity",c,"hosts",len(Q),"planted tokens that fire the host, median",sorted(a["planted_fire"] for a in Q)[len(Q)//2],"purity median",sorted(a["pure"] for a in Q)[len(Q)//2])
    for N in (1000,1500,2000,3000,4000):
        T=[a[N] for a in Q if N in a]; k=lambda s: sum(bool(e.get(s)) for e in T)
        if T: print("  per side",N,"usable",len(T),"flagged by frozen rules",k("flag"),"replicate",k("rep"),"flag&rep",sum(e["flag"] and e["rep"] for e in T),"near truth",k("true15"),"a2",k("a2") if N==3000 else "-","float16 same",k("half_same") if N==3000 else "-","median lam/ratio/gain",[sorted(e[s] for e in T)[len(T)//2] for s in ("lam","ratio","gain")])
