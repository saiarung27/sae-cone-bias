import sys, time, json, resource, torch, numpy as np, pyarrow.parquet as pq
from safetensors.torch import load_file
from transformers import AutoTokenizer, AutoModelForCausalLM
import os; from os.path import dirname, abspath, join
torch.set_num_threads(2); torch.set_grad_enabled(False); R=join(dirname(abspath(__file__)),"../data/released",""); which=sys.argv[1]; NSEQ=int(sys.argv[2]) if len(sys.argv)>2 else 2400
cfg={"tl":("EleutherAI/pythia-70m-deduped","pile"),"el":("EleutherAI/pythia-70m","pile"),"oa":("openai-community/gpt2","owt"),"jb":("openai-community/gpt2","owt")}[which]
if cfg[1]=="pile": texts=pq.read_table(join(dirname(abspath(__file__)),"../data/pile10k.parquet"),columns=["text"]).column("text").to_pylist()[6313:]
else: texts=next(pq.ParquetFile(R+"owt0.parquet").iter_batches(3000)).column(0).to_pylist()
tok=AutoTokenizer.from_pretrained(cfg[0]); ids=[]
for t in texts:
    ids+=tok(t[:6000])["input_ids"]+[tok.eos_token_id]
    if len(ids)>=NSEQ*128: break
ids=torch.tensor(ids[:NSEQ*128]).view(-1,128); lm=AutoModelForCausalLM.from_pretrained(cfg[0],dtype=torch.float32).eval(); S={}
blocks=lm.gpt_neox.layers if "pythia" in cfg[0] else lm.transformer.h; base=lm.gpt_neox if "pythia" in cfg[0] else lm.transformer
for l in ((2,3) if "pythia" in cfg[0] else (7,)): blocks[l].register_forward_hook(lambda m,i,o,l=l: S.__setitem__(l,o[0] if isinstance(o,tuple) else o))
w=load_file(R+which+".safetensors"); std=lambda x: (x-x.mean(-1,keepdim=True))/x.std(-1,keepdim=True)
if which=="tl": E,be,D,b=w["encoder.weight"],0,w["decoder.weight"].T,w["pre_encoder_bias"]
elif which=="el": E,be,D,b=w["encoder.weight"],w["encoder.bias"],w["W_dec"],w["b_dec"]
else: E,be,D,b=w["W_enc"].T,w["b_enc"],w["W_dec"],w["b_dec"]
k={"tl":32,"el":16,"oa":32,"jb":None}[which]; prep={"tl":std,"el":lambda x:x,"oa":std,"jb":lambda x:x-x.mean(-1,keepdim=True)}[which]
def code(x):
    a=torch.relu((x-b)@E.T+be)
    if k: v,i=a.topk(k); a=torch.zeros_like(a).scatter_(1,i,v)
    return a
test={}; first=True; cnt=torch.zeros(len(D)); t_lm=t_enc=0; res=tot=l0=n=0; layer=None
for s in range(0,len(ids),32):
    t=time.time(); base(ids[s:s+32]); t_lm+=time.time()-t; X={l:prep(v[:,1:].reshape(-1,v.shape[-1])) for l,v in S.items()}
    if first:
        for l,x in X.items(): a=code(x[:4000]); r=x[:4000]-(a@D+b); test[l]=round((r.pow(2).sum()/(x[:4000]-x[:4000].mean(0)).pow(2).sum()).item(),3)
        layer=min(test,key=test.get); first=False
    x=X[layer]; t=time.time(); a=code(x); t_enc+=time.time()-t; r=x-(a@D+b); res+=r.pow(2).sum().item(); tot+=(x-x.mean(0)).pow(2).sum().item(); l0+=(a>0).sum().item(); n+=len(x); cnt+=(a>0).sum(0)
d=D/D.norm(dim=1,keepdim=True); f=cnt/n; q=lambda m,c: int((f*m>=c).sum())
G=(d[:4000]@d.T); G[torch.arange(4000),torch.arange(4000)]=-1
print(json.dumps(dict(sae=which,tokens=n,fvu_by_layer=test,layer_used=layer,fvu=round(res/tot,3),l0=round(l0/n,1),latents=len(D),never_fired=int((cnt==0).sum()),avg_tokens_per_latent_per_million=round(1e6*l0/n/len(D)),
  latents_with_3000_tokens_in={f"{m}M":q(m*1e6,3000) for m in (3,6,12)},decoder_norm=[round(D.norm(dim=1).min().item(),2),round(D.norm(dim=1).max().item(),2)],nearest_neighbour_cos_median=round(G.max(1).values.median().item(),2),
  lm_tokens_per_s=round(n/t_lm),encode_tokens_per_s=round(n/t_enc),peak_gb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6,1))))
