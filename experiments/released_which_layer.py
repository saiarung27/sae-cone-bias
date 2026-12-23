"""Which activations does the released SAE (layers.3) rebuild? Its card says MLP outputs; this measures the unexplained variance on every candidate up to layer 4.
Needs data/released from released.py. About 90 seconds on 2 cores. Writes results/released_which_layer.json."""
import sys, os, json, torch, numpy as np
torch.set_grad_enabled(False); torch.set_num_threads(2)
HERE=os.path.dirname(os.path.abspath(__file__)); R=os.path.join(HERE,"../data/released/"); out={}
from safetensors.torch import load_file
from transformers import GPTNeoXForCausalLM
w=load_file(R+"el.safetensors"); print({k:tuple(v.shape) for k,v in w.items()})
ids=torch.from_numpy(np.load(R+"V_ids.npy").astype(np.int64))[:160]
lm=GPTNeoXForCausalLM.from_pretrained("EleutherAI/pythia-70m",revision="a39f36b100fe",dtype=torch.float32).eval(); S={}
def hook(name):
    def f(m,i,o): S.setdefault(name,[]).append((o[0] if isinstance(o,tuple) else o)[:,1:].reshape(-1,512).clone())
    return f
for l in range(5):
    lm.gpt_neox.layers[l].register_forward_hook(hook(f"residual after layer {l}")); lm.gpt_neox.layers[l].mlp.register_forward_hook(hook(f"MLP output, layer {l}"))
for b in range(0,len(ids),50): lm.gpt_neox(ids[b:b+50])
for n,v in S.items():
    x=torch.cat(v); r=t=0
    for c in range(0,len(x),4096):
        y=x[c:c+4096]; v2,j=torch.relu((y-w["b_dec"])@w["encoder.weight"].T+w["encoder.bias"]).topk(16); z=(v2[:,:,None]*w["W_dec"][j]).sum(1)+w["b_dec"]; r+=((y-z)**2).sum().item(); t+=((y-x.mean(0))**2).sum().item()
    out[n]=round(100*r/t,1); print(f"{n}: unexplained {100*r/t:.1f}% on {len(x)} tokens")
json.dump(dict(blocks=len(ids),tokens=len(ids)*127,unexplained_percent=out),open(os.path.join(HERE,"../results/released_which_layer.json"),"w"),indent=1)
