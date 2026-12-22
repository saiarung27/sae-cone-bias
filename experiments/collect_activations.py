"""Save residual-stream activations of Pythia-70m (after layer 3) on 660,400 Pile tokens. CPU, about 3 minutes."""
import json, os, urllib.request
import numpy as np, torch, pyarrow.parquet as pq
from transformers import AutoTokenizer, GPTNeoXForCausalLM

DATA = os.path.join(os.path.dirname(__file__), "..", "data")
MODEL, MODEL_REV = "EleutherAI/pythia-70m-deduped", "e93a9faa9c77e5d09219f6c868bfc7a1bd65593c"
DATASET, DATASET_REV = "NeelNanda/pile-10k", "127bfedcd5047750df5ccf3a12979a47bfa0bafa"

def main(n_seq=5200, ctx=128, layer=3):
    os.makedirs(DATA, exist_ok=True)
    path = os.path.join(DATA, "pile10k.parquet")
    if not os.path.exists(path):
        tree = json.load(urllib.request.urlopen(f"https://huggingface.co/api/datasets/{DATASET}/tree/{DATASET_REV}/data"))
        name = [f["path"] for f in tree if f["path"].endswith("parquet")][0]
        urllib.request.urlretrieve(f"https://huggingface.co/datasets/{DATASET}/resolve/{DATASET_REV}/{name}", path)
    tok = AutoTokenizer.from_pretrained(MODEL, revision=MODEL_REV)
    lm = GPTNeoXForCausalLM.from_pretrained(MODEL, revision=MODEL_REV, dtype=torch.float32).eval()
    ids = []
    for text in pq.read_table(path, columns=["text"]).column("text").to_pylist():
        ids += tok(text[:6000])["input_ids"] + [0]
        if len(ids) >= n_seq * ctx: break
    ids = torch.tensor(ids[:len(ids) // ctx * ctx]).view(-1, ctx)[:n_seq]
    store, out = {}, []
    lm.gpt_neox.layers[layer].register_forward_hook(
        lambda m, i, o: store.__setitem__("x", o[0] if isinstance(o, tuple) else o))
    with torch.no_grad():
        for i in range(0, len(ids), 64):
            lm.gpt_neox(ids[i:i + 64]); out.append(store["x"][:, 1:].reshape(-1, 512).clone())
    acts = torch.cat(out).numpy().astype(np.float32)
    np.save(os.path.join(DATA, "acts.npy"), acts); print("saved", acts.shape)

if __name__ == "__main__": main()
