"""Feasibility pilot: ray-separation signal in released flags vs controls.
Full causal steering (docs/Causal-split-protocol.md) needs Pythia-70m weights,
unavailable in this VM (HF anonymous quota 403, Dec 23 2026). This pilot only
sizes the geometric signal the causal test must detect; it is not causal evidence.
"""
import json, numpy as np, time, resource
t0=time.time(); d=json.load(open("results/released_flags.json"))
def cosines(items):
    out=[]
    for it in items:
        r=np.array(it["rays"],dtype=float); r/=np.linalg.norm(r,axis=1,keepdims=True)
        out.append(float(r[0]@r[1]))
    return np.array(out)
f,c=cosines(d["flags"]),cosines(d["controls"])
# AUC: P(flag cosine < control cosine) -- flags more separated
auc=float((f[:,None]<c[None,:]).mean()+0.5*(f[:,None]==c[None,:]).mean())
r={"flags":len(f),"controls":len(c),"flag_cos_median":round(float(np.median(f)),3),
"control_cos_median":round(float(np.median(c)),3),"auc_flag_more_separated":round(auc,3),
"seconds":round(time.time()-t0,2),"peak_mb":round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)}
json.dump(r,open("results/causal_pilot.json","w"),indent=1); print(r)
