"""Totals over the fresh runs (seeds 2 and 3). A pair counts as recovered if its similarity is within 0.1 of the truth."""
import os
import pandas as pd

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../results")
d = pd.concat(pd.read_csv(f"{R}/planted_seed{s}.csv") for s in (2, 3))
d["raw_ok"] = ~d.merged & ((d.raw_cos - d.true_cos).abs() <= .1)          # merged pairs have no angle to report
d["fixed_ok"] = (d.fixed_cos - d.true_cos).abs() <= .1
d["raw_dir_ok"], d["fixed_dir_ok"] = ~d.merged & (d.raw_err <= 10), d.fixed_err <= 10
agg = dict(n=("merged", "size"), merged=("merged", "sum"), raw_ok=("raw_ok", "sum"), fixed_ok=("fixed_ok", "sum"),
           raw_within_10deg=("raw_dir_ok", "sum"), fixed_within_10deg=("fixed_dir_ok", "sum"),
           raw_cos=("raw_cos", "median"), fixed_cos=("fixed_cos", "median"), raw_err=("raw_err", "median"), fixed_err=("fixed_err", "median"),
           unresolved=("fixed_cos", lambda s: int(s.isna().sum())))
print(d.groupby(["cofire", "true_cos"]).agg(**agg).round(2).to_string())
for name, part in (("0 to 0.9", d[d.true_cos <= .9]), ("0.95", d[d.true_cos == .95]), ("0.99", d[d.true_cos == .99])):
    print(name, {k: int(part[k].sum()) for k in ("raw_ok", "fixed_ok", "raw_dir_ok", "fixed_dir_ok")}, "of", len(part))
