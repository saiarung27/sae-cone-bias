"""Compare freshly made results with the committed ones (git HEAD). Prints exact differences; exits 1 if a headline changed."""
import io, json, os, subprocess, sys

import numpy as np, pandas as pd

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
old = lambda f: subprocess.run(["git", "show", f"HEAD:results/{f}"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
new = lambda f: open(os.path.join(ROOT, "results", f)).read(); failed = False

for f in sys.argv[1:] or ["scan_seed4.json", "tiny_sae_check.csv", "pilot_pairs_800steps.csv"]:
    if f.endswith(".json"):
        a, b = json.loads(old(f)), json.loads(new(f)); diff = {k: (a.get(k), b.get(k)) for k in sorted({*a, *b}) if a.get(k) != b.get(k)}
        print(f, "found", b["found"], "of", b["of"], "| single alarms", b["single_alarms"], "of", b["singles"], "| flags", b["flags"], "| committed -> fresh differences:", diff or "none")
        failed |= any(a[k] != b[k] for k in ("found", "of", "single_alarms", "singles"))
    else:
        a, b = pd.read_csv(io.StringIO(old(f))), pd.read_csv(io.StringIO(new(f))); num = [c for c in a if a[c].dtype.kind in "fi"]; other = [c for c in a if c not in num]
        same = list(a.columns) == list(b.columns) and len(a) == len(b); gap = float(np.nanmax(np.abs(a[num].values - b[num].values))) if same else None
        print(f, "same shape:", same, "| largest numeric difference:", gap, "| other columns equal:", same and a[other].equals(b[other])); failed |= not same
sys.exit(failed)
