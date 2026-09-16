"""Apply Patch 3 (entropy fix — the real cure for training decay). Run INSIDE tpa_full:
    python apply_patch3.py
Only agent.py changes. Idempotent. Prints PASS/FAIL verification.

Mechanism (documented for the paper's implementation notes, per Reviewer 3 #5):
the entropy bonus was summed over all 100 device assignment heads, giving it ~100x
weight on the shared trunk; measured diagnostics showed the learned logits steadily
aligning with +distance (cosine +0.037 -> +0.115), i.e. learning to CANCEL the
geometry prior — producing the slow completion-rate decay after ~ep150 that was
immune to learning-rate changes. Fix: per-head entropy, frozen exploration std,
stronger fixed prior. Post-fix diagnostics: entropy healthy, cancellation reverses,
completion climbs."""
import io, os, shutil, sys

path = 'agent.py'
src = io.open(path, encoding='utf-8').read()
if "per-head entropy" in src:
    print("agent.py: already patched — nothing to do")
    sys.exit(0)

edits = [
    ("self.register_buffer('kappa', torch.tensor(6.0))   # FIXED distance prior (C1):",
     "self.register_buffer('kappa', torch.tensor(12.0))  # FIXED distance prior (C1):",
     "stronger prior (6 -> 12)"),
    ("self.logstd = nn.Parameter(torch.full((M * 6,), -1.2))  # calmer exploration",
     "self.register_buffer('logstd', torch.full((M * 6,), -1.2))  # FIXED exploration std",
     "frozen exploration std"),
    ("l_ent = -(cat.entropy().sum(-1).mean() + gs.entropy().sum(-1).mean())",
     "l_ent = -(cat.entropy().mean() + gs.entropy().mean())  # per-head entropy: "
     "summing over ~100 heads gave the bonus ~100x weight and taught the learned "
     "logits to cancel the distance prior (measured before/after with cancel-cos)",
     "per-head entropy normalization"),
]
ok = True
for old, new, tag in edits:
    if src.count(old) == 1:
        src = src.replace(old, new)
        print(f"  applied: {tag}")
    else:
        print(f"  FAILED to locate target for: {tag} (found {src.count(old)} matches)")
        ok = False
if ok:
    io.open(path, 'w', encoding='utf-8').write(src)
if os.path.isdir('__pycache__'):
    shutil.rmtree('__pycache__')
    print("  cleared __pycache__")

print("== VERIFICATION ==")
final = io.open(path, encoding='utf-8').read()
checks = [("prior = 12", "torch.tensor(12.0)" in final),
          ("logstd frozen", "register_buffer('logstd'" in final),
          ("entropy per-head", "per-head entropy" in final)]
for name, c in checks:
    print(f"  {name}: {c}")
if ok and all(c for _, c in checks):
    print("PASS — now run:")
    print("  Remove-Item results\\none_0_tableV.json")
    print("  python train.py --config none --seed 0 --episodes 250 --scale tableV")
    print("Gate: cr should hold or CLIMB through ep150-225 (previous failures slid to ~0.23;")
    print("target last50cr >= 0.30, ideally ending higher than it started).")
else:
    print("FAIL — see the output above.")
    sys.exit(1)
