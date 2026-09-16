"""Apply Patch 4 (resilience vs. transient RAM squeezes). Run INSIDE tpa_full:
    python apply_patch4.py
Apply at a natural break (after the current campaign pass ends, or after a Ctrl+C).
Idempotent. Changes:
 - train.py: a MemoryError during a PPO update now triggers cleanup + one retry;
   if that also fails, ONE batch is dropped and the run continues (previously the
   whole 600+ episode run died). Also periodic gc.
 - run_campaign.py: failed runs are automatically retried once at the end of a pass."""
import io, os, shutil, sys

def patch(path, edits, marker):
    src = io.open(path, encoding='utf-8').read()
    if marker in src:
        print(f"  {path}: already patched")
        return True
    ok = True
    for old, new, tag in edits:
        if src.count(old) == 1:
            src = src.replace(old, new); print(f"  {path}: applied {tag}")
        else:
            print(f"  {path}: FAILED target for {tag} ({src.count(old)} matches)"); ok = False
    if ok: io.open(path, 'w', encoding='utf-8').write(src)
    return ok

ok_t = patch('train.py', [
    ("import argparse, json, os",
     "import argparse, gc, json, os, time as _time", "gc/time imports"),
    ("""        if (ep + 1) % a.update_every == 0:
            ppo.update(ACC); ACC = None""",
     """        if (ep + 1) % a.update_every == 0:
            try:                                   # resilient update: a transient system
                ppo.update(ACC)                    # RAM squeeze costs one batch, not the run
            except (MemoryError, RuntimeError) as err:
                print(f"{tag}: update hit {type(err).__name__}; gc + retry in 20s", flush=True)
                gc.collect()
                if torch.cuda.is_available(): torch.cuda.empty_cache()
                _time.sleep(20)
                try:
                    ppo.update(ACC)
                except (MemoryError, RuntimeError):
                    print(f"{tag}: retry failed — dropping this batch, training continues", flush=True)
            ACC = None""", "resilient update"),
    ("""        if ep % 25 == 0:
            print(f"{tag} ep{ep}: cr={m['cr']:.3f} viol={m['viol']:.3f}", flush=True)""",
     """        if ep % 25 == 0:
            print(f"{tag} ep{ep}: cr={m['cr']:.3f} viol={m['viol']:.3f}", flush=True)
            gc.collect()""", "periodic gc"),
], marker="resilient update")

ok_r = patch('run_campaign.py', [
    ("""    t0, done = time.time(), []
    if a.parallel <= 1:
        for cfg, s in jobs:
            done.append(launch(cfg, s, a.scale, a.episodes, a.lr))
    else:
        with ThreadPoolExecutor(max_workers=a.parallel) as ex:
            futs = [ex.submit(launch, cfg, s, a.scale, a.episodes, a.lr) for cfg, s in jobs]
            done = [f.result() for f in futs]""",
     """    t0 = time.time()
    def run_jobs(jl):
        if a.parallel <= 1:
            return [launch(cfg, s, a.scale, a.episodes, a.lr) for cfg, s in jl]
        with ThreadPoolExecutor(max_workers=a.parallel) as ex:
            futs = [ex.submit(launch, cfg, s, a.scale, a.episodes, a.lr) for cfg, s in jl]
            return [f.result() for f in futs]
    done = run_jobs(jobs)
    failed = [(c, s) for c, s, st, _ in done if st != "OK"]
    if failed:                                     # automatic retry pass
        print(f"[campaign] retry pass for {len(failed)} failed run(s)")
        done += run_jobs(failed)""", "retry pass"),
], marker="retry pass")

if os.path.isdir('__pycache__'):
    shutil.rmtree('__pycache__'); print("  cleared __pycache__")
print("== VERIFICATION ==")
a_ok = "resilient update" in io.open('train.py', encoding='utf-8').read()
b_ok = "retry pass" in io.open('run_campaign.py', encoding='utf-8').read()
print(f"  train.py resilient : {a_ok}")
print(f"  run_campaign retry : {b_ok}")
if a_ok and b_ok and ok_t and ok_r:
    print("PASS — at the next break, just re-run your same campaign command;")
    print("it will execute only the missing/failed runs.")
else:
    print("FAIL — see the output above."); sys.exit(1)
