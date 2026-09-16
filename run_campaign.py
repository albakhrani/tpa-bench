"""Resume-safe campaign runner (Windows/Linux/Colab). Examples:
  python run_campaign.py --configs none --seeds 10 --scale tableV        # first milestone
  python run_campaign.py --configs none,S,SL,SLG,window,lstm,attn --seeds 10 --scale tableV
  python run_campaign.py --configs SLG --seeds 10 --parallel 2           # two runs at once
Already-finished runs (complete results JSON) are skipped automatically, so you can
stop any time (Ctrl+C) and re-run the same command to continue where you left off."""
import argparse, json, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor

def is_done(cfg, seed, scale, episodes, regime='R0'):
    scale = scale if regime == 'R0' else scale + regime
    f = os.path.join("results", f"{cfg}_{seed}_{scale}.json")
    if not os.path.exists(f):
        return False
    try:
        return len(json.load(open(f))) >= episodes
    except Exception:
        return False

def launch(cfg, seed, scale, episodes, lr, bc, regime='R0'):
    t0 = time.time()
    cmd = [sys.executable, "train.py", "--config", cfg, "--seed", str(seed),
           "--episodes", str(episodes), "--scale", scale, "--lr", str(lr),
           "--bc_init", str(bc), "--regime", regime]
    r = subprocess.run(cmd)
    mins = (time.time() - t0) / 60
    status = "OK" if r.returncode == 0 else f"FAILED(code {r.returncode})"
    print(f"[campaign] {cfg} seed{seed}: {status} in {mins:.1f} min", flush=True)
    return (cfg, seed, status, mins)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--configs", default="none",
                   help="comma list from: none,S,SL,SLG,window,lstm,attn")
    p.add_argument("--seeds", type=int, default=10)
    p.add_argument("--episodes", type=int, default=1000)
    p.add_argument("--scale", default="tableV")
    p.add_argument("--lr", type=float, default=3e-4)   # aligned with train.py (P0 ran at 1e-3 — documented)
    p.add_argument("--bc_init", type=int, default=0, help="BC warm-start episodes per run")
    p.add_argument("--regime", default="R0")
    p.add_argument("--parallel", type=int, default=1,
                   help="simultaneous runs; keep 1 on a laptop GPU unless RAM/VRAM allow more")
    a = p.parse_args()
    jobs = []
    for cfg in [c.strip() for c in a.configs.split(",") if c.strip()]:
        for s in range(a.seeds):
            if is_done(cfg, s, a.scale, a.episodes, a.regime):
                print(f"[campaign] skip {cfg} seed{s} (already complete)")
            else:
                jobs.append((cfg, s))
    print(f"[campaign] {len(jobs)} runs to execute, parallel={a.parallel}")
    t0 = time.time()
    def run_jobs(jl):
        if a.parallel <= 1:
            return [launch(cfg, s, a.scale, a.episodes, a.lr, a.bc_init, a.regime) for cfg, s in jl]
        with ThreadPoolExecutor(max_workers=a.parallel) as ex:
            futs = [ex.submit(launch, cfg, s, a.scale, a.episodes, a.lr, a.bc_init, a.regime) for cfg, s in jl]
            return [f.result() for f in futs]
    done = run_jobs(jobs)
    failed = [(c, s) for c, s, st, _ in done if st != "OK"]
    if failed:                                     # automatic retry pass
        print(f"[campaign] retry pass for {len(failed)} failed run(s)")
        done += run_jobs(failed)
    hrs = (time.time() - t0) / 3600
    ok = sum(1 for d in done if d[2] == "OK")
    print(f"[campaign] finished: {ok}/{len(done)} OK in {hrs:.2f} h")
    if done:
        avg = sum(d[3] for d in done) / len(done)
        print(f"[campaign] average {avg:.1f} min/run -> plan remaining sessions accordingly")
    print("[campaign] now run:  python analyze.py", a.scale, "cr")

if __name__ == "__main__":
    main()
