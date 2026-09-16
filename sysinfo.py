"""System diagnostic for the TPA campaign. Run:  python sysinfo.py
Reports OS/CPU/RAM, NVIDIA GPU (via nvidia-smi), the installed torch build,
whether torch can use the GPU, a CPU-vs-GPU micro-benchmark, and a VERDICT
telling you the exact next command to run."""
import os, platform, subprocess, sys, time

def sh(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=20,
                              shell=isinstance(cmd, str)).stdout.strip()
    except Exception:
        return ""

print("=" * 62)
print("SYSTEM")
print(f"  OS      : {platform.system()} {platform.release()} ({platform.machine()})")
print(f"  Python  : {platform.python_version()}  @ {sys.executable}")
print(f"  CPU     : {platform.processor()}")
print(f"  Cores   : {os.cpu_count()}")
if platform.system() == "Windows":
    ram = sh('powershell -NoProfile "[math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory/1GB,1)"')
    if ram: print(f"  RAM     : {ram} GB")

print("=" * 62)
print("NVIDIA DRIVER / GPU (nvidia-smi)")
smi = sh(["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
          "--format=csv,noheader"])
if smi:
    print("  " + smi)
    cuda_max = sh("nvidia-smi").split("CUDA Version:")[-1].split("|")[0].strip() \
        if "CUDA Version" in sh("nvidia-smi") else "?"
    print(f"  Driver supports CUDA up to: {cuda_max}")
    HAS_NV = True
else:
    print("  nvidia-smi not found -> no NVIDIA driver/GPU visible")
    gpu = sh('powershell -NoProfile "(Get-CimInstance Win32_VideoController).Name"')
    if gpu: print(f"  Windows reports video adapter(s): {gpu}")
    HAS_NV = False

print("=" * 62)
print("PYTORCH BUILD")
try:
    import torch
    print(f"  torch   : {torch.__version__}")
    print(f"  built for CUDA : {torch.version.cuda}  "
          f"({'CPU-ONLY build' if torch.version.cuda is None else 'CUDA build'})")
    avail = torch.cuda.is_available()
    print(f"  torch.cuda.is_available(): {avail}")
    if avail:
        print(f"  GPU seen by torch: {torch.cuda.get_device_name(0)}, "
              f"{torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB VRAM")
    # micro-benchmark
    x = torch.randn(1536, 1536)
    t0 = time.time()
    for _ in range(30): _ = x @ x
    cpu_t = time.time() - t0
    print(f"  CPU matmul benchmark : {cpu_t:.2f} s")
    if avail:
        xg = x.cuda(); _ = xg @ xg; torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(30): _ = xg @ xg
        torch.cuda.synchronize()
        gpu_t = time.time() - t0
        print(f"  GPU matmul benchmark : {gpu_t:.2f} s  (~{cpu_t/max(gpu_t,1e-6):.1f}x faster)")
except ImportError:
    torch = None
    print("  torch not installed")
    avail = False

print("=" * 62)
print("VERDICT")
if torch is not None and avail:
    print("  READY: torch can use your GPU. Next command:")
    print("    python run_campaign.py --configs none --seeds 10 --scale tableV")
elif HAS_NV and (torch is None or torch.version.cuda is None):
    print("  NVIDIA GPU present, but your torch is the CPU-only build.")
    print("  Fix (one time, ~2.5 GB download):")
    print("    pip uninstall torch -y")
    print("    pip install torch --index-url https://download.pytorch.org/whl/cu126")
    print("  (if that errors, try cu124 or cu121 in the URL, or use the official")
    print("   selector at pytorch.org/get-started; your driver's max CUDA is above)")
    print("  Then re-run: python sysinfo.py  -> should say READY")
elif HAS_NV:
    print("  NVIDIA GPU present and torch is a CUDA build, but torch cannot see it.")
    print("  Usually a driver/CUDA mismatch: update the NVIDIA driver, or install the")
    print("  torch wheel matching the driver's max CUDA version shown above.")
else:
    print("  No NVIDIA GPU visible: CUDA is not possible on this machine")
    print("  (AMD/Intel graphics cannot run CUDA). Use the CPU locally for small")
    print("  runs and Google Colab's free T4 for the tableV campaign.")
print("=" * 62)
