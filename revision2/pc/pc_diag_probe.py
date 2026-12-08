"""Layer statistics and linear probes of a warm-started clone (numpy only; companion of pc_diag_clone.py).
Fit worlds 11100-11105, held-out worlds 11110-11112 (calibration block). Usage: python pc_diag_probe.py [arm]
Output: out/PC_DIAG_<arm>_probe.txt"""
import sys, numpy as np
import os; HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE); ARM=sys.argv[1] if len(sys.argv)>1 else 'OBC_L1'
import pc_diag_clone as D
X,Y,G = D.teacher_states(list(range(11100,11106)))
Xt,Yt,Gt = D.teacher_states(list(range(11110,11113)))
for s in (0,1):
    sd = D.load_pt(os.path.join(HERE,'runs',ARM,'ckpt',f'none_priv_{s}_tableVR1b.pt'))
    print('seed',s)
    def feats(x):
        z=x; out=[]
        for i in (0,3,6):
            z = z @ sd[f'body.{i}.weight'].T + sd[f'body.{i}.bias']
            m=z.mean(-1,keepdims=True); v=z.var(-1,keepdims=True)
            z=(z-m)/np.sqrt(v+1e-5)*sd[f'body.{i+1}.weight']+sd[f'body.{i+1}.bias']
            pre=z; z=np.tanh(z); out.append((pre,z))
        return out
    F=feats(X); Ft=feats(Xt)
    for li,(pre,z) in enumerate(F):
        print(f'  layer{li}: mean|pre| {np.abs(pre).mean():.2f} frac|z|>0.99 {(np.abs(z)>0.99).mean():.3f}  LN gain mean {np.abs(sd[f"body.{[1,4,7][li]}.weight"]).mean():.3f}  std of z over samples (mean over units) {z.std(0).mean():.3f}')
    mu = D.actor_mu(sd,X).reshape(len(X),-1,6)
    print('  priority means (target 1):', mu[:,:,3:].mean().round(3), 'std', mu[:,:,3:].std().round(3))
    print('  velocity means: mean', mu[:,:,:3].mean().round(4), 'std', mu[:,:,:3].std().round(4))
    print('  mu.weight row norm vel', np.linalg.norm(sd['mu.weight'].reshape(10,6,-1)[:,:3],axis=-1).mean().round(3), 'prio', np.linalg.norm(sd['mu.weight'].reshape(10,6,-1)[:,3:],axis=-1).mean().round(3), 'bias vel', np.abs(sd['mu.bias'].reshape(10,6)[:,:3]).mean().round(3),'bias prio', sd['mu.bias'].reshape(10,6)[:,3:].mean().round(3))
    # linear probe on each layer's features and on raw input
    Yv=Y[:,:,:2].reshape(len(Y),-1); Ytv=Yt[:,:,:2].reshape(len(Yt),-1)
    def probe(A,At,lam=1e-2):
        A1=np.c_[A,np.ones(len(A))]; At1=np.c_[At,np.ones(len(At))]
        W=np.linalg.solve(A1.T@A1+lam*np.eye(A1.shape[1]),A1.T@Yv)
        return np.mean((A1@W-Yv)**2), np.mean((At1@W-Ytv)**2)
    print('  zero-pred MSE (xy) train/test', np.mean(Yv**2).round(4), np.mean(Ytv**2).round(4))
    print('  probe raw input', np.round(probe(X,Xt),4))
    for li,(pre,z) in enumerate(F):
        print(f'  probe layer{li} feats', np.round(probe(z,Ft[li][1]),4))
