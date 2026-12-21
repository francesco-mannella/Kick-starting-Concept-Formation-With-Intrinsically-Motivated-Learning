import glob, pickle, sys
import numpy as np, pandas as pd
from sklearn.cluster import KMeans
from scipy.stats import wilcoxon
sys.path.insert(0, "/home/fmannella/tmp/kss/ln/emp")
from emp_an import mi

E_DIR = "/home/fmannella/tmp/kss/ln/emp/"
POL = pickle.load(open("/home/fmannella/tmp/kss/fig7_backup/jobs_tmp/gsplit/w/policy.pkl", "rb"))
rows = []
for epoch in (50, 100, 250, 500):
    for seed in range(100, 110):
        fs = sorted(glob.glob(f"{E_DIR}out{epoch}/emp2_{seed}_{epoch:06d}_*.npz"))
        assert len(fs) == 4, (seed, epoch, len(fs))
        zs = [np.load(f) for f in fs]
        o = np.argsort(np.concatenate([z["idx"] for z in zs]))
        cat = lambda k, ax=0: np.concatenate([z[k] for z in zs], axis=ax)
        G = KMeans(6, n_init=50, random_state=0).fit_predict(POL[("early" if epoch <= 100 else "late", seed, epoch)].T)[cat("node0")[o]]
        C = np.unique(np.c_[cat("ctx")[o], np.round(cat("rot0")[o], 2)], axis=0, return_inverse=True)[1].ravel()
        assert len(np.unique(C)) == 9
        allp = np.concatenate([cat("p_free").astype(float), cat("P", 1).astype(float).reshape(-1, 5)])
        km = KMeans(8, n_init=10, random_state=0).fit(allp)
        rng = np.random.default_rng(seed)
        for name, e in (("touch", cat("e_free")[o]), ("posture", km.predict(cat("p_free").astype(float))[o])):
            null = []
            for _ in range(50):
                sh = G.copy()
                for v in range(9):
                    m = np.where(C == v)[0]; sh[m] = G[rng.permutation(m)]
                null.append(mi(e, sh, C))
            rows.append(dict(seed=seed, epoch=epoch, effect=name, eff=mi(e, G, C), null=np.mean(null)))
df = pd.DataFrame(rows)
df.to_csv(sys.argv[1], index=False)
print(df.groupby(["effect", "epoch"])[["eff", "null"]].mean().round(3))
for effect, d in df.groupby("effect"):
    w = d.pivot(index="seed", columns="epoch", values="eff")
    for a, b in ((50, 250), (100, 250)):
        print(effect, a, b, "up", (w[b] > w[a]).sum(), "p", round(wilcoxon(w[a], w[b]).pvalue, 3))
