"""¿Mejoran clasificación, forma, forma casa/fuera, nivel del rival y xG a las cuotas? Ejecuta: python backtest_contexto.py"""
import numpy as np, pandas as pd, data, features as F
rows = []
for div in data.LEAGUES:
    df = data.results(div)
    X = F.build(df)
    d = df.join(X)
    inv = 1 / d[["AvgH", "AvgD", "AvgA"]].astype(float)
    d[["pH", "pD", "pA"]] = (inv.T / inv.sum(1)).T.values
    o = 1 / d[["Avg>2.5", "Avg<2.5"]].astype(float)
    d["pO"] = o.iloc[:, 0] / o.sum(1)
    d["y"] = d["FTR"].map({"H": 0, "D": 1, "A": 2}); d["yO"] = (d.FTHG + d.FTAG > 2.5).astype(float)
    rows.append(d.assign(div=div))
D = pd.concat(rows).dropna(subset=["pH", "pO", "y"] + F.FEATS)
D = D[D.groupby(["div", "Season"]).cumcount() >= 0]
print("partidos", len(D), D.groupby("Season").size().to_dict())

def fit(Xtr, off, y, l2=1.0, it=3000, lr=0.05):
    k = off.shape[1]; W = np.zeros((Xtr.shape[1], k))
    for _ in range(it):
        z = off + Xtr @ W; z -= z.max(1, keepdims=True); p = np.exp(z); p /= p.sum(1, keepdims=True)
        Y = np.eye(k)[y]; g = Xtr.T @ (p - Y) / len(y) + l2 * W / len(y); g[:, 1] = 0  # empate = referencia
        W -= lr * g * 10
    return W
def pred(X, off, W):
    z = off + X @ W; z -= z.max(1, keepdims=True); p = np.exp(z); return p / p.sum(1, keepdims=True)
brier = lambda p, y: np.mean(np.sum((p - np.eye(p.shape[1])[y]) ** 2, 1))

for test in ("2627", "2526"):
    tr, te = D[D.Season != test], D[D.Season == test]
    mu, sd = tr[F.FEATS].mean(), tr[F.FEATS].std()
    Xtr, Xte = ((tr[F.FEATS] - mu) / sd).values, ((te[F.FEATS] - mu) / sd).values
    otr, ote = np.log(tr[["pH", "pD", "pA"]].values), np.log(te[["pH", "pD", "pA"]].values)
    W = fit(Xtr, otr, tr.y.values)
    pm, pf = te[["pH", "pD", "pA"]].values, pred(Xte, ote, W)
    print(f"\nTest {test} ({len(te)} partidos) 1X2  Brier mercado {brier(pm, te.y.values):.5f} | mercado+factores {brier(pf, te.y.values):.5f}")
    print("  pesos (local):", dict(zip(F.FEATS, W[:, 0].round(3))), "\n  pesos (visit):", dict(zip(F.FEATS, W[:, 2].round(3))))
    for f in F.FEATS:  # uno a uno
        j = F.FEATS.index(f); W1 = fit(Xtr[:, [j]], otr, tr.y.values)
        print(f"   solo {f:14s} {brier(pred(Xte[:, [j]], ote, W1), te.y.values):.5f}")
    # goles +2.5
    o2tr = np.c_[np.log(tr.pO), np.log(1 - tr.pO)]; o2te = np.c_[np.log(te.pO), np.log(1 - te.pO)]
    W2 = fit(np.abs(Xtr), o2tr, (1 - tr.yO.values).astype(int))
    print(f"  +2.5 Brier mercado {np.mean((te.pO - te.yO) ** 2):.5f} | +factores {np.mean((pred(np.abs(Xte), o2te, W2)[:, 0] - te.yO) ** 2):.5f}")
