"""Build the small data bundle the Streamlit demo uses (demo_data.npy).

Picks examples from the TEST set only (stars the model never trained on),
plus all 8 Kepler-90 planets. Run once:  python export_demo.py
"""
import glob
import time

import lightkurve as lk
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import GroupShuffleSplit

from pipeline import make_views, mask_others, norm

PER_GROUP = 12          # examples per category
RAW_POINTS = 6000       # downsample raw light curves to keep the bundle small

koi = pd.read_csv("koi_labels.csv").set_index("kepoi_name")
model = tf.keras.models.load_model("exoplanet_cnn.keras")

# ---- rebuild exactly the same test split as notebook 2 ----
names, G, L, y, grp = [], [], [], [], []
for p in sorted(glob.glob("views/*.npz")):
    z = np.load(p)
    g, l = norm(z["glob"]), norm(z["loc"])
    if g is None or l is None or np.isnan(g).any() or np.isnan(l).any():
        continue
    names.append(p.split("/")[-1][:-4])
    G.append(g); L.append(l); y.append(int(z["label"])); grp.append(int(z["kepid"]))
G = np.array(G, np.float32)[..., None]
L = np.array(L, np.float32)[..., None]
y, grp, names = np.array(y), np.array(grp), np.array(names)
_, te = next(GroupShuffleSplit(1, test_size=0.15, random_state=42).split(G, y, grp))

score = model.predict([G[te], L[te]], verbose=0).ravel()
te_df = pd.DataFrame({"i": te, "name": names[te], "label": y[te], "score": score})

rng = np.random.default_rng(0)
def pick(df, n):
    return df.sample(min(n, len(df)), random_state=int(rng.integers(1e6)))

groups = {
    "Planet, correctly found": pick(te_df[(te_df.label == 1) & (te_df.score > 0.9)], PER_GROUP),
    "False positive, correctly rejected": pick(te_df[(te_df.label == 0) & (te_df.score < 0.1)], PER_GROUP),
    "Planet the model missed": pick(te_df[(te_df.label == 1) & (te_df.score < 0.5)], PER_GROUP),
    "False positive the model fell for": pick(te_df[(te_df.label == 0) & (te_df.score > 0.5)], PER_GROUP),
}

def raw_lc(kepid):
    z = np.load(f"lcs/{kepid}.npz")
    t, f = z["t"].astype(float), z["f"].astype(float)
    step = max(1, len(t) // RAW_POINTS)
    return t[::step].astype(np.float32), (f[::step] / np.nanmedian(f)).astype(np.float32)

out = []   # list of dicts
for cat, df in groups.items():
    for _, r in df.iterrows():
        k = koi.loc[r["name"]]
        t, f = raw_lc(int(k.kepid))
        out.append(dict(name=r["name"], category=cat, label=int(r.label),
                        kepid=int(k.kepid), period=float(k.koi_period),
                        t0=float(k.koi_time0bk), dur=float(k.koi_duration),
                        depth=float(k.koi_depth) if pd.notna(k.koi_depth) else np.nan,
                        glob=G[r.i, :, 0], loc=L[r.i, :, 0], t=t, f=f))

# ---- Kepler-90 (excluded from training) ----
def retry(fn, tries=8):
    for a in range(tries):
        try:
            return fn()
        except Exception as e:
            print(f"  retry {a+1}: {e.__class__.__name__}")
            time.sleep(15 * (a + 1))
    raise RuntimeError("gave up")

from astroquery.ipac.nexsci.nasa_exoplanet_archive import NasaExoplanetArchive
print("Downloading Kepler-90 ...")
k90 = retry(lambda: NasaExoplanetArchive.query_criteria(
    table="cumulative",
    select="kepoi_name,kepler_name,koi_period,koi_time0bk,koi_duration,koi_depth",
    where="kepid=11442793").to_pandas().sort_values("koi_period"))
pi = retry(lambda: NasaExoplanetArchive.query_criteria(
    table="pscomppars", select="pl_orbper,pl_tranmid,pl_trandur",
    where="pl_name like 'Kepler-90 i'").to_pandas())
lc = retry(lambda: lk.search_lightcurve("KIC 11442793", mission="Kepler", cadence="long")
           .download_all().stitch().remove_nans())

planets = [(r.kepler_name, r.koi_period, r.koi_time0bk, r.koi_duration, r.koi_depth)
           for r in k90.itertuples()]
planets.append(("Kepler-90 i", float(pi.pl_orbper[0]), float(pi.pl_tranmid[0]) - 2454833,
                float(pi.pl_trandur[0]), 89.0))
t_all = np.asarray(lc.time.value, float); f_all = np.asarray(lc.flux.value, float)
step = max(1, len(t_all) // RAW_POINTS)
for name, P, t0, dur, depth in planets:
    others = [(p[1], p[2], p[3]) for p in planets if p[0] != name]
    g, l = make_views(mask_others(lc, others), P, t0, dur)
    out.append(dict(name=name, category="Kepler-90 (never seen in training)", label=1,
                    kepid=11442793, period=P, t0=t0, dur=dur, depth=depth,
                    glob=norm(g).astype(np.float32), loc=norm(l).astype(np.float32),
                    t=t_all[::step].astype(np.float32),
                    f=(f_all[::step] / np.nanmedian(f_all)).astype(np.float32)))

# ---- save as one npz (object array of dicts) ----
np.save("demo_data.npy", np.array(out, dtype=object), allow_pickle=True)
print(f"Saved {len(out)} examples to demo_data.npy")
