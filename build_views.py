import os, re, sys, time, shutil, warnings
import numpy as np
import pandas as pd
import requests
import lightkurve as lk
from concurrent.futures import ThreadPoolExecutor, as_completed
from pipeline import make_views, mask_others

warnings.filterwarnings("ignore")
os.makedirs("views", exist_ok=True)
os.makedirs("lcs", exist_ok=True)

BASE = "https://archive.stsci.edu/missions/kepler/lightcurves"
KEPLER90 = 11442793
WORKERS = 5
TIMEOUT = (10, 60)   # 10 s to connect, 60 s max silence while downloading

koi = pd.read_csv("koi_labels.csv").dropna(subset=["koi_period", "koi_time0bk", "koi_duration"])

def star_files(kepid):
    """List this star's long-cadence light-curve files straight from NASA's file server."""
    k = f"{int(kepid):09d}"
    url = f"{BASE}/{k[:4]}/{k}/"
    r = requests.get(url, timeout=TIMEOUT)
    r.raise_for_status()
    names = sorted(set(re.findall(r"kplr\d{9}-\d{13}_llc\.fits", r.text)))
    return [url + n for n in names]

def download(url, path):
    for attempt in range(5):
        try:
            with requests.get(url, stream=True, timeout=TIMEOUT) as r:
                r.raise_for_status()
                with open(path + ".part", "wb") as f:
                    for chunk in r.iter_content(1 << 16):
                        f.write(chunk)
            with open(path + ".part", "rb") as f:
                if f.read(6) != b"SIMPLE":          # every real FITS file starts with "SIMPLE"
                    raise IOError("server sent an error page instead of the file")
            os.replace(path + ".part", path)
            return
        except Exception:
            if attempt == 4:
                raise
            time.sleep(10 * (attempt + 1))          # wait 10 s, 20 s, 30 s, 40 s before retrying

def get_lc(kepid):
    path = f"lcs/{int(kepid)}.npz"
    if os.path.exists(path):
        z = np.load(path)
        return lk.LightCurve(time=z["t"], flux=z["f"], flux_err=z["e"])
    d = f"lk_tmp_script/{int(kepid)}"
    os.makedirs(d, exist_ok=True)
    try:
        urls = star_files(kepid)
        if not urls:
            raise RuntimeError("no light-curve files found")
        parts = []
        for u in urls:
            p = os.path.join(d, u.rsplit("/", 1)[1])
            download(u, p)
            parts.append(lk.read(p))
        lc = lk.LightCurveCollection(parts).stitch().remove_nans()
        np.savez_compressed(path, t=lc.time.value,
                            f=lc.flux.value.astype(np.float32),
                            e=lc.flux_err.value.astype(np.float32))
        return lk.LightCurve(time=lc.time.value, flux=lc.flux.value, flux_err=lc.flux_err.value)
    finally:
        shutil.rmtree(d, ignore_errors=True)

def process_star(kepid):
    rows = koi[koi.kepid == kepid]
    todo = [r for r in rows.itertuples() if not os.path.exists(f"views/{r.kepoi_name}.npz")]
    if not todo and os.path.exists(f"lcs/{int(kepid)}.npz"):
        return kepid, "skipped"
    try:
        lc = get_lc(kepid)
    except Exception as e:
        return kepid, f"download failed: {e}"
    for r in todo:
        others = [(o.koi_period, o.koi_time0bk, o.koi_duration)
                  for o in rows.itertuples() if o.kepoi_name != r.kepoi_name]
        try:
            g, l = make_views(mask_others(lc, others), r.koi_period, r.koi_time0bk, r.koi_duration)
            if g is None or l is None:
                continue
            np.savez(f"views/{r.kepoi_name}.npz", glob=g, loc=l,
                     label=int(r.koi_disposition == "CONFIRMED"), kepid=int(kepid))
        except Exception as e:
            print(f"  {r.kepoi_name} view failed: {e}", flush=True)
    return kepid, "ok"

if __name__ == "__main__":
    # quick check that NASA's file server is reachable
    n = len(star_files(KEPLER90))
    print(f"File server OK: Kepler-90 has {n} files", flush=True)
    if n == 0:
        sys.exit("Could not list files. Stopping.")

    stars = koi.loc[koi.kepid != KEPLER90, "kepid"].unique()
    np.random.default_rng(0).shuffle(stars)
    print(len(stars), "stars total", flush=True)

    t0, done, failed = time.time(), 0, 0
    ex = ThreadPoolExecutor(max_workers=WORKERS)
    try:
        futs = [ex.submit(process_star, k) for k in stars]
        for fu in as_completed(futs):
            kid, status = fu.result()
            done += 1
            if status not in ("ok", "skipped"):
                failed += 1
                with open("failed.csv", "a") as f:
                    f.write(f"{kid},{status.replace(',', ';')}\n")
            if done % 10 == 0:
                print(f"{done}/{len(stars)} stars | {(time.time()-t0)/60:.1f} min | "
                      f"failed {failed} | lcs saved {len(os.listdir('lcs'))}", flush=True)
    except KeyboardInterrupt:
        print("\nStopping... (finished stars are saved)", flush=True)
        os._exit(1)
    print("All done. Views:", len(os.listdir("views")), flush=True)