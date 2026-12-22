"""Exoplanet Finder: interactive demo.   Run:  streamlit run app.py"""
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
import tensorflow as tf

st.set_page_config(page_title="Exoplanet Finder", page_icon="🔭", layout="wide")

GITHUB = "https://github.com/ilfamcc/exoplanet-finder"


@st.cache_resource
def load_model():
    return tf.keras.models.load_model("exoplanet_cnn.keras")


@st.cache_data
def load_data():
    return list(np.load("demo_data.npy", allow_pickle=True))


model, data = load_model(), load_data()
categories = list(dict.fromkeys(d["category"] for d in data))

plt.rcParams.update({"figure.facecolor": "none", "axes.facecolor": "none",
                     "axes.edgecolor": "#888", "axes.labelcolor": "#888",
                     "xtick.color": "#888", "ytick.color": "#888",
                     "axes.spines.top": False, "axes.spines.right": False})
DOT = "#4c9be8"
DIP = "#f0a040"

# ---------------- header ----------------
st.title("🔭 Exoplanet Finder")
st.markdown(
    "When a planet passes in front of its star, the star dims very slightly. "
    "But eclipsing binary stars and other effects make similar dips. "
    "This 1D CNN looks at a NASA Kepler light curve and decides **planet or false positive**. "
    "Every example below is from a star the model **never saw during training**."
)

# ---------------- sidebar ----------------
with st.sidebar:
    st.header("Choose a signal")
    cat = st.radio("Category", categories)
    items = [d for d in data if d["category"] == cat]
    labels = [f'{d["name"]}  ({d["period"]:.2f} d)' for d in items]
    choice = st.selectbox("Candidate", range(len(items)), format_func=lambda i: labels[i])
    st.divider()
    st.markdown(
        "**Test-set results** (1,138 signals)\n\n"
        "ROC-AUC **0.97** · PR-AUC **0.94**  \n"
        "Planet recall **95%** · Accuracy **89%**"
    )
    st.markdown(f"[Code on GitHub]({GITHUB})")

d = items[choice]

# ---------------- prediction ----------------
score = float(model.predict([d["glob"][None, :, None], d["loc"][None, :, None]], verbose=0)[0, 0])
pred_planet = score >= 0.5
truth = "Planet" if d["label"] == 1 else "False positive"

c1, c2, c3 = st.columns([1.2, 1, 1])
with c1:
    st.metric("Model verdict", "🪐 Planet" if pred_planet else "✖️ False positive",
              help="Planet if the score is at least 0.5")
    st.progress(score, text=f"Planet score: **{score:.3f}**")
with c2:
    st.metric("NASA label", truth)
    if pred_planet == (d["label"] == 1):
        st.success("Model agrees with NASA")
    else:
        st.error("Model disagrees with NASA")
with c3:
    st.metric("Orbital period", f'{d["period"]:.2f} days')
    depth = d["depth"]
    st.metric("Transit depth", f"{depth:,.0f} ppm" if np.isfinite(depth) else "n/a",
              help="Parts per million. 1,000 ppm = the star dims by 0.1%")

if d["name"] == "Kepler-90 i":
    st.info(
        "**Kepler-90i** is the planet Google's model found in 2017. Its dip is only about "
        "90 ppm deep, so the signal is buried in noise. This model misses it, which is "
        "its main weakness: very shallow, low signal-to-noise planets."
    )

# ---------------- raw light curve ----------------
st.subheader("1 · Raw light curve")
st.caption(f'Star KIC {d["kepid"]}: about 4 years of brightness measurements. '
           "Orange ticks mark when this candidate should transit.")
fig, ax = plt.subplots(figsize=(12, 2.6))
ax.plot(d["t"], d["f"], ".", ms=1, color=DOT, alpha=0.5)
lo, hi = np.nanpercentile(d["f"], [0.5, 99.5])
pad = (hi - lo) * 0.15
ax.set_ylim(lo - pad, hi + pad)
n0 = np.ceil((d["t"].min() - d["t0"]) / d["period"])
n1 = np.floor((d["t"].max() - d["t0"]) / d["period"])
if n1 - n0 < 400:
    for n in np.arange(n0, n1 + 1):
        ax.axvline(d["t0"] + n * d["period"], color=DIP, alpha=0.35, lw=0.8)
ax.set_xlabel("Time (days since Kepler start)")
ax.set_ylabel("Relative brightness")
st.pyplot(fig, use_container_width=True)

# ---------------- views ----------------
st.subheader("2 · What the model sees")
st.caption("The light curve is folded on the orbital period, so every transit stacks on top of the "
           "others, then binned and scaled so the deepest point is −1.")
v1, v2 = st.columns(2)
for col, view, title, note in [
    (v1, d["glob"], "Global view: the whole orbit",
     "Good for spotting a second, smaller dip, which is a sign of two stars eclipsing each other."),
    (v2, d["loc"], "Local view: zoomed in on the transit",
     "Shows the dip's shape. Planets tend to make U shapes, and eclipsing binaries V shapes."),
]:
    with col:
        fig, ax = plt.subplots(figsize=(6, 2.8))
        x = np.arange(len(view))
        ax.plot(x, view, ".", ms=4, color=DOT)
        ax.axvspan(len(view) * 0.45, len(view) * 0.55, color=DIP, alpha=0.12)
        ax.set_title(title, fontsize=11, color="#888")
        ax.set_xlabel("Bin"); ax.set_ylabel("Normalised brightness")
        st.pyplot(fig, use_container_width=True)
        st.caption(note)

# ---------------- about ----------------
with st.expander("How it works"):
    st.markdown(
        "1. **Data**: 7,549 Kepler Objects of Interest, labelled by NASA as confirmed planets or "
        "false positives, with light curves downloaded from MAST.\n"
        "2. **Cleaning**: stitch the quarters together, remove slow brightness changes in the star, "
        "and hide other planets' transits.\n"
        "3. **Views**: fold on the period and bin into a global view (201 bins) and a local view (101 bins).\n"
        "4. **Model**: a two-branch 1D CNN with about 439k parameters. "
        "Training, validation and test sets are split **by star**, so the test scores are honest.\n\n"
        "Based on Shallue & Vanderburg (2018), *Identifying Exoplanets with Deep Learning*."
    )
