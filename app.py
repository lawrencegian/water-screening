"""
app.py - Water Screening dashboard (Streamlit), dark neon dashboard style.
Run:  streamlit run app.py
Needs (same folder): model.joblib, model_meta.json, results.json, kenya_water_quality.csv
Optional: .streamlit/config.toml (dark theme colours)
"""
import json
from datetime import datetime
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd
import streamlit as st

BASE = Path(__file__).resolve().parent
MODEL_FILE, META_FILE = BASE / "model.joblib", BASE / "model_meta.json"
RESULTS_FILE, DATA_FILE = BASE / "results.json", BASE / "kenya_water_quality.csv"
HISTORY_FILE = BASE / "prediction_history.csv"
BLOCK = 2520

FEATURES = ["pH", "TDS_ppm", "Turbidity_NTU", "Temperature_C"]
WIDGET_KEYS = {"pH": "in_ph", "TDS_ppm": "in_tds", "Turbidity_NTU": "in_turb",
               "Temperature_C": "in_temp"}
HARD_LIMITS = {"pH": (1.0, 14.0), "TDS_ppm": (0.0, 5000.0),
               "Turbidity_NTU": (0.0, 200.0), "Temperature_C": (1.0, 50.0)}
DEFAULTS = {"pH": 7.2, "TDS_ppm": 180.0, "Turbidity_NTU": 1.5, "Temperature_C": 22.0}
LOW_CONFIDENCE = 0.75

# palette taken from the reference dashboard
INK, PANEL, LINE = "#07080a", "#0f1114", "#1e2127"
TEXT, MUTED = "#e9edf2", "#8b93a1"
BLUE, CYAN, PINK, PURPLE, GREEN, LIME = ("#2f8cff", "#25d5e6", "#ff8fb8",
                                         "#b072d8", "#5ee89a", "#b6f35b")
AMBER = "#ffb454"


# ----------------------------------------------------------- pure logic
def predict_unsafe_probability(model, values):
    row = pd.DataFrame([[float(values[f]) for f in FEATURES]], columns=FEATURES)
    return float(model.predict_proba(row)[0, 1])


def predict_table(model, df):
    p = model.predict_proba(df[FEATURES])[:, 1]
    out = df.copy()
    out["P_unsafe"] = np.round(p, 4)
    out["Prediction"] = np.where(p >= 0.5, "Unsafe", "Safe")
    out["Confidence"] = np.round(np.maximum(p, 1 - p), 4)
    return out


def fmt_pct(p):
    """Show probabilities honestly: never print a flat 100% or 0%."""
    if p >= 0.995:
        return ">99%"
    if p < 0.005:
        return "<1%"
    return f"{p:.0%}"


def reference_flags(v):
    """Readings outside general WHO drinking-water reference ranges (hints only)."""
    flags = []
    if not 6.5 <= v["pH"] <= 8.5:
        flags.append(f"pH {v['pH']:.2f} is outside the usual 6.5 to 8.5 range")
    if v["TDS_ppm"] > 600:
        flags.append(f"TDS {v['TDS_ppm']:.0f} ppm is above 600 ppm (high minerals, poor taste)")
    if v["Turbidity_NTU"] > 5:
        flags.append(f"Turbidity {v['Turbidity_NTU']:.1f} NTU is above 5 NTU (visibly cloudy)")
    return flags


def out_of_training_range(v, ranges):
    return [f"{f} = {v[f]:g} (model saw {ranges[f][0]:g} to {ranges[f][1]:g})"
            for f in FEATURES if not ranges[f][0] <= v[f] <= ranges[f][1]]


def far_out_of_range(v, ranges, margin=0.25):
    """Readings so far outside what the model saw (more than 25% of the training
    range beyond its edge) that any prediction would be a guess."""
    far = []
    for f in FEATURES:
        lo, hi = ranges[f]
        tol = (hi - lo) * margin
        if v[f] < lo - tol or v[f] > hi + tol:
            far.append(f"{f} = {v[f]:g} (model saw {lo:g} to {hi:g})")
    return far


def drivers(model, v):
    """How much each reading pushed the result toward Unsafe or Safe."""
    try:
        scaler = model.named_steps["standardscaler"]
        lr = model.named_steps["logisticregression"]
        row = pd.DataFrame([[float(v[f]) for f in FEATURES]], columns=FEATURES)
        contrib = lr.coef_[0] * scaler.transform(row)[0]
        total = np.abs(contrib).sum() or 1.0
        res = pd.DataFrame({"Reading": FEATURES, "Value": [v[f] for f in FEATURES],
                            "Share of decision (%)": np.round(100 * np.abs(contrib) / total, 1),
                            "Pushes toward": np.where(contrib > 0, "Unsafe", "Safe")})
        return res.sort_values("Share of decision (%)", ascending=False).reset_index(drop=True)
    except Exception:
        return None


def normalise_columns(df):
    def key(s):
        return str(s).lower().replace(" ", "").replace("_", "").replace("-", "")
    lookup = {key(f): f for f in FEATURES + ["Label"]}
    return df.rename(columns={c: lookup.get(key(c), c) for c in df.columns})


def validate_upload(df):
    df = normalise_columns(df)
    missing = [f for f in FEATURES if f not in df.columns]
    if missing:
        return None, [f"Missing column(s): {', '.join(missing)}. Expected: {', '.join(FEATURES)}"]
    problems = []
    for f in FEATURES:
        df[f] = pd.to_numeric(df[f], errors="coerce")
    bad = df[FEATURES].isna().any(axis=1)
    if bad.any():
        problems.append(f"{int(bad.sum())} row(s) had empty or non-numeric values and were skipped")
    df = df[~bad]
    for f, (lo, hi) in HARD_LIMITS.items():
        out = ~df[f].between(lo, hi)
        if out.any():
            problems.append(f"{int(out.sum())} row(s) had impossible {f} values "
                            f"(outside {lo:g} to {hi:g}) and were skipped")
            df = df[~out]
    if df.empty:
        return None, problems + ["No valid rows left to screen."]
    return df.reset_index(drop=True), problems


def merge_uploads(named):
    """named = list of (file name, raw DataFrame). Check each file, skip what can't be
    used, and combine the rest. Returns (combined DataFrame or None, list of notes)."""
    parts, notes = [], []
    for name, raw in named:
        df, problems = validate_upload(raw)
        if df is None:
            notes.append(f"{name} skipped: " + "; ".join(problems))
            continue
        notes += [f"{name}: {p}" for p in problems]
        df.insert(0, "Source_file", name)
        parts.append(df)
    if not parts:
        return None, notes
    return pd.concat(parts, ignore_index=True), notes


def file_summary(res):
    g = res.groupby("Source_file", sort=False)["Prediction"]
    return g.agg(Rows="size",
                 **{"Needs treatment": lambda x: int((x == "Unsafe").sum()),
                    "Looks safe": lambda x: int((x == "Safe").sum())}
                 ).reset_index().rename(columns={"Source_file": "Source file"})


def history_load():
    if HISTORY_FILE.exists():
        try:
            return pd.read_csv(HISTORY_FILE)
        except Exception:
            pass
    return pd.DataFrame(columns=["Time"] + FEATURES + ["Prediction", "Confidence", "Input"])


def history_add(values, prediction, confidence, source):
    row = {"Time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
           **{f: values[f] for f in FEATURES},
           "Prediction": prediction, "Confidence": round(confidence, 4), "Input": source}
    pd.concat([history_load(), pd.DataFrame([row])], ignore_index=True).to_csv(
        HISTORY_FILE, index=False)


def test_pool(df, test_blocks):
    return df[np.isin(np.arange(len(df)) // BLOCK, test_blocks)]


# -------------------------------------------------------------- charts
# Each returns a matplotlib figure; the page just displays it.
def _base(figsize=(6.2, 3.2)):
    fig, ax = plt.subplots(figsize=figsize)
    fig.patch.set_facecolor(PANEL)
    ax.set_facecolor(PANEL)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(colors=MUTED, labelsize=8, length=0)
    ax.grid(axis="y", color=LINE, lw=0.8)
    ax.set_axisbelow(True)
    return fig, ax


def _k(x, _):
    return f"{x/1000:g}K" if x >= 1000 else f"{x:g}"


def hist_chart(df, col, color, marker=None, unit="", show_share=True):
    """Bars = how many readings; pink line = share of them that are Unsafe
    (hidden when show_share is False)."""
    fig, ax = _base()
    counts, edges = np.histogram(df[col], bins=40)
    mid, w = (edges[:-1] + edges[1:]) / 2, edges[1] - edges[0]
    ax.bar(mid, counts, width=w * 0.85, color=color)
    ax.yaxis.set_major_formatter(FuncFormatter(_k))
    if show_share:
        ax2 = ax.twinx()
        for s in ax2.spines.values():
            s.set_visible(False)
        unsafe, _ = np.histogram(df.loc[df["Label"] == "Unsafe", col], bins=edges)
        share = np.divide(unsafe, counts, out=np.zeros(len(counts)), where=counts > 0) * 100
        share[counts < 100] = np.nan          # too few readings to trust the share
        ax2.plot(mid, share, color=PINK, lw=2)
        ax2.set_ylim(0, 100)
        ax2.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:.0f} %"))
        ax2.tick_params(colors=MUTED, labelsize=8, length=0)
    if marker is not None:
        ax.axvline(marker, color="#9fd0ff", ls="--", lw=1.6)
        ax.text(marker, ax.get_ylim()[1] * 0.97, f"  Your reading: {marker:g}{unit}",
                color="#9fd0ff", fontsize=9, va="top", ha="left" if marker < mid.mean() else "right")
    handles = [Patch(color=color, label="Readings")]
    if show_share:
        handles.append(Line2D([0], [0], color=PINK, lw=2, label="Share unsafe"))
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False,
               labelcolor=MUTED, fontsize=8)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    return fig


def drivers_chart(d):
    fig, ax = _base((6.2, 2.6))
    d = d.iloc[::-1]
    vals = np.where(d["Pushes toward"] == "Unsafe", 1, -1) * d["Share of decision (%)"]
    ax.barh(d["Reading"], vals, color=[PINK if v > 0 else BLUE for v in vals], height=0.55)
    ax.axvline(0, color=MUTED, lw=0.8)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=LINE, lw=0.8)
    ax.set_xlim(-100, 100)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{abs(x):.0f} %"))
    ax.tick_params(axis="y", colors=TEXT, labelsize=9)
    ax.set_xlabel("<- pushes toward Safe        pushes toward Unsafe ->", color=MUTED, fontsize=8)
    fig.tight_layout()
    return fig


def noise_chart(results):
    fig, ax = _base()
    lv = sorted(results["noise_robustness"], key=float)
    for name, color, label in (("TDS threshold rule", PINK, "TDS rule"),
                               ("Logistic Regression", BLUE, "Logistic Regression"),
                               ("Random Forest", CYAN, "Random Forest")):
        ax.plot([float(x) for x in lv],
                [results["noise_robustness"][x][name]["f1_unsafe"] for x in lv],
                color=color, lw=2.2, marker="o", ms=4, label=label)
    ax.set_xlabel("Sensor noise added (x each reading's std)", color=MUTED, fontsize=8)
    ax.set_ylim(0.6, 1.02)
    ax.legend(frameon=False, labelcolor=MUTED, fontsize=8, loc="lower left")
    fig.tight_layout()
    return fig


def ablation_chart(results):
    fig, ax = _base()
    names = list(results["ablation"])
    x = np.arange(len(names))
    for i, (m, color) in enumerate((("Logistic Regression", BLUE), ("Random Forest", CYAN))):
        ax.bar(x + (i - 0.5) * 0.38, [results["ablation"][n][m]["f1_unsafe"] for n in names],
               width=0.36, color=color, label=m)
    ax.set_xticks(x, [n.replace(" & ", "\n& ").replace("Without", "No") for n in names])
    ax.set_ylim(0.5, 1.02)
    fig.legend(handles=[Patch(color=BLUE, label="Logistic Regression"),
                        Patch(color=CYAN, label="Random Forest")],
               loc="lower center", ncol=2, frameon=False, labelcolor=MUTED, fontsize=8)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    return fig


def confusion_chart(c):
    fig, ax = _base((3.6, 3.0))
    cm = np.array([[c["TN"], c["FP"]], [c["FN"], c["TP"]]])
    ax.imshow(cm, cmap=LinearSegmentedColormap.from_list("d", [PANEL, BLUE]))
    ax.grid(False)
    ax.set_xticks([0, 1], ["Safe", "Unsafe"])
    ax.set_yticks([0, 1], ["Safe", "Unsafe"])
    ax.set_xlabel("Predicted", color=MUTED, fontsize=8)
    ax.set_ylabel("Actual", color=MUTED, fontsize=8)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center", color=TEXT,
                    fontsize=11, fontweight="bold")
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------ CSS
CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Montserrat:wght@500;600;700;800&display=swap');
html, body, .stApp, .stApp * {{ font-family: 'Montserrat', 'Segoe UI', sans-serif; }}
.stApp [data-testid="stIconMaterial"], .stApp .material-symbols-rounded, .stApp .material-icons {{
         font-family: 'Material Symbols Rounded', 'Material Icons' !important; }}
.stApp {{ background: {INK}; color: {TEXT}; }}
[data-testid="stHeader"] {{ background: transparent; }}
.block-container {{ max-width: 1300px; padding-top: 1.6rem; }}
.title {{ font-size: 1.55rem; font-weight: 800; letter-spacing: .01em; color: #fff;
         text-transform: uppercase; margin: 0 0 .2rem; }}
.title .dim {{ color: {MUTED}; }}
.sub {{ color: {MUTED}; font-size: .85rem; margin-bottom: 1rem; }}
[class*="st-key-panel_"] {{ background: {PANEL}; border: 1px solid {LINE};
         border-radius: 10px; padding: 14px 18px 10px; }}
.ph {{ font-size: .76rem; font-weight: 700; letter-spacing: .07em; color: #9aa1ad;
      text-transform: uppercase; padding: 0 0 10px; }}
.kpis {{ display: grid; grid-template-columns: 1.7fr 1fr 1fr 1.2fr; gap: 18px; margin: 4px 0 12px; }}
.kl {{ color: var(--c); font-weight: 600; font-size: .82rem; padding-bottom: 5px; white-space: nowrap;
      border-bottom: 1px solid #2a2e36; }}
.kv {{ color: var(--c); font-weight: 800; font-size: 2.1rem; line-height: 1.15; margin-top: 8px; }}
@media (max-width: 800px) {{ .kpis {{ grid-template-columns: repeat(2, 1fr); }} }}
.stTabs [data-baseweb="tab-list"] {{ gap: 4px; border-bottom: 1px solid {LINE}; }}
.stTabs [data-baseweb="tab"] {{ color: {MUTED}; font-weight: 700; text-transform: uppercase;
         letter-spacing: .05em; font-size: .8rem; }}
.stTabs [aria-selected="true"] {{ color: #fff; }}
.stTabs [data-baseweb="tab-highlight"] {{ background: {BLUE}; }}
[data-testid="stWidgetLabel"] p {{ color: {MUTED}; font-size: .72rem; font-weight: 700;
         letter-spacing: .08em; text-transform: uppercase; }}
[data-baseweb="input"], [data-baseweb="base-input"], .stNumberInput input {{
         background: #0b0d10 !important; color: {TEXT} !important; }}
.stButton > button, .stDownloadButton > button {{ background: #14171c; color: {TEXT};
         border: 1px solid #262a32; border-radius: 6px; font-weight: 700; }}
.stButton > button:hover, .stDownloadButton > button:hover {{ border-color: {BLUE}; color: #fff; }}
.stButton > button[kind="primary"], button[data-testid="stBaseButton-primary"] {{
         background: {BLUE}; border-color: {BLUE}; color: #fff; }}
.note {{ border-left: 3px solid var(--c); padding: 6px 12px; margin: 6px 0; color: {TEXT};
        background: #12151a; font-size: .86rem; border-radius: 0 6px 6px 0; }}
</style>
"""


# ------------------------------------------------------------ UI helpers
def panel(key):
    try:
        return st.container(border=True, key=f"panel_{key}")
    except TypeError:               # very old Streamlit without key=
        return st.container(border=True)


def head(text):
    st.markdown(f'<div class="ph">{text}</div>', unsafe_allow_html=True)


def kpis(items):
    html = "".join(f'<div style="--c:{c}"><div class="kl">{l}</div><div class="kv">{v}</div></div>'
                   for l, v, c in items)
    st.markdown(f'<div class="kpis">{html}</div>', unsafe_allow_html=True)


def note(text, color):
    st.markdown(f'<div class="note" style="--c:{color}">{text}</div>', unsafe_allow_html=True)


def show(fig):
    st.pyplot(fig, clear_figure=True)
    plt.close(fig)


@st.cache_resource
def load_artifacts():
    missing = [p.name for p in (MODEL_FILE, META_FILE, RESULTS_FILE) if not p.exists()]
    if missing:
        return None, None, None, missing
    return (joblib.load(MODEL_FILE), json.loads(META_FILE.read_text()),
            json.loads(RESULTS_FILE.read_text()), [])


@st.cache_data
def load_data():
    return pd.read_csv(DATA_FILE) if DATA_FILE.exists() else None


def init_state():
    for f in FEATURES:
        st.session_state.setdefault(WIDGET_KEYS[f], DEFAULTS[f])
    st.session_state.setdefault("sample_note", "")
    st.session_state.setdefault("last", None)


def load_sample(kind, pool):
    row = pool[pool["Label"] == kind].sample(1).iloc[0]
    for f in FEATURES:
        lo, hi = HARD_LIMITS[f]
        st.session_state[WIDGET_KEYS[f]] = float(min(max(row[f], lo), hi))
    st.session_state["sample_note"] = (f"Loaded a real held-out test reading "
                                       f"(actual label: {kind}). Edit the numbers to try your own.")


# ------------------------------------------------------------------ tabs
def tab_check(model, meta, data, pool):
    left, right = st.columns([1, 1.25])
    with left, panel("input"):
        head("Check a sample")
        if pool is not None:
            a, b = st.columns(2)
            a.button("Load Safe sample", on_click=load_sample, args=("Safe", pool))
            b.button("Load Unsafe sample", on_click=load_sample, args=("Unsafe", pool))
        if st.session_state["sample_note"]:
            note(st.session_state["sample_note"], CYAN)
        a, b = st.columns(2)
        L = HARD_LIMITS
        values = {
            "pH": a.number_input("pH", *L["pH"], step=0.1, key=WIDGET_KEYS["pH"]),
            "TDS_ppm": b.number_input("TDS (ppm)", *L["TDS_ppm"], step=10.0,
                                      key=WIDGET_KEYS["TDS_ppm"]),
            "Turbidity_NTU": a.number_input("Turbidity (NTU)", *L["Turbidity_NTU"], step=0.5,
                                            key=WIDGET_KEYS["Turbidity_NTU"]),
            "Temperature_C": b.number_input("Temperature (°C)", *L["Temperature_C"], step=0.5,
                                            key=WIDGET_KEYS["Temperature_C"]),
        }
        if st.button("Check water", type="primary"):
            v = {k: float(x) for k, x in values.items()}
            far = far_out_of_range(v, meta["feature_ranges_train"])
            if far:
                st.session_state["last"] = {"v": v, "p": None, "far": far}
            else:
                p = predict_unsafe_probability(model, v)
                st.session_state["last"] = {"v": v, "p": p, "far": []}
                history_add(v, "Unsafe" if p >= 0.5 else "Safe", max(p, 1 - p), "manual entry")

    last = st.session_state["last"]
    with right, panel("result"):
        head("Latest result")
        if last is None:
            note("Enter four readings and press <b>Check water</b>. You can also load a real "
                 "test sample first.", BLUE)
        elif last["p"] is None:
            kpis([("Result", "UNRELIABLE", AMBER), ("Confidence", "n/a", MUTED),
                  ("Chance unsafe", "n/a", MUTED), ("TDS rule says", "n/a", MUTED)])
            note("These readings are far outside the range the model learned from, so any "
                 "prediction would be a guess and none is shown: " + "; ".join(last["far"]) +
                 ". Check the meter readings, or test with a calibrated meter.", AMBER)
            note("This check was not saved to History.", BLUE)
        else:
            v, p = last["v"], last["p"]
            unsafe, conf = p >= 0.5, max(p, 1 - p)
            rule = "Unsafe" if v["TDS_ppm"] > meta["tds_rule_threshold_ppm"] else "Safe"
            kpis([("Result", "NEEDS TREATMENT" if unsafe else "LOOKS SAFE", PINK if unsafe else GREEN),
                  ("Confidence", fmt_pct(conf), CYAN), ("Chance unsafe", fmt_pct(p), PURPLE),
                  ("TDS rule says", rule, LIME)])
            if conf < LOW_CONFIDENCE:
                note("Close call. Please confirm with laboratory testing.", PINK)
            odd = out_of_training_range(v, meta["feature_ranges_train"])
            if odd:
                note("Some readings are outside the range the model was trained on, so the "
                     "result may be unreliable: " + "; ".join(odd), PINK)
            note("Confidence shows how closely these readings resemble the training data, not "
                 "laboratory certainty. Even a very high value can be wrong.", BLUE)
            note("Automated screening estimate, not an official water test. Confirm important "
                 "results with a laboratory.", BLUE)

    v = last["v"] if last else None
    unreliable = bool(last) and last["p"] is None
    vm = None if unreliable else v          # no marker line for unreliable results
    c1, c2 = st.columns(2)
    if data is not None:
        with c1, panel("tds"):
            head("TDS vs share unsafe")
            show(hist_chart(data, "TDS_ppm", BLUE, vm["TDS_ppm"] if vm else None, " ppm",
                           show_share=not unreliable))
            if unreliable:
                st.caption("Your reading and the share-unsafe line are hidden because the result is unreliable.")
        with c2, panel("turb"):
            head("Turbidity vs share unsafe")
            show(hist_chart(data, "Turbidity_NTU", CYAN, vm["Turbidity_NTU"] if vm else None, " NTU",
                           show_share=not unreliable))
            if unreliable:
                st.caption("Your reading and the share-unsafe line are hidden because the result is unreliable.")

    c1, c2 = st.columns(2)
    with c1, panel("drivers"):
        head("What drove this result")
        d = drivers(model, v) if v and last["p"] is not None else None
        if d is not None:
            show(drivers_chart(d))
        else:
            note("Run a check to see which readings mattered most.", BLUE)
    with c2, panel("flags"):
        head("Reference check")
        if v is None:
            note("Run a check to compare your readings with general drinking-water ranges.", BLUE)
        else:
            flags = reference_flags(v)
            for fl in flags:
                note(fl, PINK)
            if not flags:
                note("pH, TDS and turbidity are all inside the general reference ranges.", GREEN)
            st.caption("Ranges follow general WHO drinking-water guidance. Local standards such "
                       "as the Philippine National Standards for Drinking Water may differ.")


def tab_csv(model, pool):
    with panel("csv"):
        head("Screen many samples from a CSV")
        st.write(f"Columns needed: **{', '.join(FEATURES)}**. An optional `Label` column "
                 f"(Safe/Unsafe) lets the app check itself. You can upload several files at once.")
        template = pd.DataFrame([DEFAULTS, {"pH": 8.1, "TDS_ppm": 1100.0,
                                             "Turbidity_NTU": 25.0, "Temperature_C": 27.0}])
        a, b = st.columns(2)
        a.download_button("Download blank template", template.to_csv(index=False),
                          "template.csv", "text/csv")
        if pool is not None:
            demo = pd.concat([pool[pool["Label"] == k].sample(25, random_state=1)
                              for k in ("Safe", "Unsafe")]).sample(frac=1, random_state=1)
            b.download_button("Download 50 test samples (with labels)",
                              demo[FEATURES + ["Label"]].to_csv(index=False),
                              "test_samples.csv", "text/csv")
        ups = st.file_uploader("Upload one or more CSV files", type=["csv"],
                               accept_multiple_files=True)
    if not ups:
        return
    named, notes = [], []
    for up in ups:
        try:
            named.append((up.name, pd.read_csv(up)))
        except Exception as e:
            notes.append(f"{up.name} skipped: could not be read as a CSV ({e})")
    df, more = merge_uploads(named)
    for p in notes + more:
        note(p, PINK)
    if df is None:
        return
    res = predict_table(model, df)
    n_files = res["Source_file"].nunique()
    n_uns = int((res["Prediction"] == "Unsafe").sum())
    items = [("Samples screened", f"{len(res):,}", BLUE), ("Needs treatment", f"{n_uns:,}", PINK),
             ("Looks safe", f"{len(res) - n_uns:,}", GREEN)]
    labelled = res[res["Label"].isin(["Safe", "Unsafe"])] if "Label" in res.columns else res.iloc[0:0]
    if len(labelled):
        items.append(("Agrees with Label",
                      f"{(labelled['Label'] == labelled['Prediction']).mean():.1%}", CYAN))
    else:
        items.append(("Files used", f"{n_files}", CYAN))
    with panel("csvres"):
        head(f"Results from {n_files} file{'s' if n_files != 1 else ''}")
        kpis(items)
        if n_files > 1:
            st.dataframe(file_summary(res))
        st.dataframe(res)
        st.download_button("Download results", res.to_csv(index=False),
                           "screening_results.csv", "text/csv")


def tab_history():
    hist = history_load()
    with panel("hist"):
        head("Past checks")
        if hist.empty:
            note("No checks saved yet. Run one on the first tab and it will appear here.", BLUE)
            return
        n_uns = int((hist["Prediction"] == "Unsafe").sum())
        kpis([("Checks saved", f"{len(hist):,}", BLUE), ("Needs treatment", f"{n_uns:,}", PINK),
              ("Looks safe", f"{len(hist) - n_uns:,}", GREEN)])
        st.dataframe(hist.iloc[::-1].reset_index(drop=True))
        st.download_button("Download history", hist.to_csv(index=False),
                           "prediction_history.csv", "text/csv")
        if st.checkbox("I want to delete all saved history"):
            if st.button("Delete history"):
                HISTORY_FILE.unlink(missing_ok=True)
                st.rerun()


def tab_about(meta, results):
    sp, m = results["split"], results[meta["model"]]
    with panel("about"):
        head("About the model")
        kpis([("Model in use", meta["model"].replace("Logistic Regression", "Log. Regression"), BLUE),
              ("Test F1 (unsafe)", f"{m['f1_unsafe']:.3f}", CYAN),
              ("Training rows", f"{sp['train_rows']:,}", PURPLE),
              ("Test rows", f"{sp['test_rows']:,}", GREEN)])
        st.write("Screens whether readings look like treated drinking water or water that needs "
                 "treatment. Data: 100,800 sensor readings from water sources in Kenya (Mendeley "
                 "Data, DOI 10.17632/575ctg3nnr.1, CC BY 4.0), collected February to March 2026. "
                 "Testing used whole blocks the model "
                 "never saw, because neighbouring rows are nearly identical.")
    c1, c2 = st.columns(2)
    with c1, panel("abl"):
        head("Which readings matter (F1)")
        show(ablation_chart(results))
    with c2, panel("noise"):
        head("Robustness to sensor noise (F1)")
        show(noise_chart(results))
    c1, c2 = st.columns([1, 1.6])
    with c1, panel("cm"):
        head("Confusion matrix (test)")
        show(confusion_chart(m["confusion"]))
    with c2, panel("cmp"):
        head("Model comparison on held-out blocks")
        rows = [{"Model": n, "Accuracy": results[n]["accuracy"],
                 "Recall (Unsafe)": results[n]["recall_unsafe"],
                 "Precision (Unsafe)": results[n]["precision_unsafe"],
                 "F1 (Unsafe)": results[n]["f1_unsafe"],
                 "Missed unsafe": results[n]["confusion"]["FN"]}
                for n in ("Majority class", "TDS threshold rule", "Logistic Regression",
                          "Decision Tree", "Random Forest")]
        st.dataframe(pd.DataFrame(rows))
        st.caption("The majority-class baseline calls everything Unsafe, so judge it by accuracy.")
    with panel("lim"):
        head("Limitations")
        st.write(
            "- Labels come from the type of water source (treated or bottled = Safe; river, "
            "borehole, sea = Unsafe), not from laboratory tests. The tool does not detect "
            "specific contaminants.\n"
            "- Neighbouring rows are highly correlated, so the data holds less independent "
            "information than its size suggests.\n"
            "- The file is organised in regular blocks, so it may not be raw field logs.\n"
            "- The model has not been tested on local water or on other sensors.\n"
            "- Scores near 100% reflect an easy, source-labelled task, not a perfect model.\n"
            "- This is a screening aid. It does not replace laboratory testing or official "
            "drinking-water standards.")


def main():
    st.set_page_config(page_title="Water Screening", page_icon="💧", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    model, meta, results, missing = load_artifacts()
    st.markdown(f'<div class="title"><span class="dim">Water:</span> latest check '
                f'<span class="dim">using</span> {meta["model"] if meta else "model"}</div>'
                f'<div class="sub">Screening pH, TDS, turbidity and temperature readings.</div>',
                unsafe_allow_html=True)
    if missing:
        st.error("Missing file(s): " + ", ".join(missing) +
                 ". Run `python train.py` first, in this same folder.")
        st.stop()
    init_state()
    data = load_data()
    pool = test_pool(data, results["split"]["test_blocks"]) if data is not None else None
    t1, t2, t3, t4 = st.tabs(["Check a sample", "Screen a CSV", "History", "About the model"])
    with t1:
        tab_check(model, meta, data, pool)
    with t2:
        tab_csv(model, pool)
    with t3:
        tab_history()
    with t4:
        tab_about(meta, results)


if __name__ == "__main__":
    main()
