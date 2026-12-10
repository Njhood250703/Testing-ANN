import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from sklearn.model_selection import train_test_split, LeaveOneOut, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LinearRegression
from sklearn.dummy import DummyRegressor
from sklearn.compose import TransformedTargetRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import r2_score, mean_squared_error

st.set_page_config(page_title="ANN PV Power Prediction", layout="wide")

FEATURES = ["irradiance", "ambient_temp", "pv_rating", "pv_temp"]
TARGET = "power"
TARGET_LABEL = "Power output (measured)"
PV_RATING = 605.0  # W (fixed, single module)
SMALL_LIMIT = 100  # below this many rows, Auto mode uses the small-data mode
plt.rcParams.update({"font.size": 8, "axes.titlesize": 9})


# ---------------- Data ----------------
def demo_data(n=500):
    """Synthetic demo data. Replace with measured site data (upload CSV)."""
    rng = np.random.default_rng(42)
    irr = rng.uniform(100, 1000, n)
    amb = rng.uniform(25, 38, n)
    pvt = amb + irr * 0.03 + rng.normal(0, 1, n)
    power = 0.6 * irr * (1 - 0.004 * (pvt - 25)) + rng.normal(0, 8, n)
    return pd.DataFrame({"irradiance": irr, "ambient_temp": amb,
                         "pv_rating": PV_RATING, "pv_temp": pvt, "power": power})


@st.cache_resource(show_spinner="Training ANN...")
def train_model(df, n1, n2, test_size):
    X, y = df[FEATURES], df[TARGET]
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=test_size, random_state=42)
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_te_s = scaler.transform(X_te)
    model = MLPRegressor(hidden_layer_sizes=(n1, n2), activation="relu",
                         max_iter=2000, early_stopping=len(X_tr) >= 50,
                         random_state=42)
    model.fit(X_tr_s, y_tr)
    pred_te = model.predict(X_te_s)
    pred_tr = model.predict(X_tr_s)
    metrics = {
        "r2_train": r2_score(y_tr, pred_tr),
        "r2_test": r2_score(y_te, pred_te) if len(y_te) >= 2 else float("nan"),
        "rmse_test": float(np.sqrt(mean_squared_error(y_te, pred_te))),
        "n_train": len(X_tr), "n_test": len(X_te),
        "loss_curve": list(model.loss_curve_),
        "val_curve": list(getattr(model, "validation_scores_", None) or []),
    }
    return (model, scaler, metrics, y_te.values, pred_te,
            X_te["irradiance"].values, X_te.index.to_numpy())


def make_ann_small(n1, n2):
    """Small ANN for little data: lbfgs solver, regularization (alpha), scaled target."""
    hidden = (n1,) if n2 == 0 else (n1, n2)
    return TransformedTargetRegressor(
        regressor=make_pipeline(
            StandardScaler(),
            MLPRegressor(hidden_layer_sizes=hidden, solver="lbfgs", alpha=1.0,
                         max_iter=5000, random_state=1)),
        transformer=StandardScaler())


@st.cache_resource(show_spinner="Evaluating ANN with leave-one-out (every row is predicted by a model that did not see it)...")
def train_small(df, n1, n2):
    X, y = df[FEATURES], df[TARGET]
    cv = LeaveOneOut()
    ann = cross_val_predict(make_ann_small(n1, n2), X, y, cv=cv)
    lin = cross_val_predict(make_pipeline(StandardScaler(), LinearRegression()), X, y, cv=cv)
    avg = cross_val_predict(DummyRegressor(), X, y, cv=cv)

    def stats(p):
        return r2_score(y, p), float(np.sqrt(mean_squared_error(y, p)))

    sizes = [1, 2, 3, 4, 5, 6, 8, 10]            # how many neurons are best?
    sweep = [r2_score(y, cross_val_predict(make_ann_small(k, 0), X, y, cv=cv))
             for k in sizes]
    return {"ann": ann, "lin": lin, "avg": avg,
            "ann_stats": stats(ann), "lin_stats": stats(lin), "avg_stats": stats(avg),
            "sweep_sizes": sizes, "sweep_r2": sweep}


def _std_name(col):
    """Map a column name from the user's file to the standard name used by the app."""
    c = str(col).lower().replace("\n", " ").strip()
    if "irradiance" in c:
        return "irradiance"
    if "ambient" in c:
        return "ambient_temp"
    if "pv temp" in c or "pv_temp" in c or "module temp" in c:
        return "pv_temp"
    if "rating" in c:
        return "pv_rating"
    if c in ("power", "power output (measured)") or ("power" in c and "measured" in c):
        return "power"
    return str(col)


def load_table(file):
    """Read CSV or Excel. For Excel, find the real header row automatically
    (report files often have title rows above the table)."""
    name = getattr(file, "name", "").lower()
    if name.endswith(".csv"):
        raw = pd.read_csv(file)
    else:
        probe = pd.read_excel(file, header=None)
        header_row = 0
        for i in range(min(len(probe), 30)):
            row = " ".join(str(v).lower() for v in probe.iloc[i].tolist())
            if "irradiance" in row:
                header_row = i
                break
        file.seek(0)
        raw = pd.read_excel(file, header=header_row)
    raw.columns = [_std_name(c) for c in raw.columns]
    raw = raw.loc[:, ~raw.columns.duplicated()]
    return raw


# ---------------- Plot helpers ----------------
def draw_ann(n1, n2, max_nodes=8):
    """Simple ANN structure diagram: 4 inputs -> n1 -> n2 -> 1 output."""
    sizes = [4, n1] + ([n2] if n2 > 0 else []) + [1]
    nl = len(sizes)
    shown = [min(s, max_nodes) for s in sizes]
    xs = list(range(nl))
    pos = []
    for x, k in zip(xs, shown):
        ys = np.linspace((k - 1) / 2, -(k - 1) / 2, k) if k > 1 else np.array([0.0])
        pos.append([(x, y) for y in ys])

    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    for L in range(nl - 1):                 # connections
        for (x1, y1) in pos[L]:
            for (x2, y2) in pos[L + 1]:
                ax.plot([x1, x2], [y1, y2], color="0.75", lw=0.5, zorder=1)
    colors = ["#4C9BE8"] + ["#F2A03D"] * (nl - 2) + ["#E85C5C"]
    for L in range(nl):                     # nodes
        for (x, y) in pos[L]:
            ax.scatter(x, y, s=220, color=colors[L], edgecolor="k", lw=0.6, zorder=2)
        if sizes[L] > max_nodes:            # too many neurons to draw
            ax.text(xs[L], -(shown[L] - 1) / 2 - 0.9,
                    f"... ({sizes[L]} neurons)", ha="center", fontsize=7)

    names = ["Irradiance", "Ambient temp", "PV rating", "PV temp"]
    for (x, y), nm in zip(pos[0], names):
        ax.text(x - 0.12, y, nm, ha="right", va="center", fontsize=8)
    ax.text(nl - 1 + 0.12, 0, "Power output\n(ANN)", ha="left", va="center", fontsize=8)

    top = max([(k - 1) / 2 for k in shown[1:-1]] + [1.5]) + 0.9
    titles = (["Input layer", f"Hidden layer 1\n({n1} neurons)"]
              + ([f"Hidden layer 2\n({n2} neurons)"] if n2 > 0 else [])
              + ["Output layer"])
    for x, t in zip(xs, titles):
        ax.text(x, top, t, ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax.set_xlim(-1.2, nl + 0.1)
    ax.set_ylim(-top - 0.8, top + 1.0)
    ax.axis("off")
    fig.tight_layout()
    return fig


def small_fig():
    return plt.subplots(figsize=(3.6, 2.8))


# ---------------- Sidebar: data ----------------
st.sidebar.header("Data")
up = st.sidebar.file_uploader("Upload measured data (CSV or Excel)",
                              type=["csv", "xlsx", "xls"])
st.sidebar.caption("Needs columns for irradiance, ambient temp, PV temp and "
                   "measured power (target). Names like 'Irradiance (W/m²)' and "
                   "'Power Measured (W)' are recognised. If PV rating is missing, "
                   "605 W is used.")
mode_choice = st.sidebar.selectbox(
    "Mode", ["Auto", "Small-data mode", "Normal mode"],
    help=f"Auto uses the small-data mode when there are fewer than {SMALL_LIMIT} rows. "
         "Small-data mode uses a small ANN and leave-one-out evaluation. "
         "Normal mode uses a train/test split.")

if up is not None:
    df = load_table(up)
    if "pv_rating" not in df.columns:
        df["pv_rating"] = PV_RATING
    missing = [c for c in FEATURES + [TARGET] if c not in df.columns]
    if missing:
        st.error(f"Could not find these columns in the file: {missing}. "
                 f"Columns found: {list(df.columns)}")
        st.stop()
    df = df[FEATURES + [TARGET]].apply(pd.to_numeric, errors="coerce").dropna()
    if len(df) < 10:
        st.error(f"Only {len(df)} usable rows. Need more data to train an ANN.")
        st.stop()
    data_label = f"Measured data (uploaded, {len(df)} rows)"
else:
    df = demo_data()
    data_label = "DEMO data (synthetic)"
df = df.reset_index(drop=True)

small = (mode_choice == "Small-data mode") or (mode_choice == "Auto" and len(df) < SMALL_LIMIT)
if small:
    test_size = 0.2  # not used in small-data mode
    st.sidebar.info("Active mode: **Small-data** (small ANN, leave-one-out)")
else:
    test_size = st.sidebar.slider("Test data (%)", 10, 40, 20) / 100
    st.sidebar.info("Active mode: **Normal** (train/test split)")

# ---------------- Main page (single section) ----------------
st.title("ANN PV Power Prediction")
st.caption(f"Bifacial PV module, {PV_RATING:.0f} W rating  |  Data: {data_label}")
if up is None:
    st.warning("Using synthetic DEMO data. Results are not real. "
               "Upload your measured site data (CSV or Excel) in the sidebar.")
elif len(df) < 50:
    st.warning(f"Only {len(df)} rows of measured data. This is too few for a "
               "reliable ANN: the test set is tiny, so R² and the graphs can be "
               "misleading. Collect more measurements (ideally a few hundred).")

if small:
    st.info("**Small-data mode:** a small ANN is used and evaluated with leave-one-out. "
            "Each row is predicted by a model trained on all the other rows, so every "
            "row acts as test data. The ANN is compared with simple linear regression. "
            "Treat the results as a preliminary study.")
    if len(df) > 200:
        st.warning("Small-data mode is slow with this many rows. Consider Normal mode.")

with st.expander("Show data"):
    st.write(f"{len(df)} rows")
    st.dataframe(df.rename(columns={TARGET: TARGET_LABEL}).head(100))

# ===== 1. INPUT =====
st.subheader("1. Input")
st.caption("Input values are taken automatically from the data (no manual entry). "
           "PV rating is fixed at 605 W unless the file has its own column.")
inp_view = df[FEATURES].rename(columns={
    "irradiance": "Irradiance (W/m²)", "ambient_temp": "Ambient temp (°C)",
    "pv_rating": "PV rating (W)", "pv_temp": "PV temp (°C)"})
st.dataframe(inp_view, height=250)

st.divider()

# ===== 2. HIDDEN LAYER =====
st.subheader("2. Hidden layer")
h1, h2 = st.columns(2)
if small:
    n1 = h1.slider("Hidden layer 1 (neurons)", 1, 30, 3)
    n2 = h2.slider("Hidden layer 2 (neurons, 0 = off)", 0, 30, 0)
else:
    n1 = h1.slider("Hidden layer 1 (neurons)", 2, 30, 10)
    n2 = h2.slider("Hidden layer 2 (neurons)", 2, 30, 10)
_, mid, _ = st.columns([1, 3, 1])
mid.pyplot(draw_ann(n1, n2))
st.caption("ANN structure (activation: ReLU in both hidden layers). "
           "Only the first 8 neurons of a layer are drawn.")

run = st.button("Run ANN", type="primary",
                help="Train the ANN with the settings above and show the results.")
params = (data_label, len(df), round(float(df[TARGET].sum()), 3), n1, n2, test_size, small)
if run:
    st.session_state["res"] = (train_small(df, n1, n2) if small
                               else train_model(df, n1, n2, test_size))
    st.session_state["params"] = params
ready = "res" in st.session_state and st.session_state.get("params") == params

st.divider()

if not ready:
    st.info("Press **Run ANN** in section 2 to train the ANN and show the results "
            "(sections 3 and 4). If you change the data or the settings, press Run again.")
    st.stop()

if small:
    S = st.session_state["res"]
    pred_all = np.clip(S["ann"], 0.0, None)        # leave-one-out ANN prediction per row
    pred_lin = np.clip(S["lin"], 0.0, None)
    is_test = np.ones(len(df), dtype=bool)         # every row is out-of-sample
else:
    (model, scaler, m, y_te, pred_te, irr_te, test_idx) = st.session_state["res"]


# ===== 3. OUTPUT ANN =====
st.subheader("3. Output ANN")
if not small:
    pred_all = np.clip(model.predict(scaler.transform(df[FEATURES])), 0.0, None)  # no negative power
    is_test = df.index.isin(test_idx)

table = pd.DataFrame({
    "Row": df.index + 1,
    "Irradiance (W/m²)": df["irradiance"].round(1),
    "Ambient temp (°C)": df["ambient_temp"].round(1),
    "PV rating (W)": df["pv_rating"],
    "PV temp (°C)": df["pv_temp"].round(1),
    f"{TARGET_LABEL} (W)": df[TARGET].round(1),
    "Power output (ANN) (W)": pred_all.round(1),
})
table["Error (measured - ANN) (W)"] = (table[f"{TARGET_LABEL} (W)"] - table["Power output (ANN) (W)"]).round(1)
if small:
    table["Linear regression (W)"] = pred_lin.round(1)
    table["Data set"] = "Leave-one-out"
    st.dataframe(table, hide_index=True, height=300)
    st.caption("Each ANN value comes from a model trained on all the OTHER rows "
               "(leave-one-out), so every row is a fair test. Linear regression is "
               "shown as a simple comparison.")
else:
    table["Data set"] = np.where(is_test, "Test", "Train")
    show = st.radio("Show rows", ["All rows", "Test rows only", "Train rows only"],
                    horizontal=True)
    if show == "Test rows only":
        table = table[table["Data set"] == "Test"]
    elif show == "Train rows only":
        table = table[table["Data set"] == "Train"]
    st.dataframe(table, hide_index=True, height=300)
    st.caption("Rows marked Train were used for learning, so the ANN is close to the "
               "measured value there. Judge the ANN on the Test rows, which it has "
               "never seen.")

st.divider()

# ===== 4. TARGET OUTPUT (MEASURED VALUE) =====
st.subheader(f"4. Target output: {TARGET_LABEL}")

st.markdown("**Check one row against a measured value**")
k1, k2 = st.columns(2)
row_no = k1.number_input("Row number (from the table in section 3)", 1, len(df), 1, 1)
meas = k2.number_input(f"{TARGET_LABEL}, W", 0.0, 1000.0, 0.0, 1.0,
                       help="Type the measured power for the chosen row. Leave 0 to skip.")
i = int(row_no) - 1
p = float(pred_all[i])
r1, r2, r3 = st.columns(3)
r1.metric("Power output (ANN)", f"{p:.1f} W")
r2.metric("Percent of rating", f"{p / PV_RATING * 100:.1f} %")
r3.metric("Data set", "Leave-one-out" if small else ("Test" if is_test[i] else "Train"))
if meas > 0:
    err = meas - p
    e1, e2 = st.columns(2)
    e1.metric("Error (measured - ANN)", f"{err:.1f} W")
    e2.metric("Error (%)", f"{abs(err) / meas * 100:.1f} %")

if small:
    st.markdown("**ANN performance (leave-one-out, all rows)**")
    a1, a2, a3, a4 = st.columns(4)
    a1.metric("R² (ANN)", f"{S['ann_stats'][0]:.3f}")
    a2.metric("RMSE (ANN)", f"{S['ann_stats'][1]:.1f} W")
    a3.metric("R² (linear regression)", f"{S['lin_stats'][0]:.3f}")
    a4.metric("RMSE (linear regression)", f"{S['lin_stats'][1]:.1f} W")
    st.caption(f"{len(df)} rows. R² near 1 is good; R² near or below 0 means the model is no "
               "better than guessing the average. If the ANN is not better than linear "
               "regression, report that honestly: it means the inputs or the amount of "
               "data are not yet enough for an ANN.")

    st.markdown("**ANN graphs**")
    y_all = df[TARGET].values
    err_ann = y_all - pred_all
    lo, hi = float(y_all.min()), float(y_all.max())
    g1, g2, g3 = st.columns(3)
    with g1:                                    # 1. Measured vs ANN (+ linear)
        fig, ax = small_fig()
        ax.scatter(y_all, pred_lin, s=10, marker="^", color="0.6", label="Linear")
        ax.scatter(y_all, pred_all, s=10, color="tab:blue", label="ANN")
        ax.plot([lo, hi], [lo, hi], "r--", lw=1, label="Perfect")
        ax.set_xlabel(f"{TARGET_LABEL} (W)")
        ax.set_ylabel("Predicted power (W)")
        ax.set_title("Measured vs predicted")
        ax.legend()
        fig.tight_layout()
        st.pyplot(fig)
    with g2:                                    # 2. Model comparison (RMSE)
        fig, ax = small_fig()
        names = ["Average\nonly", "Linear\nregression", "ANN"]
        vals = [S["avg_stats"][1], S["lin_stats"][1], S["ann_stats"][1]]
        bars = ax.bar(names, vals, color=["0.7", "0.5", "tab:blue"])
        for bar_, v in zip(bars, vals):
            ax.text(bar_.get_x() + bar_.get_width() / 2, v, f"{v:.0f}", ha="center", va="bottom")
        ax.set_ylabel("RMSE (W), lower is better")
        ax.set_title("Model comparison")
        fig.tight_layout()
        st.pyplot(fig)
    with g3:                                    # 3. R2 vs number of neurons
        fig, ax = small_fig()
        r2s = np.array(S["sweep_r2"])
        ax.plot(S["sweep_sizes"], np.clip(r2s, -1, 1), "o-", color="tab:green")
        ax.axhline(S["lin_stats"][0], color="0.5", ls="--", lw=1, label="Linear")
        ax.set_ylim(-1.05, 1.05)
        ax.set_xlabel("Neurons in one hidden layer")
        ax.set_ylabel("R² (leave-one-out)")
        ax.set_title("R² vs neurons (clipped at -1)")
        ax.legend()
        fig.tight_layout()
        st.pyplot(fig)

    g4, g5, g6 = st.columns(3)
    with g4:                                    # 4. Error histogram
        fig, ax = small_fig()
        ax.hist(err_ann, bins=min(15, max(5, len(err_ann) // 3)), color="tab:orange", edgecolor="k", lw=0.4)
        ax.axvline(0, color="r", ls="--", lw=1)
        ax.set_xlabel("Error: measured - ANN (W)")
        ax.set_ylabel("Count")
        ax.set_title("Error distribution")
        fig.tight_layout()
        st.pyplot(fig)
    with g5:                                    # 5. Error vs irradiance
        fig, ax = small_fig()
        ax.scatter(df["irradiance"], err_ann, s=10, color="tab:purple")
        ax.axhline(0, color="r", ls="--", lw=1)
        ax.set_xlabel("Irradiance (W/m²)")
        ax.set_ylabel("Error (W)")
        ax.set_title("Error vs irradiance")
        fig.tight_layout()
        st.pyplot(fig)
    with g6:                                    # 6. Row by row
        fig, ax = small_fig()
        k = min(50, len(y_all))
        ax.plot(range(1, k + 1), y_all[:k], "o-", ms=3, lw=1, label="Measured")
        ax.plot(range(1, k + 1), pred_all[:k], "s--", ms=3, lw=1, label="ANN")
        ax.plot(range(1, k + 1), pred_lin[:k], "^:", ms=3, lw=1, color="0.5", label="Linear")
        ax.set_xlabel("Row")
        ax.set_ylabel("Power (W)")
        ax.set_title("Row by row")
        ax.legend()
        fig.tight_layout()
        st.pyplot(fig)
else:
    st.markdown("**ANN performance on test data**")
    a, b, c = st.columns(3)
    a.metric("R² (test)", f"{m['r2_test']:.4f}")
    b.metric("RMSE (test)", f"{m['rmse_test']:.2f} W")
    c.metric("R² (train)", f"{m['r2_train']:.4f}")
    st.caption(f"Train samples: {m['n_train']}  |  Test samples: {m['n_test']}. "
               "R² train and test should be close. A large gap means overfitting.")

    st.markdown("**ANN graphs**")
    lo, hi = float(y_te.min()), float(y_te.max())
    resid = y_te - pred_te

    g1, g2, g3 = st.columns(3)
    with g1:                                        # 1. Actual vs predicted
        fig, ax = small_fig()
        ax.scatter(y_te, pred_te, s=8)
        ax.plot([lo, hi], [lo, hi], "r--", lw=1, label="Perfect")
        ax.set_xlabel(f"{TARGET_LABEL} (W)")
        ax.set_ylabel("Power output (ANN) (W)")
        ax.set_title("Measured vs ANN")
        ax.legend()
        fig.tight_layout()
        st.pyplot(fig)
    with g2:                                        # 2. Training loss curve
        fig, ax = small_fig()
        ax.plot(m["loss_curve"], color="tab:blue")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Training loss")
        ax.set_title("Training loss curve")
        ax.set_yscale("log")
        fig.tight_layout()
        st.pyplot(fig)
    with g3:                                        # 3. Validation score curve
        if m["val_curve"]:
            fig, ax = small_fig()
            ax.plot(m["val_curve"], color="tab:green")
            ax.set_xlabel("Epoch")
            ax.set_ylabel("Validation R²")
            ax.set_title("Validation score curve")
            fig.tight_layout()
            st.pyplot(fig)
        else:
            st.info("Validation curve is not available for small data "
                    "(fewer than 50 rows).")

    g4, g5, g6 = st.columns(3)
    with g4:                                        # 4. Error histogram
        fig, ax = small_fig()
        ax.hist(resid, bins=20, color="tab:orange", edgecolor="k", lw=0.4)
        ax.axvline(0, color="r", ls="--", lw=1)
        ax.set_xlabel("Error: measured - ANN (W)")
        ax.set_ylabel("Count")
        ax.set_title("Error distribution")
        fig.tight_layout()
        st.pyplot(fig)
    with g5:                                        # 5. Error vs irradiance
        fig, ax = small_fig()
        ax.scatter(irr_te, resid, s=8, color="tab:purple")
        ax.axhline(0, color="r", ls="--", lw=1)
        ax.set_xlabel("Irradiance (W/m²)")
        ax.set_ylabel("Error (W)")
        ax.set_title("Error vs irradiance")
        fig.tight_layout()
        st.pyplot(fig)
    with g6:                                        # 6. Test samples, measured vs ANN
        fig, ax = small_fig()
        k = min(50, len(y_te))
        ax.plot(range(k), y_te[:k], "o-", ms=3, lw=1, label="Measured")
        ax.plot(range(k), pred_te[:k], "s--", ms=3, lw=1, label="ANN")
        ax.set_xlabel("Test sample")
        ax.set_ylabel("Power (W)")
        ax.set_title("First test samples")
        ax.legend()
        fig.tight_layout()
        st.pyplot(fig)
