# ============================================================
# Iris Flower Species Predictor  (Streamlit app)
# Run with:  python -m streamlit run app.py
#
# This app does NOT train anything. It loads the files saved by the
# notebook (knn_model.pkl, scaler.pkl, model_info.pkl) and uses them.
# ============================================================
import os

import joblib
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

# All files are looked up next to app.py, wherever you run it from
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_FILE = "Iris_Dataset.csv"        # used only to draw the scatter plots
FEATURES = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
COLORS = {"setosa": "tab:blue", "versicolor": "tab:orange", "virginica": "tab:green"}

st.set_page_config(page_title="Iris Species Predictor", page_icon="🌸", layout="wide")


def path(name):
    return os.path.join(BASE_DIR, name)


# ------------------------------------------------------------
# Load the saved model files and the dataset (runs once, cached)
# ------------------------------------------------------------
@st.cache_resource
def load_assets():
    model = joblib.load(path("knn_model.pkl"))
    scaler = joblib.load(path("scaler.pkl"))
    info = joblib.load(path("model_info.pkl"))

    df = pd.read_csv(path(CSV_FILE))
    if "Id" in df.columns:
        df = df.drop(columns="Id")
    df.columns = FEATURES + ["species"]
    df["species"] = df["species"].str.replace("Iris-", "", regex=False)
    return model, scaler, info, df


needed = ["knn_model.pkl", "scaler.pkl", "model_info.pkl", CSV_FILE]
missing = [f for f in needed if not os.path.exists(path(f))]
if missing:
    st.error("Missing file(s): " + ", ".join(missing) + ". "
             "Run the last cell of the notebook to create the .pkl files, and keep all files "
             "in the same folder as app.py.")
    st.stop()

model, scaler, info, df = load_assets()
species_names = info["species_names"]
best_k = info["best_k"]
test_acc = info["test_accuracy"]

# ------------------------------------------------------------
# Page layout
# ------------------------------------------------------------
st.title("🌸 Iris Flower Species Predictor")
st.write("Enter the four measurements of an iris flower (in cm) and the **K-Nearest Neighbors** "
         "model will predict its species: Setosa, Versicolor or Virginica.")

# Sidebar: measurement inputs
st.sidebar.header("Flower measurements (cm)")
values = {}
for col in FEATURES:
    lo, hi = float(df[col].min()), float(df[col].max())
    values[col] = st.sidebar.slider(col.replace("_", " ").title(),
                                    min_value=round(lo - 0.5, 1), max_value=round(hi + 0.5, 1),
                                    value=round(float(df[col].mean()), 1), step=0.1)

st.sidebar.markdown("---")
st.sidebar.caption(f"Model: KNN with K = {best_k}  |  Test accuracy: {test_acc:.1%}")

# Prediction
sample = pd.DataFrame([[values[c] for c in FEATURES]], columns=FEATURES)
sample_scaled = scaler.transform(sample)
pred = int(model.predict(sample_scaled)[0])
proba = model.predict_proba(sample_scaled)[0]
pred_name = species_names[pred]

left, right = st.columns([1, 1.4])

with left:
    st.subheader("Prediction")
    st.success(f"Predicted species: **Iris {pred_name}**")
    st.write(f"Based on the {best_k} nearest flowers in the training data:")
    prob_df = pd.DataFrame({"Species": species_names, "Share of neighbors": proba})
    st.bar_chart(prob_df.set_index("Species"))
    st.dataframe(sample.rename(columns=lambda c: c.replace("_", " ").title()),
                 hide_index=True)

with right:
    st.subheader("Where your flower sits in the dataset")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, (x, y) in zip(axes, [("sepal_length", "sepal_width"),
                                 ("petal_length", "petal_width")]):
        for sp, c in COLORS.items():
            sub = df[df["species"] == sp]
            ax.scatter(sub[x], sub[y], color=c, alpha=0.6, edgecolor="white", label=sp)
        ax.scatter(values[x], values[y], marker="*", s=350, color="red",
                   edgecolor="black", label="Your flower", zorder=5)
        ax.set_xlabel(x.replace("_", " ") + " (cm)")
        ax.set_ylabel(y.replace("_", " ") + " (cm)")
        ax.legend(fontsize=8)
    plt.tight_layout()
    st.pyplot(fig)

with st.expander("About this project"):
    st.write(
        "**Artificial Intelligence Lab (CSL-325)** — Flower Species Classification using KNN.  \n"
        "Dataset: Iris (150 samples, 3 species, 4 features). The model was trained in the "
        "notebook: features scaled with StandardScaler (fitted on training data only), data "
        "split 80/20, K chosen by 5-fold cross-validation. This app loads the saved model.")