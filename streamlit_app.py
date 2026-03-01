import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import os

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Titanic Survival Predictor",
    page_icon="🚢",
    layout="centered"
)


# ── KagglePro: Competition Banner
st.html(
    """<div style="background:linear-gradient(90deg,#0f3460,#16213e);border-left:4px solid #4fc3f7;color:#e0e0e0;padding:0.4rem 1rem;border-radius:4px;margin-bottom:0.6rem;font-size:0.85rem;">
    🏆 <a href="https://www.kaggle.com/competitions/titanic" target="_blank" style="color:#4fc3f7;text-decoration:none;">Titanic - Machine Learning from Disaster</a>
    &nbsp;|&nbsp; 📊 Binary Classification
    &nbsp;|&nbsp; Metric: <b>Accuracy</b>
    </div>"""
)

# ── Load model ───────────────────────────────────────────────────────────────
MODEL_DIR = os.path.join(os.path.dirname(__file__), "models")

@st.cache_resource
def load_model():
    model_path = os.path.join(MODEL_DIR, "best_model.pkl")
    if not os.path.exists(model_path):
        return None, None
    model = joblib.load(model_path)
    meta_path = os.path.join(MODEL_DIR, "model_meta.json")
    meta = {}
    if os.path.exists(meta_path):
        with open(meta_path) as f:
            meta = json.load(f)
    return model, meta

model, meta = load_model()

# ── Title ─────────────────────────────────────────────────────────────────────
st.title("Titanic Survival Predictor")
# ── KagglePro: About Expander
with st.expander("ℹ️ About this Competition"):
    st.markdown(
        """
        **Competition:** [Titanic - Machine Learning from Disaster](https://www.kaggle.com/competitions/titanic)  \n
        **Type:** Binary Classification &nbsp;|&nbsp; **Metric:** Accuracy  \n

        Titanic yolcularının hayatta kalıp kalmadığını demografik ve bilet bilgilerine göre tahmin ediyoruz.

        > *Submission bu uygulama üzerinden değil; `outputs/` klasöründeki CSV dosyasıyla yapılmaktadır.*
        """
    )

st.markdown(
    "Enter passenger details below to predict whether they would have survived the Titanic disaster."
)

if model is None:
    st.error(
        "Model file not found. Please run `solution.ipynb` first to train and save the model "
        "to the `models/` directory."
    )
    st.stop()

if meta:
    st.info(
        f"Model: **{meta.get('model_name', 'Unknown')}** | "
        f"CV Accuracy: **{meta.get('cv_accuracy', 0):.4f}**"
    )

# ── Input widgets ─────────────────────────────────────────────────────────────
st.subheader("Passenger Information")

col1, col2 = st.columns(2)

with col1:
    pclass = st.selectbox("Passenger Class (Pclass)", options=[1, 2, 3], index=2)
    sex = st.selectbox("Sex", options=["male", "female"])
    age = st.number_input("Age", min_value=0.5, max_value=100.0, value=30.0, step=0.5)
    embarked = st.selectbox("Port of Embarkation", options=["S", "C", "Q"], index=0,
                             help="S=Southampton, C=Cherbourg, Q=Queenstown")

with col2:
    sibsp = st.number_input("Siblings / Spouses Aboard (SibSp)", min_value=0, max_value=10, value=0)
    parch = st.number_input("Parents / Children Aboard (Parch)", min_value=0, max_value=10, value=0)
    fare = st.number_input("Fare (£)", min_value=0.0, max_value=600.0, value=14.45, step=0.5)
    cabin_deck = st.selectbox("Cabin Deck", options=["U", "A", "B", "C", "D", "E", "F", "G", "T"],
                               index=0, help="U = Unknown (no cabin info)")

title = st.selectbox("Title", options=["Mr", "Mrs", "Miss", "Master", "Rare"],
                     help="Extract from passenger name")

# ── Derived features ──────────────────────────────────────────────────────────
family_size = int(sibsp) + int(parch) + 1
is_alone = 1 if family_size == 1 else 0

st.markdown(f"**Derived:** FamilySize = {family_size}, IsAlone = {bool(is_alone)}")

# ── Predict ───────────────────────────────────────────────────────────────────
if st.button("Predict Survival", type="primary"):
    input_df = pd.DataFrame([{
        "Age":        age,
        "Fare":       fare,
        "FamilySize": family_size,
        "SibSp":      int(sibsp),
        "Parch":      int(parch),
        "Pclass":     pclass,
        "Sex":        sex,
        "Embarked":   embarked,
        "Title":      title,
        "IsAlone":    is_alone,
        "CabinDeck":  cabin_deck,
    }])

    prediction = model.predict(input_df)[0]

    # Attempt to get probability
    try:
        proba = model.predict_proba(input_df)[0]
        survival_prob = proba[1]
        has_proba = True
    except Exception:
        has_proba = False

    st.divider()
    st.subheader("Prediction Result")

    if prediction == 1:
        st.success("SURVIVED")
    else:
        st.error("DID NOT SURVIVE")

    if has_proba:
        st.metric("Survival Probability", f"{survival_prob:.1%}")
        st.progress(float(survival_prob))

    # Feature summary table
    st.subheader("Input Summary")
    summary = {
        "Pclass": pclass,
        "Sex": sex,
        "Age": age,
        "Fare": f"£{fare:.2f}",
        "FamilySize": family_size,
        "IsAlone": bool(is_alone),
        "Title": title,
        "Embarked": embarked,
        "CabinDeck": cabin_deck,
    }
    st.table(pd.DataFrame([(k, str(v)) for k, v in summary.items()], columns=["Feature", "Value"]))

# ── Sidebar info ──────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("About")
    st.markdown(
        """
        **Competition**: Titanic - Machine Learning from Disaster
        **Platform**: Kaggle
        **Metric**: Accuracy

        **Features used**:
        - Pclass, Sex, Age, Fare, SibSp, Parch
        - Title (extracted from Name)
        - FamilySize, IsAlone
        - Embarked, CabinDeck
        """
    )
    st.header("Historical Survival Rates")
    st.markdown(
        """
        - Overall: ~38%
        - Women: ~74%
        - Men: ~19%
        - 1st class: ~63%
        - 3rd class: ~24%
        """
    )

# ── KagglePro: Footer
st.markdown("---")
st.markdown(
    "<div style='text-align:center;color:gray;font-size:0.75rem;padding:0.3rem;'>"
    "📁 <code>02_Titanic_CLS</code> &nbsp;|&nbsp; "
    "<a href='https://www.kaggle.com/competitions/titanic' target='_blank' style='color:#4fc3f7;'>"
    "Kaggle Competition</a> &nbsp;|&nbsp; "
    "Metric: Accuracy"
    "</div>",
    unsafe_allow_html=True,
)
