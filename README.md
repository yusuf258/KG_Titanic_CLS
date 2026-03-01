# Titanic - Machine Learning from Disaster

> Predict survival on the Titanic using passenger demographic and ticket data.

## About

| | |
|---|---|
| **Type** | Binary Classification |
| **Metric** | Accuracy |
| **Kaggle** | [Titanic - Machine Learning from Disaster](https://www.kaggle.com/competitions/titanic) |
| **Live Demo** | [HuggingFace Space](https://huggingface.co/spaces/yusufbodur/KG_Titanic_CLS) |

## Project Files

| File | Purpose |
|------|---------|
| `notebook.ipynb` | End-to-end ML pipeline |
| `streamlit_app.py` | Interactive demo app |
| `data/` | Dataset files *(not tracked by Git)* |
| `models/` | Saved model artifacts |
| `outputs/` | Submission CSV |

## How to Run

**1. Install dependencies**
```bash
pip install -r requirements.txt
```

**2. Add data** — Download from the [Kaggle competition page](https://www.kaggle.com/competitions/titanic) and place files in `data/`.

**3. Run the notebook**
```bash
jupyter notebook notebook.ipynb
```

**4. Launch the demo app**
```bash
streamlit run streamlit_app.py
```
