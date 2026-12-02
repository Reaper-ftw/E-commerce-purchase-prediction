# E-Commerce Purchase Prediction

A machine learning project that predicts whether an online shopping session will end in a purchase (`Revenue`), using a Decision Tree classifier trained on session behavior data (page views, durations, bounce/exit rates, etc.).

## Live app

[Open the purchase prediction app](https://nwzvfmyafx3k5bkpgycbcb.streamlit.app/)

Enter nine session metrics, or load either held-out example, then select **Predict purchase**. The app also shows held-out evaluation metrics, feature importance, and the top levels of the decision tree.

### Run the app locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

The included `purchase_model.joblib` is trained from the public UCI Online Shoppers Purchasing Intention dataset using the notebook\'s nine features and `DecisionTreeClassifier(max_depth=5, random_state=42)`. The deployment training script correctly assigns the train/test split, uses stratification, and trains on 8,631 sessions with 3,699 held out. Held-out F1 is 0.579 and accuracy is 0.889. The original notebook is retained for reference.

To reproduce the deployed model, run `python train_model.py`. It downloads the public dataset from UCI. The original locally named CSV is absent from this repository. The public dataset matches the notebook\'s 12,330 rows, feature schema, and displayed examples.

Model scores are purchase shares in the matching decision tree leaf. PageValues is a historical analytics feature that must be available when scoring. This is an educational classification demo.

Dataset attribution — Sakar, C. & Kastro, Y. (2018). *Online Shoppers Purchasing Intention Dataset*. UCI Machine Learning Repository. [DOI 10.24432/C5F88Q](https://doi.org/10.24432/C5F88Q). Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Project structure

```
E-Commerce-Purchase-Prediction/
├── notebooks/
│   └── E_Commerce_Project.ipynb   # Main analysis & model notebook
├── data/
│   └── README.md                  # Instructions for adding the dataset
├── app.py                       # Streamlit entry point
├── train_model.py               # Reproducible deployment training
├── purchase_model.joblib        # Trained tree, metrics and demo examples
├── requirements.txt
├── .gitignore
└── README.md
```

## Dataset

The notebook uses `shop_smart_ecommerce.csv`, a session-level e-commerce dataset with features such as:

- `Administrative`, `Administrative_Duration`
- `Informational`, `Informational_Duration`
- `ProductRelated`, `ProductRelated_Duration`
- `BounceRates`, `ExitRates`, `PageValues`
- `Revenue` (target: whether the session ended in a purchase)

See `data/README.md` for where to place the file.

## Setup

```bash
git clone https://github.com/<your-username>/E-Commerce-Purchase-Prediction.git
cd E-Commerce-Purchase-Prediction
python -m venv venv
source venv/bin/activate      # on Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

1. Add `shop_smart_ecommerce.csv` to the `data/` folder (or update the path in the notebook).
2. Launch Jupyter:
   ```bash
   jupyter notebook notebooks/E_Commerce_Project.ipynb
   ```
3. Run all cells to:
   - Load and inspect the data
   - Select features and target
   - Split into train/test sets
   - Train a Decision Tree classifier
   - Evaluate with F1-score
   - Visualize the tree

## Model

A `DecisionTreeClassifier` (max_depth=5) is trained on the selected behavioral features to predict `Revenue`. Performance is measured using the F1-score on both train and test sets.

> **Note:** In the current notebook, `train_test_split` output is assigned as `X_test, X_train, y_test, y_train = train_test_split(X, y, ...)`. Scikit-learn actually returns `(X_train, X_test, y_train, y_test)` in that order, so the variable names are currently swapped (this doesn't crash, but it means "train" and "test" are reversed in later cells). Worth double-checking before you rely on the reported scores.

## License

MIT (feel free to change this to whatever fits your needs).
