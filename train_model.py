"""Rebuild the deployed decision tree from the public UCI dataset."""
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile
import json
import sys

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

FEATURES = [
    'Administrative', 'Administrative_Duration', 'Informational',
    'Informational_Duration', 'ProductRelated', 'ProductRelated_Duration',
    'BounceRates', 'ExitRates', 'PageValues',
]
DATASET_URL = 'https://archive.ics.uci.edu/static/public/468/online+shoppers+purchasing+intention+dataset.zip'


def train(archive):
    with ZipFile(BytesIO(archive)) as data:
        df = pd.read_csv(data.open('online_shoppers_intention.csv'))
    X, y = df[FEATURES], df['Revenue'].astype(bool)
    if X.isna().any().any() or len(df) != 12330:
        raise ValueError('Unexpected dataset contents.')
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=42,
    )
    model = DecisionTreeClassifier(max_depth=5, random_state=42).fit(X_train, y_train)
    predicted = model.predict(X_test)
    metrics = {
        'sessions': len(df), 'training_sessions': len(X_train),
        'test_sessions': len(X_test),
        'accuracy': accuracy_score(y_test, predicted),
        'f1': f1_score(y_test, predicted),
        'precision': precision_score(y_test, predicted),
        'recall': recall_score(y_test, predicted),
    }
    examples = {}
    for name, purchase in [('Purchase example', True), ('Browsing example', False)]:
        candidates = X_test[(y_test == purchase) & (predicted == purchase)]
        examples[name] = candidates.iloc[0].to_dict()
    bundle = {'model': model, 'features': FEATURES, 'metrics': metrics, 'examples': examples}
    joblib.dump(bundle, Path(__file__).with_name('purchase_model.joblib'), compress=3)
    print(json.dumps(metrics, indent=2))


if __name__ == '__main__':
    if len(sys.argv) > 1:
        archive = Path(sys.argv[1]).read_bytes()
    else:
        with urlopen(DATASET_URL, timeout=60) as response:
            archive = response.read()
    train(archive)
