from sklearn import datasets, metrics
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import *

X, y = datasets.load_digits(return_X_y=True)
model = RandomForestClassifier(n_estimators=50, random_state=42)

methods = {
    "Train-Test Split": "train_test",
    "K-Fold": KFold(n_splits=5),
    "Repeated K-Fold": RepeatedKFold(n_splits=5, n_repeats=3),
    "Stratified K-Fold": StratifiedKFold(n_splits=5),
    "Time Series Split": TimeSeriesSplit(n_splits=5),
    "Leave-One-Out": LeaveOneOut(),
    "ShuffleSplit": ShuffleSplit(n_splits=5, test_size=0.2),
    "Stratified ShuffleSplit": StratifiedShuffleSplit(n_splits=5, test_size=0.2)
}

print("Digits Recognition - All Validation Methods:")
for name, method in methods.items():
    if name == "Train-Test Split":
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
        model.fit(X_train, y_train)
        accuracy = metrics.accuracy_score(y_test, model.predict(X_test))
    else:
        accuracy = cross_val_score(model, X, y, cv=method).mean()
    print(f"{name:25} {accuracy:.3f}")