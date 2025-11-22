from sklearn import datasets
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import *

X, y = datasets.load_digits(return_X_y=True)
model = RandomForestClassifier(n_estimators=50, random_state=42)

methods = {
    "K-Fold": KFold(n_splits=5),
    "Repeated K-Fold": RepeatedKFold(n_splits=5, n_repeats=3),
    "Stratified K-Fold": StratifiedKFold(n_splits=5),
    "Time Series Split": TimeSeriesSplit(n_splits=5),
    "ShuffleSplit": ShuffleSplit(n_splits=5, test_size=0.2),
    "Stratified ShuffleSplit": StratifiedShuffleSplit(n_splits=5, test_size=0.2)
}

# Leave-One-Out commented out as it takes too long (1797 folds for digits dataset)
# "Leave-One-Out": LeaveOneOut(),

print("Digits Recognition - Cross-Validation Methods:")
for name, method in methods.items():
    accuracy = cross_val_score(model, X, y, cv=method).mean()
    print(f"{name:25} {accuracy:.3f}")
