import os
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, accuracy_score, confusion_matrix

from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC, LinearSVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.calibration import CalibratedClassifierCV

DATA_PATH = "Parkinsson disease.csv"
MODEL_DIR = "model"
TARGET = "status"
DROP_COLS = ["name", "status"]

RANDOM_STATE = 42
N_SPLITS = 10


def fit_predict_proba(pipe, X_tr, y_tr, X_te):
    model = pipe.fit(X_tr, y_tr)
    clf = model.named_steps["clf"]

    if hasattr(clf, "predict_proba"):
        proba = model.predict_proba(X_te)[:, 1]
    elif hasattr(clf, "decision_function"):
        scores = model.decision_function(X_te).reshape(-1, 1)
        proba = MinMaxScaler().fit_transform(scores).ravel()
    else:
        proba = model.predict(X_te).astype(float)

    preds = (proba >= 0.5).astype(int)
    return model, proba, preds


def main():
    df = pd.read_csv(DATA_PATH)

    if TARGET not in df.columns:
        raise ValueError(f"CSV içinde '{TARGET}' bulunamadı. Kolonlar: {list(df.columns)}")

    # X, y
    X = df.drop(columns=DROP_COLS, errors="ignore")
    y = df[TARGET].astype(int)

    # Güvenli olsun diye sadece sayısal kolonlar
    X = X.select_dtypes(include=["number"]).copy()
    if X.shape[1] == 0:
        raise ValueError("Sayısal feature bulunamadı. CSV kolonlarını kontrol et.")

    feature_names = list(X.columns)

    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )

    # Modeller (senin notebook ile uyumlu)
    models = {
        "LogReg": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE))
        ]),
        "SVC_RBF": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", SVC(kernel="rbf", probability=True, random_state=RANDOM_STATE))
        ]),
        "KNN": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", KNeighborsClassifier())
        ]),
        "RandomForest": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE))
        ]),
        "GBDT": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", GradientBoostingClassifier(random_state=RANDOM_STATE))
        ]),
        "GaussianNB": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", GaussianNB())
        ]),
        "LinearSVC+Calib": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", CalibratedClassifierCV(
                estimator=LinearSVC(random_state=RANDOM_STATE),
                method="sigmoid",
                cv=5
            ))
        ]),
    }

    cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    scoring = {
        "roc_auc": "roc_auc",
        "average_precision": "average_precision",
        "f1": "f1",
        "accuracy": "accuracy",
    }

    rows = []
    for name, pipe in models.items():
        scores = cross_validate(pipe, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1)
        rows.append({
            "model": name,
            "roc_auc_mean": float(np.mean(scores["test_roc_auc"])),
            "ap_mean": float(np.mean(scores["test_average_precision"])),
            "f1_mean": float(np.mean(scores["test_f1"])),
            "acc_mean": float(np.mean(scores["test_accuracy"])),
        })

    cv_df = pd.DataFrame(rows).sort_values(by=["roc_auc_mean", "ap_mean"], ascending=False)
    best_name = cv_df.iloc[0]["model"]
    best_pipe = models[best_name]

    print("\n=== CV Sonuçları (Top 5) ===")
    print(cv_df.head(5).to_string(index=False))
    print(f"\n✅ En iyi model (CV): {best_name}")

    # Best model ile test raporu
    best_model, proba, preds = fit_predict_proba(best_pipe, X_train, y_train, X_test)
    roc = roc_auc_score(y_test, proba)
    ap = average_precision_score(y_test, proba)
    f1 = f1_score(y_test, preds)
    acc = accuracy_score(y_test, preds)
    cm = confusion_matrix(y_test, preds)

    print("\n=== Test Sonuçları (Best Model) ===")
    print(f"ROC-AUC: {roc:.4f} | PR-AUC(AP): {ap:.4f} | F1: {f1:.4f} | Acc: {acc:.4f}")
    print("Confusion Matrix:\n", cm)

    # Kaydet
    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(best_model, os.path.join(MODEL_DIR, "best_model.joblib"))

    with open(os.path.join(MODEL_DIR, "feature_names.json"), "w", encoding="utf-8") as f:
        json.dump(feature_names, f, ensure_ascii=False, indent=2)

    with open(os.path.join(MODEL_DIR, "best_model_name.txt"), "w", encoding="utf-8") as f:
        f.write(str(best_name))

    print("\n✅ Model + feature listesi kaydedildi: model/ klasörü")


if __name__ == "__main__":
    main()
