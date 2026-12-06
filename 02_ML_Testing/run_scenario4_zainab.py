# libraries for data, logistic regression and plots
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# paths for private csv and scenario 4 output folder
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PRIVATE_CSV = os.path.join(BASE_DIR, "private_data", "our_team_sensor_logger_final.csv")
OUT_DIR = os.path.join(BASE_DIR, "outputs_scenario4")
os.makedirs(OUT_DIR, exist_ok=True)

# 14 shared activity labels and columns we dont need
LABELS = [
    "SITTING", "WALKING", "RUNNING", "SLEEPING", "IN_CLASS", "IN_A_CAR",
    "AT_HOME", "PHONE_IN_POCKET", "SURFING_THE_INTERNET", "COMPUTER_WORK",
    "AT_SCHOOL", "PHONE_IN_HAND", "PHONE_IN_BAG", "PHONE_ON_TABLE"
]
IGNORE_COLS = {"datetime", "timestamp", "time", "seconds_elapsed", "date", "recording_time", "participant", "user", "uuid"}

# load team csv and check if file exists
assert os.path.exists(PRIVATE_CSV), f"Missing file: {PRIVATE_CSV}"
df = pd.read_csv(PRIVATE_CSV)

group_col = next((c for c in ["participant", "user", "uuid"] if c in df.columns), None)
assert group_col is not None, "No participant/user/uuid column found for cross-user split."

label_cols = [f"label:{l}" if f"label:{l}" in df.columns else l for l in LABELS]
label_cols = [c for c in label_cols if c in df.columns]
clean_names = [c.replace("label:", "") for c in label_cols]

feature_cols = [
    c for c in df.columns
    if c not in IGNORE_COLS and c not in label_cols and not c.startswith("label:")
    and pd.api.types.is_numeric_dtype(df[c])
]

X = df[feature_cols]
Y = df[label_cols].fillna(0).astype(int)
groups = df[group_col].astype(str)

# leave-one-user-out split (train on 3 teammates, test on 1)
logo = LeaveOneGroupOut()
fold_rows = []
all_y_true = []
all_y_pred = []

for train_idx, test_idx in logo.split(X, Y, groups):
    held_out_user = groups.iloc[test_idx].unique()[0]
    X_train_raw, X_test_raw = X.iloc[train_idx], X.iloc[test_idx]
    Y_train, Y_test = Y.iloc[train_idx], Y.iloc[test_idx]

    # fill missing values with median and scale features
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    X_train = scaler.fit_transform(imputer.fit_transform(X_train_raw))
    X_test = scaler.transform(imputer.transform(X_test_raw))

    # train one logistic regression model per activity label
    Y_pred = np.zeros_like(Y_test.values)
    for i in range(len(label_cols)):
        y_col_train = Y_train.iloc[:, i].values
        # use dummy classifier if a label only has 1 class in training data
        if len(np.unique(y_col_train)) < 2:
            clf = DummyClassifier(strategy="most_frequent")
        else:
            clf = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)
        clf.fit(X_train, y_col_train)
        Y_pred[:, i] = clf.predict(X_test)

    all_y_true.append(Y_test.values)
    all_y_pred.append(Y_pred)

    fold_rows.append({
        "Held_Out_User": held_out_user,
        "Label_Accuracy": round(float((Y_test.values == Y_pred).mean()), 4),
        "Exact_Subset_Accuracy": round(float(accuracy_score(Y_test, Y_pred)), 4),
        "Precision": round(float(precision_score(Y_test, Y_pred, average="micro", zero_division=0)), 4),
        "Recall": round(float(recall_score(Y_test, Y_pred, average="micro", zero_division=0)), 4),
        "Micro_F1": round(float(f1_score(Y_test, Y_pred, average="micro", zero_division=0)), 4),
    })

# merge all 4 folds to get overall average and save csv
Y_true_all = np.vstack(all_y_true)
Y_pred_all = np.vstack(all_y_pred)

avg_row = {
    "Held_Out_User": "AVERAGE (ALL 4 USERS)",
    "Label_Accuracy": round(float((Y_true_all == Y_pred_all).mean()), 4),
    "Exact_Subset_Accuracy": round(float(accuracy_score(Y_true_all, Y_pred_all)), 4),
    "Precision": round(float(precision_score(Y_true_all, Y_pred_all, average="micro", zero_division=0)), 4),
    "Recall": round(float(recall_score(Y_true_all, Y_pred_all, average="micro", zero_division=0)), 4),
    "Micro_F1": round(float(f1_score(Y_true_all, Y_pred_all, average="micro", zero_division=0)), 4),
}
fold_rows.append(avg_row)

res_df = pd.DataFrame(fold_rows)
res_df.to_csv(os.path.join(OUT_DIR, "Scenario4_Results_Zainab_LogisticRegression.csv"), index=False)
print("\n=== Scenario 4 Cross-User Results (Zainab - Logistic Regression) ===")
print(res_df.to_string(index=False))

# bar chart for average cross-user scores
metric_keys = ["Label_Accuracy", "Exact_Subset_Accuracy", "Precision", "Recall", "Micro_F1"]
plt.figure(figsize=(8, 5))
bars = plt.bar(metric_keys, [avg_row[k] for k in metric_keys], color="#EA580C")
plt.ylim(0, 1.05)
plt.title("Scenario 4 (Cross-User LOUO Average) - Zainab (Logistic Regression)")
plt.ylabel("Score")
plt.xticks(rotation=15)
for b in bars:
    plt.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.02, f"{b.get_height():.2f}", ha="center")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "Scenario4_Metrics_Zainab_LogisticRegression.png"), dpi=200)
plt.close()

# horizontal bar chart for per-label f1 scores
per_label_f1 = [f1_score(Y_true_all[:, i], Y_pred_all[:, i], zero_division=0) for i in range(len(label_cols))]
plt.figure(figsize=(10, 6))
plt.barh(clean_names, per_label_f1, color="#0D9488")
plt.xlim(0, 1.05)
plt.xlabel("F1 Score")
plt.title("Scenario 4 Per-Label F1 (Cross-User) - Zainab (Logistic Regression)")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "Scenario4_PerLabel_Zainab_LogisticRegression.png"), dpi=200)
plt.close()

print(f"\nSaved all 3 outputs to: {OUT_DIR}")