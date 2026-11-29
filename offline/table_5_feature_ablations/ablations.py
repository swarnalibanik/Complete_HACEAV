import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.preprocessing import label_binarize


# =========================================================
# 1. LOAD DATA
# =========================================================
data = pd.read_csv("low_overlap_prevwindow.csv")

mapping = {'LL': 0, 'HL': 1, 'HH': 2, 'LH': 3}

# Map Probe safely
data['Probe'] = data['Probe'].astype(str).map(mapping)


# =========================================================
# 2. HANDLE prev_window (ROBUST)
# =========================================================
# Convert everything to string first (handles mixed types)
data['prev_window'] = data['prev_window'].astype(str)

# Map known labels
data['prev_window'] = data['prev_window'].map(mapping)

# Convert numeric-like values (e.g., '2') safely
data['prev_window'] = pd.to_numeric(data['prev_window'], errors='coerce')

# Fill missing and convert to int
data['prev_window'] = data['prev_window'].fillna(0).astype(int)


# One-hot encoding for prev_window
prev_onehot = pd.get_dummies(data['prev_window'], prefix='prev')

# Ensure all 4 columns exist
for i in range(4):
    if f'prev_{i}' not in prev_onehot.columns:
        prev_onehot[f'prev_{i}'] = 0

# Maintain order
prev_onehot = prev_onehot[['prev_0', 'prev_1', 'prev_2', 'prev_3']]

# Merge back
data = pd.concat([data, prev_onehot], axis=1)


# =========================================================
# 3. FEATURE GROUPS
# =========================================================
S1 = ['GSRmean_diff', 'HRmean_diff', 'Score']
S2 = ['valence_acc_video', 'arousal_acc_video']
S3 = ['prev_0', 'prev_1', 'prev_2', 'prev_3']

feature_sets = {
    "Only S1": S1,
    "Only S2": S2,
    "Only S3": S3,
    "S1 + S2": S1 + S2,
    "S1 + S3": S1 + S3,
    "S2 + S3": S2 + S3,
    "S1 + S2 + S3": S1 + S2 + S3
}

CLASSES = [0, 1, 2, 3]

results = []

# RNG used only by the "Only S3" sequential evaluation
rng = np.random.default_rng(42)


# =========================================================
# 4. LOOP OVER FEATURE SETS
# =========================================================
for name, features in feature_sets.items():

    # -----------------------------------------------------
    # "Only S3": sequential (per P_id / video_id) evaluation
    # -----------------------------------------------------
    if name == "Only S3":

        cols = features + ["Probe", "P_id", "video_id"]
        df = data[cols].dropna().copy()

        train_parts = []
        test_parts = []

        for (_, _), g in df.groupby(["P_id", "video_id"], sort=False):
            g = g.sort_index()
            if len(g) < 2:
                continue
            split = int(len(g) * 0.8)
            split = max(1, min(split, len(g) - 1))
            train_parts.append(g.iloc[:split])
            test_parts.append(g.iloc[split:])

        if len(train_parts) == 0:
            print(f"Skipping {name} (not enough data)")
            continue

        train_df = pd.concat(train_parts, ignore_index=False)
        test_df = pd.concat(test_parts, ignore_index=False)

        X_train = train_df[features]
        y_train = train_df["Probe"]

        model = RandomForestClassifier(
            n_estimators=200,
            random_state=42
        )
        model.fit(X_train, y_train)

        pred_dict = {}
        prob_dict = {}

        for (_, _), g in test_df.groupby(["P_id", "video_id"], sort=False):
            g = g.sort_index()
            previous = rng.integers(0, 4)

            for idx, row in g.iterrows():
                x = row[features].copy()

                for c in S3:
                    if c in x.index:
                        x[c] = 0
                if "prev_0" in x.index:
                    x[f"prev_{previous}"] = 1

                prob = model.predict_proba(pd.DataFrame([x]))[0]
                pred = int(np.argmax(prob))

                pred_dict[idx] = pred
                prob_dict[idx] = prob
                previous = pred

        ordered = test_df.sort_index().index

        y_test = test_df.loc[ordered, "Probe"].values
        y_pred = np.array([pred_dict[i] for i in ordered])
        y_prob = np.array([prob_dict[i] for i in ordered])

    # -----------------------------------------------------
    # All other feature sets: original code (unchanged)
    # -----------------------------------------------------
    else:

        df = data[features + ['Probe']].dropna()

        X = df[features]
        y = df['Probe']

        if y.nunique() < 2:
            print(f"Skipping {name} (not enough class diversity)")
            continue

        # Stratified split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=0.2,
            stratify=y,
            random_state=42
        )

        # Model
        model = RandomForestClassifier(
            n_estimators=200,
            random_state=42
        )

        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)

    # Metrics
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average='macro')

    # AUC (robust)
    y_test_bin = label_binarize(y_test, classes=CLASSES)

    valid_classes = [i for i in range(4) if np.sum(y_test_bin[:, i]) > 0]

    if len(valid_classes) > 1:
        auc = roc_auc_score(
            y_test_bin[:, valid_classes],
            y_prob[:, valid_classes],
            average='macro',
            multi_class='ovr'
        )
    else:
        auc = np.nan

    results.append([name, ", ".join(features), acc, f1, auc])


# =========================================================
# 5. RESULTS
# =========================================================
results_df = pd.DataFrame(
    results,
    columns=["Feature Set", "Features Used", "Accuracy", "Macro F1", "Macro AUC"]
)

print(results_df)