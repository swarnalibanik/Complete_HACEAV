import os
import sys
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.models import Sequential, clone_model
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.optimizers import Adam
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.preprocessing import label_binarize
import warnings
warnings.filterwarnings('ignore')

# ----------------------------------------------------------------------
# Configuration & Constants
# ----------------------------------------------------------------------
STRATEGY_NAME = "Least-Confidence (HACEAV)"
CONFIDENCE_THRESHOLD = 0.80

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ONLINE_ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))

BASE_MODEL_PATH = os.path.join(ONLINE_ROOT, "haceav_base_model.h5")
BASE_TRAIN_CSV = os.path.join(ONLINE_ROOT, "base_training_data_30users_flags12.csv")
GT_CSV_PATH = os.path.join(ONLINE_ROOT, "updated_v1_modified_alluser_norm_mean_normalized_allfeatures.csv")
DATASETS_OLD_DIR = os.path.join(ONLINE_ROOT, "datasets_old")
OUTPUT_DATASETS_DIR = os.path.join(SCRIPT_DIR, "datasets")
os.makedirs(OUTPUT_DATASETS_DIR, exist_ok=True)

uid_to_pid = {1:1, 2:3, 3:11, 4:5, 5:17, 6:10, 7:16, 8:38, 9:21, 10:36, 11:42, 12:4}

CLASSES = ['HH', 'HL', 'LH', 'LL']
LABEL_TO_INDEX = {"HH": 0, "HL": 1, "LH": 2, "LL": 3}
INDEX_TO_LABEL = {0: "HH", 1: "HL", 2: "LH", 3: "LL"}
LABEL_TO_ONEHOT = {
    "HH": [1, 0, 0, 0],
    "HL": [0, 1, 0, 0],
    "LH": [0, 0, 1, 0],
    "LL": [0, 0, 0, 1]
}

TARGET_FEATURES = [
    'Score', 'GSRmean_persen_diff', 'HRmean_persen_diff',
    'valence_acc_video', 'arousal_acc_video',
    'pw_HH', 'pw_HL', 'pw_LH', 'pw_LL',
    'probe_HH', 'probe_HL', 'probe_LH', 'probe_LL'
]

# ----------------------------------------------------------------------
# Uncertainty metric: Least-Confidence (HACEAV Proposed Method)
# ----------------------------------------------------------------------
def confidence_score(probs):
    return float(np.max(np.asarray(probs, dtype=np.float64)))

def should_query(probs, threshold=CONFIDENCE_THRESHOLD):
    return confidence_score(probs) < threshold

# ----------------------------------------------------------------------
# Model training helper
# ----------------------------------------------------------------------
def create_dataset(dataset, look_back=3):
    dataX, dataY = [], []
    for i in range(len(dataset) - look_back + 1):
        a = dataset[i:(i + look_back), 0:9]
        dataX.append(a)
        label_vector = dataset[i + look_back - 1, 9:13]
        dataY.append(label_vector)
    return np.array(dataX), np.array(dataY)

def train_retrained_model(data_df, look_back=3, epochs=70, batch_size=8):
    training_data = data_df[TARGET_FEATURES].values
    trainX, trainY = create_dataset(training_data, look_back)
    trainX = trainX.astype('float32')
    trainY = trainY.astype('float32')
    
    n_timesteps, n_features = trainX.shape[1], trainX.shape[2]
    model = Sequential([
        LSTM(50, input_shape=(n_timesteps, n_features)),
        Dropout(0.2),
        Dense(64, activation='relu'),
        Dense(32, activation='relu'),
        Dense(4, activation='softmax')
    ])
    model.compile(loss='categorical_crossentropy', optimizer=Adam(), metrics=['accuracy'])
    model.fit(trainX, trainY, epochs=epochs, batch_size=batch_size, verbose=0)
    return model

# ----------------------------------------------------------------------
# Main simulation loop
# ----------------------------------------------------------------------
def run_haceav_simulation():
    print("=" * 70)
    print(f"STARTING ONLINE QUERYING STRATEGY SIMULATION: {STRATEGY_NAME.upper()}")
    print(f"Confidence Threshold: {CONFIDENCE_THRESHOLD}")
    print(f"Input Data Stream: {DATASETS_OLD_DIR}")
    print("=" * 70)

    if not os.path.exists(BASE_MODEL_PATH):
        raise FileNotFoundError(f"Base model not found at {BASE_MODEL_PATH}. Train it first!")

    base_model = tf.keras.models.load_model(BASE_MODEL_PATH)
    base_df = pd.read_csv(BASE_TRAIN_CSV)
    gt_df = pd.read_csv(GT_CSV_PATH)

    total_retrain_probes = 0
    total_test_probes = 0

    for uid in range(1, 13):
        pid = uid_to_pid[uid]
        pred_source_file = os.path.join(DATASETS_OLD_DIR, f"online_predictions_user{uid}.csv")
        if not os.path.exists(pred_source_file):
            print(f"Error: {pred_source_file} not found!"); continue

        df_user_raw = pd.read_csv(pred_source_file)
        # Extract chronological watch sequence directly from datasets_old
        watch_seq = list(dict.fromkeys(df_user_raw['video_id'].dropna().astype(int)))
        print(f"\n>>> Simulating User {uid} (P_id = {pid}) | Videos: {watch_seq}")

        # Clone base model for this user
        user_model = clone_model(base_model)
        user_model.set_weights(base_model.get_weights())

        user_gt = gt_df[gt_df['P_id'] == pid].copy()

        user_retrain_probes = 0
        user_test_probes = 0

        accumulated_probed_rows = []
        user_pred_records = []

        for v_idx, vid in enumerate(watch_seq):
            is_retraining_phase = (v_idx < 4)

            df_vid = df_user_raw[df_user_raw['video_id'] == vid].copy()
            gt_vid = user_gt[user_gt['video_id'] == vid].copy()
            min_len = min(len(df_vid), len(gt_vid))
            if min_len == 0:
                print(f"Warning: Zero aligned segments for User {uid}, video {vid}!")
                continue

            probes_in_vid = 0
            sliding_buffer = []
            tracker_prev_window = "LL"  # Blue screen carryover reset

            new_probed_this_video = []

            for i in range(min_len):
                row_raw = df_vid.iloc[i]
                row_gt = gt_vid.iloc[i]

                score = float(row_raw['Score'])
                gsr = float(row_raw['GSRmean_persen_diff'])
                hr = float(row_raw['HRmean_persen_diff'])
                val_acc = float(row_raw['valence_acc_video'])
                aro_acc = float(row_raw['arousal_acc_video'])
                gt_label = str(row_gt['Probe']).strip().upper()

                pw_oh = LABEL_TO_ONEHOT.get(tracker_prev_window, [0, 0, 0, 1])
                feat_9 = [score, gsr, hr, val_acc, aro_acc, pw_oh[0], pw_oh[1], pw_oh[2], pw_oh[3]]
                sliding_buffer.append(feat_9)
                if len(sliding_buffer) > 3:
                    sliding_buffer.pop(0)

                is_probed = False
                pred_probs = [0.25, 0.25, 0.25, 0.25]
                confidence = 0.25

                if i < 3:
                    # Buffer filling (segments 1, 2, 3)
                    assigned_label = tracker_prev_window
                    pred_probs = list(LABEL_TO_ONEHOT.get(assigned_label, [0,0,0,1]))
                    confidence = 1.0
                    is_probed = False
                elif i == 3:
                    # Segment 4 (4th segment): First real prediction + COMPULSORY PROBE
                    lstm_in = np.array(sliding_buffer).reshape(1, 3, 9).astype('float32')
                    pred_probs = user_model.predict(lstm_in, verbose=0)[0]
                    confidence = float(np.max(pred_probs))

                    is_probed = True
                    probes_in_vid += 1
                    assigned_label = gt_label

                    if is_retraining_phase:
                        probe_oh = LABEL_TO_ONEHOT[gt_label]
                        new_probed_this_video.append(feat_9 + probe_oh)
                else:
                    # Segment 5 onwards
                    lstm_in = np.array(sliding_buffer).reshape(1, 3, 9).astype('float32')
                    pred_probs = user_model.predict(lstm_in, verbose=0)[0]
                    confidence = float(np.max(pred_probs))
                    pred_class = INDEX_TO_LABEL[np.argmax(pred_probs)]

                    # Check least-confidence query rule (max probability < 0.80)
                    if should_query(pred_probs, CONFIDENCE_THRESHOLD):
                        is_probed = True

                    # Retraining fallback: if past 70% of video and < 2 probes
                    if is_retraining_phase and (i >= int(0.70 * min_len)) and (probes_in_vid < 2):
                        is_probed = True

                    if is_probed:
                        probes_in_vid += 1
                        assigned_label = gt_label
                        if is_retraining_phase:
                            probe_oh = LABEL_TO_ONEHOT[gt_label]
                            new_probed_this_video.append(feat_9 + probe_oh)
                    else:
                        assigned_label = pred_class

                tracker_prev_window = assigned_label

                probe_oh = LABEL_TO_ONEHOT.get(assigned_label, [0, 0, 0, 1])
                user_pred_records.append({
                    'Score': score,
                    'GSRmean_persen_diff': gsr,
                    'HRmean_persen_diff': hr,
                    'valence_acc_video': val_acc,
                    'arousal_acc_video': aro_acc,
                    'pw_HH': float(pred_probs[0]),
                    'pw_HL': float(pred_probs[1]),
                    'pw_LH': float(pred_probs[2]),
                    'pw_LL': float(pred_probs[3]),
                    'probe_HH': probe_oh[0],
                    'probe_HL': probe_oh[1],
                    'probe_LH': probe_oh[2],
                    'probe_LL': probe_oh[3],
                    'video_id': vid,
                    'probed': is_probed,
                    'Confidence': float(confidence)
                })

            phase_name = "Retrain" if is_retraining_phase else "Test"
            print(f"  [{phase_name}] Video {vid} (K={min_len}): {probes_in_vid} probes")

            if is_retraining_phase:
                user_retrain_probes += probes_in_vid
                accumulated_probed_rows.extend(new_probed_this_video)

                if len(new_probed_this_video) > 0:
                    probed_df = pd.DataFrame(accumulated_probed_rows, columns=TARGET_FEATURES)
                    combined_train = pd.concat([base_df, probed_df], ignore_index=True)
                    print(f"    -> Retraining model after video {vid}: total {len(combined_train)} samples ({len(accumulated_probed_rows)} probed)...")
                    user_model = train_retrained_model(combined_train)
                else:
                    print(f"    -> No new probes in video {vid}, retaining current model.")
            else:
                user_test_probes += probes_in_vid

        total_retrain_probes += user_retrain_probes
        total_test_probes += user_test_probes

        pred_df = pd.DataFrame(user_pred_records)
        user_csv_path = os.path.join(OUTPUT_DATASETS_DIR, f"online_predictions_user{uid}.csv")
        pred_df.to_csv(user_csv_path, index=False)
        print(f"  Saved User {uid} predictions to: {user_csv_path}")

    # ------------------------------------------------------------------
    # Evaluation matching calc_final_metrics.py
    # ------------------------------------------------------------------
    print("\n" + "=" * 75)
    print("FINAL EVALUATION METRICS (TEST PHASE: LAST 4 VIDEOS)")
    print("=" * 75)
    print(f"{'Uid':<5} | {'P_id':<5} | {'Acc (%)':>10} | {'F1 (%)':>10} | {'AUC (%)':>10}")
    print("-" * 75)

    acc_list, f1_list, auc_list = [], [], []

    for uid, pid in uid_to_pid.items():
        pred_file = os.path.join(OUTPUT_DATASETS_DIR, f"online_predictions_user{uid}.csv")
        df_pred = pd.read_csv(pred_file)
        gt_u = gt_df[gt_df['P_id'] == pid]

        unique_vids = df_pred['video_id'].dropna().unique()
        target_vids = unique_vids[-4:]  # Last 4 in watch order

        y_true_all, y_pred_all, y_pred_probs_all = [], [], []

        for vid in target_vids:
            df_vid = df_pred[df_pred['video_id'] == vid]
            gt_vid = gt_u[gt_u['video_id'] == vid]
            min_len = min(len(df_vid), len(gt_vid))
            if min_len == 0:
                continue

            y_pred = df_vid[['pw_HH', 'pw_HL', 'pw_LH', 'pw_LL']].iloc[:min_len]
            y_pred_cls = y_pred.idxmax(axis=1).str.replace('pw_', '').tolist()
            probed_vals = df_vid['probed'].iloc[:min_len].tolist()
            y_true_gt = gt_vid['Probe'].iloc[:min_len].astype(str).str.strip().str.upper().tolist()

            for i in range(min_len):
                if str(probed_vals[i]).lower() in ['false', '0', '0.0', 'none']:
                    y_true_all.append(y_true_gt[i])
                else:
                    y_true_all.append(y_pred_cls[i])

            y_pred_all.extend(y_pred_cls)
            y_pred_probs_all.extend(y_pred.values.tolist())

        acc = accuracy_score(y_true_all, y_pred_all) * 100
        f1 = f1_score(y_true_all, y_pred_all, average='macro', labels=CLASSES) * 100
        y_true_bin = label_binarize(y_true_all, classes=CLASSES)
        try:
            valid_cols = [i for i in range(4) if y_true_bin[:, i].sum() > 0]
            auc_val = roc_auc_score(
                y_true_bin[:, valid_cols],
                np.array(y_pred_probs_all)[:, valid_cols],
                average='macro', multi_class='ovr'
            ) * 100 if len(valid_cols) > 1 else float('nan')
        except:
            auc_val = float('nan')

        acc_list.append(acc)
        f1_list.append(f1)
        if not np.isnan(auc_val):
            auc_list.append(auc_val)

        auc_str = f'{auc_val:.2f}' if not np.isnan(auc_val) else 'N/A'
        print(f"{uid:<5} | {pid:<5} | {acc:>10.2f} | {f1:>10.2f} | {auc_str:>10}")

    retrain_probe_rate = total_retrain_probes / (12 * 4)
    test_probe_rate = total_test_probes / (12 * 4)

    print("+" * 75)
    print(f"{'Mean':<5} | {'':5} | {np.mean(acc_list):>10.2f}%| {np.mean(f1_list):>10.2f}%| {np.mean(auc_list):>10.2f}%")
    print(f"{'Std':<5} | {'':5} | {np.std(acc_list)/100:>10.4f} | {np.std(f1_list)/100:>10.4f} | {np.std(auc_list)/100:>10.4f}")
    print("\nPROBING RATES:")
    print(f"  Retraining Probing Rate: {retrain_probe_rate:.4f} probes/video")
    print(f"  Testing Probing Rate:    {test_probe_rate:.4f} probes/video")
    print("=" * 75)

    report_file = os.path.join(SCRIPT_DIR, "haceav_online_results.txt")
    with open(report_file, "w") as f:
        f.write(f"Online Strategy: {STRATEGY_NAME}\n")
        f.write(f"Threshold: {CONFIDENCE_THRESHOLD}\n")
        f.write(f"Mean Accuracy: {np.mean(acc_list):.2f}% +/- {np.std(acc_list)/100:.4f}\n")
        f.write(f"Mean F1-macro: {np.mean(f1_list):.2f}% +/- {np.std(f1_list)/100:.4f}\n")
        f.write(f"Mean AUC-ROC:  {np.mean(auc_list):.2f}% +/- {np.std(auc_list)/100:.4f}\n")
        f.write(f"Retrain Probing Rate: {retrain_probe_rate:.4f} probes/video\n")
        f.write(f"Test Probing Rate:    {test_probe_rate:.4f} probes/video\n")

if __name__ == "__main__":
    run_haceav_simulation()
