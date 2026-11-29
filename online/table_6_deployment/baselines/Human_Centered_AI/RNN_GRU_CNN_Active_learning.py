import os
import sys
import pandas as pd
import numpy as np
import csv
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, confusion_matrix
from sklearn.preprocessing import label_binarize
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, SimpleRNN, GRU, Conv1D, MaxPooling1D, Flatten
from keras.models import clone_model


# ──────────────────────────────────────────────────────────────────────────────
# Dataset creation — only uses columns 0:9 for X, 9:13 for Y
# ──────────────────────────────────────────────────────────────────────────────
def create_dataset(dataset, look_back=1):
    dataX, dataY = [], []
    for i in range(len(dataset) - look_back + 1):
        a = dataset[i:(i + look_back), 0:9]
        dataX.append(a)
        label_vector = dataset[i + look_back - 1, 9:13]
        dataY.append(label_vector)
    return np.array(dataX), np.array(dataY)


def model_train(training_data, look_back, model_type='RNN'):
    trainX, trainY = create_dataset(training_data, look_back)

    trainX = trainX.astype('float32')
    trainY = trainY.astype('float32')

    n_timesteps, n_features = trainX.shape[1], trainX.shape[2]

    model = Sequential()
    if model_type == 'RNN':
        model.add(SimpleRNN(5, input_shape=(n_timesteps, n_features)))
    elif model_type == 'GRU':
        model.add(GRU(5, input_shape=(n_timesteps, n_features)))
    elif model_type == 'CNN':
        model.add(Conv1D(filters=5, kernel_size=2, activation='relu', input_shape=(n_timesteps, n_features)))
        model.add(MaxPooling1D(pool_size=2))
        model.add(Flatten())

    model.add(Dense(4, activation='softmax'))
    model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
    model.fit(trainX, trainY, epochs=10, batch_size=32, verbose=0)
    return model


# ──────────────────────────────────────────────────────────────────────────────
# Preprocessing: map prev_window string → pw_* dummies, Probe string → probe_* dummies
# The ACTUAL online pw_* values are overwritten dynamically during the loop;
# this function just creates correctly-shaped columns to start from.
# ──────────────────────────────────────────────────────────────────────────────
def preprocess_df(df):
    df = df.copy()
    for cat in ['HH', 'HL', 'LH', 'LL']:
        df[f'pw_{cat}'] = (df['prev_window'].astype(str).str.strip().str.upper() == cat).astype(float)
    for cat in ['HH', 'HL', 'LH', 'LL']:
        df[f'probe_{cat}'] = (df['Probe'].astype(str).str.strip().str.upper() == cat).astype(float)
    return df


# ──────────────────────────────────────────────────────────────────────────────
# Derive the initial prev_window for the very first segment of a video
# using valence_acc_video and arousal_acc_video (same logic as FHAS)
# ──────────────────────────────────────────────────────────────────────────────
def init_pw(row):
    val = row['valence_acc_video']
    aro = row['arousal_acc_video']
    if val == 1 and aro == 1:
        return 'HH'
    elif val == 1 and aro == 0:
        return 'HL'
    elif val == 0 and aro == 1:
        return 'LH'
    else:
        return 'LL'


PW_CATS = ['HH', 'HL', 'LH', 'LL']
IDX_TO_PW = {0: 'HH', 1: 'HL', 2: 'LH', 3: 'LL'}

# feature column layout in the numpy array:
# [0] Score  [1] GSRmean  [2] HRmean  [3] valence_acc  [4] arousal_acc
# [5] pw_HH  [6] pw_HL    [7] pw_LH   [8] pw_LL
# [9] probe_HH [10] probe_HL [11] probe_LH [12] probe_LL
TARGET_FEATURES = ['Score', 'GSRmean_persen_diff', 'HRmean_persen_diff',
                   'valence_acc_video', 'arousal_acc_video',
                   'pw_HH', 'pw_HL', 'pw_LH', 'pw_LL',
                   'probe_HH', 'probe_HL', 'probe_LH', 'probe_LL']
PW_COLS = [5, 6, 7, 8]   # column indices of pw_* in TARGET_FEATURES array


def set_pw_in_row(data_row, pw_str):
    """Overwrite pw_* columns (indices 5-8) of a 1-D numpy row in-place."""
    for j, cat in enumerate(PW_CATS):
        data_row[PW_COLS[j]] = 1.0 if pw_str == cat else 0.0


# ──────────────────────────────────────────────────────────────────────────────
# Online retraining loop — segment by segment (NOT accumulating)
# On probe: retrain on base_data + ONLY the current single window (non-accumulating)
# On confident: propagate predicted pw to the next segment
# Returns (probe_count, updated_model, confidence_scores, final_pw_state)
# ──────────────────────────────────────────────────────────────────────────────
def evaluate_and_retrain_online(model_copy, vid_data, T, base_training_data, look_back, model_type, init_pw_str):
    """
    vid_data  : (N, 13) numpy array for one video, columns as TARGET_FEATURES
    init_pw_str: the pw label to use for the very first segment of this video
    Returns: probe_count, updated_model, confidence_scores, last_pw_str

    Online prev_window propagation:
      - Before the loop, ALL rows are initialised to init_pw (best approximation for rows
        that have no prior prediction yet).
      - At each step i, ONLY the last row of the current window (row i+look_back-1) has its
        pw overwritten to curr_pw.  Earlier rows in the window were already correctly set
        in their own iteration and must NOT be changed again.
    """
    probe_count = 0
    confidence_scores = []
    curr_pw = init_pw_str
    probed_rows = []

    N = len(vid_data)

    # Initialise all rows to init_pw before the loop
    for r in range(N):
        set_pw_in_row(vid_data[r], init_pw_str)

    for i in range(N - look_back + 1):
        # Only update the LAST row of the current window with curr_pw
        set_pw_in_row(vid_data[i + look_back - 1], curr_pw)

        input_seq = vid_data[i:i + look_back, 0:9].astype(np.float32)
        testX = input_seq[np.newaxis, :, :]

        y_pred_probs = model_copy.predict(testX, verbose=0)
        max_conf = float(np.max(y_pred_probs))
        confidence_scores.append(max_conf)
        predicted_class = int(np.argmax(y_pred_probs[0]))
        predicted_pw = IDX_TO_PW[predicted_class]

        # True label is the probe column of the LAST row of the window
        true_class = int(np.argmax(vid_data[i + look_back - 1, 9:13]))
        true_pw = IDX_TO_PW[true_class]

        if max_conf >= T:
            curr_pw = predicted_pw
        else:
            # Probe triggered — accumulate only the single probed row (ground truth)
            probe_count += 1
            probed_row = vid_data[i + look_back - 1].copy()
            probed_rows.append(probed_row)
            curr_pw = true_pw

    # Retrain once at the end of the video if there were probes
    if len(probed_rows) > 0:
        accumulated_probes = np.array(probed_rows)
        base_training_data = np.concatenate([base_training_data, accumulated_probes], axis=0)
        model_copy = model_train(base_training_data, look_back, model_type)

    return probe_count, model_copy, confidence_scores, curr_pw, base_training_data


# ──────────────────────────────────────────────────────────────────────────────
# Online test loop — segment by segment, NO retraining
# Probe counted but model NOT updated
# ──────────────────────────────────────────────────────────────────────────────
def evaluate_test_online(model_copy, vid_data, T, look_back, init_pw_str):
    """
    Returns: pred_labels (list of int), probs (list of 4-d arrays),
             true_labels (list of int), test_probe_count, last_pw_str

    Same online prev_window propagation as evaluate_and_retrain_online:
      - All rows initialised to init_pw before loop.
      - Only the last row of each window is updated to curr_pw each step.
    """
    pred_labels = []
    probs_list = []
    true_labels = []
    test_probe_count = 0
    curr_pw = init_pw_str

    N = len(vid_data)

    # Initialise all rows to init_pw before the loop
    for r in range(N):
        set_pw_in_row(vid_data[r], init_pw_str)

    for i in range(N - look_back + 1):
        # Only update the LAST row of the current window with curr_pw
        set_pw_in_row(vid_data[i + look_back - 1], curr_pw)

        input_seq = vid_data[i:i + look_back, 0:9].astype(np.float32)
        y_pred = model_copy.predict(input_seq[np.newaxis, :, :], verbose=0)
        max_conf = float(np.max(y_pred))
        pred_class = int(np.argmax(y_pred[0]))
        predicted_pw = IDX_TO_PW[pred_class]

        true_class = int(np.argmax(vid_data[i + look_back - 1, 9:13]))
        true_pw = IDX_TO_PW[true_class]

        pred_labels.append(pred_class)
        probs_list.append(y_pred[0])
        true_labels.append(true_class)

        if max_conf >= T:
            curr_pw = predicted_pw
        else:
            test_probe_count += 1
            curr_pw = true_pw   # human provides label on probe

    return pred_labels, probs_list, true_labels, test_probe_count, curr_pw


# ──────────────────────────────────────────────────────────────────────────────
# Paths
# ──────────────────────────────────────────────────────────────────────────────
script_dir = os.path.dirname(os.path.abspath(__file__))
base_train_path = os.path.abspath(os.path.join(script_dir, "..", "..", "final metrics",
                                                "updated_v1_modified_alluser_norm_mean_normalized_allfeatures.csv"))
target_data_path = os.path.abspath(os.path.join(script_dir, "..", "dataset", "gt_mapped.csv"))

if not os.path.exists(base_train_path):
    print(f"Error: Base training file not found at {base_train_path}")
    sys.exit(1)
if not os.path.exists(target_data_path):
    print(f"Error: Target data file not found at {target_data_path}")
    sys.exit(1)

base_df = pd.read_csv(base_train_path)
target_df = pd.read_csv(target_data_path)

subject_ids = sorted(target_df['P_id'].unique().tolist())

# Base model: 30 non-target users, video_flag 1 & 2
base_train_slice = base_df[
    base_df['video_flag'].isin([1, 2]) &
    (~base_df['P_id'].isin(subject_ids))
].copy()
base_train_processed = preprocess_df(base_train_slice)

Number_of_retraining_videos = [1, 2, 3, 4]
Number_of_test_videos       = [5, 6, 7, 8]

threshold  = [0.80]
look_backs = [3]
model_types = ['RNN', 'GRU', 'CNN']

for look_back in look_backs:
    for T in threshold:
        for m_type in model_types:
            print(f"\n{'='*60}")
            print(f"Running model: {m_type}, look_back={look_back}, threshold={T}")
            print(f"{'='*60}")

            out_dir      = f"temp/{m_type}"
            out_test_dir = f"temp/{m_type}/test"
            os.makedirs(out_dir,      exist_ok=True)
            os.makedirs(out_test_dir, exist_ok=True)

            Accuracy, TPR, FPR           = [], [], []
            total_Probe, total_test_probe = [], []
            F1_score_formula, F1_score_total, F1_score_mean = [], [], []
            AUC_List = []

            # ── Train the single shared base model (once per config) ──
            base_training_data = base_train_processed[TARGET_FEATURES].values.copy()
            lstm_model = model_train(base_training_data, look_back, m_type)

            for s in subject_ids:
                model_copy = clone_model(lstm_model)
                model_copy.build(input_shape=lstm_model.input_shape)
                model_copy.set_weights(lstm_model.get_weights())
                model_copy.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

                user_df = target_df[target_df['P_id'] == s].copy()

                # ── RETRAINING PHASE ─────────────────────────────────
                curr_pw = None  # will be set per-video
                user_base_training_data = base_training_data.copy()
                for v in Number_of_retraining_videos:
                    vid_df = user_df[user_df['video_flag'] == v].sort_index()
                    if vid_df.empty:
                        continue
                    vid_processed = preprocess_df(vid_df)
                    # Inject LL for constant baseline environment
                    video_init_pw = 'LL'

                    vid_data = vid_processed[TARGET_FEATURES].values.copy()
                    print(f"Retrain start — Subject {s}, Video {v}")

                    probe_count, model_copy, confidence, curr_pw, user_base_training_data = evaluate_and_retrain_online(
                        model_copy, vid_data, T, user_base_training_data, look_back, m_type, video_init_pw
                    )

                    with open(f"{out_dir}/{T}_userwise_probe.csv", 'a', newline='') as csvfile:
                        csv.writer(csvfile).writerow([s, v, probe_count])
                    total_Probe.append(probe_count)

                # ── TEST PHASE ───────────────────────────────────────
                user_probs, user_true_auc = [], []
                user_Accuracy, user_F1_score_formula, user_F1_score_mean = [], [], []
                user_TPR, user_FPR = [], []
                userwise_test_probe = []
                test_probe_count = 0

                for v in Number_of_test_videos:
                    vid_df = user_df[user_df['video_flag'] == v].sort_index()
                    if vid_df.empty:
                        continue
                    vid_processed = preprocess_df(vid_df)
                    # Inject LL for constant baseline environment
                    video_init_pw = 'LL'

                    vid_data = vid_processed[TARGET_FEATURES].values.copy()

                    pred_labels, probs_list, true_labels, vid_probe_count, curr_pw = evaluate_test_online(
                        model_copy, vid_data, T, look_back, video_init_pw
                    )
                    test_probe_count += vid_probe_count

                    if len(pred_labels) == 0:
                        print(f"  [SKIP] Sub{s} Vid{v}: fewer rows than look_back, skipping.")
                        continue

                    user_probs.extend(probs_list)
                    user_true_auc.extend(true_labels)

                    test_label = np.array(true_labels)
                    y_predict  = np.array(pred_labels)

                    f1_macro_formula = f1_score(test_label, y_predict, average='macro', zero_division=0)
                    formula_accuracy = accuracy_score(test_label, y_predict)

                    tp = fp = fn = tn = 0
                    for class_label in range(4):
                        tp1 = np.sum((y_predict == class_label) & (test_label == class_label))
                        fp1 = np.sum((y_predict == class_label) & (test_label != class_label))
                        fn1 = np.sum((y_predict != class_label) & (test_label == class_label))
                        tn1 = np.sum((y_predict != class_label) & (test_label != class_label))
                        tp += tp1; fp += fp1; fn += fn1; tn += tn1

                        fpr1 = float(fp1 / (fp1 + tn1)) if (fp1 + tn1) != 0 else 0.0
                        tpr1 = float(tp1 / (tp1 + fn1)) if (tp1 + fn1) != 0 else 0.0
                        acc1 = float((tp1 + tn1) / (tp1 + tn1 + fp1 + fn1))

                        with open(f"{out_test_dir}/{T}_test_classwise_result.csv", 'a', newline='') as f:
                            csv.writer(f).writerow([s, v, class_label, acc1,
                                                    2*(tp1/(tp1+fp1) if (tp1+fp1)!=0 else 0)*
                                                    (tp1/(tp1+fn1) if (tp1+fn1)!=0 else 0)/
                                                    ((tp1/(tp1+fp1) if (tp1+fp1)!=0 else 0)+
                                                     (tp1/(tp1+fn1) if (tp1+fn1)!=0 else 0))
                                                    if ((tp1/(tp1+fp1) if (tp1+fp1)!=0 else 0)+
                                                        (tp1/(tp1+fn1) if (tp1+fn1)!=0 else 0))!=0 else 0.0,
                                                    tpr1, fpr1])

                    with open(f"{out_test_dir}/{T}_userwise_test_probe.csv", 'a', newline='') as f:
                        csv.writer(f).writerow([s, v, vid_probe_count])

                    total_test_probe.append(vid_probe_count)

                    fpr = float(fp / (fp + tn)) if (fp + tn) != 0 else 0.0
                    tpr = float(tp / (tp + fn)) if (tp + fn) != 0 else 0.0
                    
                    # Fix True Negative Inflation Bug by overriding with the correct sklearn accuracy calculated above
                    accuracy = float((tp + tn) / (tp + tn + fp + fn)) # (Legacy Inflated calculation)
                    
                    Accuracy.append(formula_accuracy)
                    FPR.append(fpr)
                    TPR.append(tpr)

                    precision_1 = tp / (tp + fp) if (tp + fp) != 0 else 0.0
                    recall_1    = tp / (tp + fn) if (tp + fn) != 0 else 0.0
                    f1_total    = 2*precision_1*recall_1/(precision_1+recall_1) if (precision_1+recall_1)!=0 else 0.0

                    cm = confusion_matrix(test_label, y_predict, labels=[0,1,2,3])
                    y_true_cm, y_pred_cm = [], []
                    for ii in range(4):
                        for jj in range(4):
                            y_true_cm.extend([ii]*cm[ii][jj])
                            y_pred_cm.extend([jj]*cm[ii][jj])
                    f1_per_class = f1_score(y_true_cm, y_pred_cm, average=None,
                                            labels=np.unique(y_true_cm), zero_division=0)
                    f1_macro_mean = np.mean(f1_per_class)

                    F1_score_formula.append(f1_macro_formula)
                    F1_score_total.append(f1_total)
                    F1_score_mean.append(f1_macro_mean)

                    with open(f"{out_test_dir}/{T}_test_userAndvideowise_result.csv", 'a', newline='') as f:
                        csv.writer(f).writerow([s, v, formula_accuracy, f1_macro_formula,
                                                f1_total, f1_macro_mean, tpr, fpr] + list(f1_per_class))

                    user_Accuracy.append(formula_accuracy)
                    user_TPR.append(tpr)
                    user_FPR.append(fpr)
                    user_F1_score_formula.append(f1_macro_formula)
                    user_F1_score_mean.append(f1_macro_mean)
                    userwise_test_probe.append(vid_probe_count)

                # AUC across all test segments for this user
                u_auc = 0.5
                try:
                    yt_bin = label_binarize(user_true_auc, classes=[0,1,2,3])
                    yp_bin = np.array(user_probs)
                    u_auc_list = [roc_auc_score(yt_bin[:,ci], yp_bin[:,ci])
                                  for ci in range(4) if len(np.unique(yt_bin[:,ci])) > 1]
                    if u_auc_list:
                        u_auc = np.mean(u_auc_list)
                except Exception:
                    pass
                AUC_List.append(u_auc)

                userwise_total  = sum(userwise_test_probe)
                Probing_rate_u  = float(userwise_total / len(Number_of_test_videos))
                with open(f"{out_test_dir}/{T}_test_userwise_result.csv", 'a', newline='') as f:
                    w = csv.writer(f)
                    w.writerow([s, userwise_total, Probing_rate_u,
                                round(np.mean(user_Accuracy),4),
                                round(np.mean(user_F1_score_mean),4),
                                round(np.mean(user_TPR),4),
                                round(np.mean(user_FPR),4)])

            # ── FINAL AGGREGATE METRICS ──────────────────────────────
            Total_Accuracy = round(np.mean(Accuracy), 4)
            Std_Accuracy   = round(np.std(Accuracy, ddof=1), 4)

            Total_F1_scores_formula = round(np.mean(F1_score_formula), 4)
            Std_F1_scores_formula   = round(np.std(F1_score_formula, ddof=1), 4)

            Total_F1_scores_mean = round(np.mean(F1_score_mean), 4)
            Std_F1_scores_mean   = round(np.std(F1_score_mean, ddof=1), 4)

            Total_Mean_AUC = round(np.mean(AUC_List), 4)
            Std_AUC        = round(np.std(AUC_List, ddof=1), 4)

            Total_TPR = round(np.mean(TPR), 4)
            Total_FPR = round(np.mean(FPR), 4)

            total_retrain        = sum(total_Probe)
            total_test           = sum(total_test_probe)
            Probing_rate         = float(total_retrain / (len(subject_ids) * len(Number_of_retraining_videos)))
            test_Probing_rate    = float(total_test    / (len(subject_ids) * len(Number_of_test_videos)))

            print(f"\nFinal Statistics for {m_type} (All 12):")
            print(f"Accuracy: {Total_Accuracy * 100:.2f} ± {Std_Accuracy * 100:.2f}")
            print(f"F1-macro: {Total_F1_scores_mean * 100:.2f} ± {Std_F1_scores_mean * 100:.2f}")
            print(f"AUC:      {Total_Mean_AUC * 100:.2f} ± {Std_AUC * 100:.2f}")
            print(f"PR Retrain: {Probing_rate:.4f}, PR Test: {test_Probing_rate:.4f}\n")

            with open(f"temp/{m_type}_all_12_result.csv", 'w', newline='') as f2:
                csv.writer(f2).writerow([Total_Accuracy*100, Std_Accuracy*100,
                                         Total_F1_scores_mean*100, Std_F1_scores_mean*100,
                                         Total_Mean_AUC, Std_AUC, Probing_rate, test_Probing_rate])
