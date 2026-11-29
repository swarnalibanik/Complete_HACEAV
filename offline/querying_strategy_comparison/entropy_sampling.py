import os
import csv
import statistics
import numpy as np
import pandas as pd
from keras.models import Sequential, clone_model
from keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.optimizers import Adam
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, roc_auc_score

os.makedirs("temp3/test", exist_ok=True)


# ----------------------------------------------------------------------
# Entropy sampling
# ----------------------------------------------------------------------
def entropy_score(probs, n_classes=4, eps=1e-12):
    """
    Normalized Shannon entropy of the predicted class distribution, in [0, 1]:
        H(p) = -sum_c p_c * log(p_c) / log(n_classes)
    0 -> all probability mass on one class (very certain)
    1 -> uniform over all classes (maximally uncertain)
    It uses the WHOLE predicted distribution, not just the top class.
    """
    p = np.clip(np.asarray(probs, dtype=np.float64).ravel(), eps, 1.0)
    return float(-np.sum(p * np.log(p)) / np.log(n_classes))


def should_probe(probs, entropy_threshold):
    """Probe (ask the user for the true label) when entropy > threshold."""
    return entropy_score(probs) > entropy_threshold


def safe_auc(y_true, y_probs, n_classes=4):
    """
    Macro one-vs-rest AUC over the classes that can be scored.
    A class is skipped if the video has no positives or no negatives for it
    (AUC is undefined there). Returns NaN if no class can be scored.
    """
    y_true = np.asarray(y_true)
    y_probs = np.asarray(y_probs)
    aucs = []
    for c in range(n_classes):
        binary = (y_true == c).astype(int)
        if binary.sum() == 0 or binary.sum() == len(binary):
            continue
        aucs.append(roc_auc_score(binary, y_probs[:, c]))
    return float(np.mean(aucs)) if aucs else float('nan')


# ----------------------------------------------------------------------
# Data helpers / model
# ----------------------------------------------------------------------
def create_dataset(dataset, look_back=1):
    dataX, dataY = [], []
    for i in range(len(dataset) - look_back + 1):
        a = dataset[i:(i + look_back), 0:9]
        dataX.append(a)
        label_vector = dataset[i + look_back - 1, 9:13]
        dataY.append(label_vector)
    return np.array(dataX), np.array(dataY)


def model_train(training_data, look_back):
    trainX, trainY = create_dataset(training_data, look_back)
    print("Shape after reshaping:", trainX.shape, trainY.shape)

    trainX = trainX.astype('float32')
    trainY = trainY.astype('float32')

    n_timesteps, n_features = trainX.shape[1], trainX.shape[2]

    model = Sequential()
    model.add(LSTM(50, input_shape=(n_timesteps, n_features)))
    model.add(Dropout(0.2))
    model.add(Dense(64, activation='relu'))
    model.add(Dense(32, activation='relu'))
    model.add(Dense(4, activation='softmax'))

    model.compile(loss='categorical_crossentropy', optimizer=Adam(), metrics=['accuracy'])
    model.fit(trainX, trainY, epochs=70, batch_size=8, verbose=1)

    print("Training done")
    return model


# ----------------------------------------------------------------------
# Retraining loop (entropy-sampling based probing)
# ----------------------------------------------------------------------
def evaluate_and_retrain(model_retrained, user_data, T, selected_training_data, look_back):
    """
    T is the normalized ENTROPY threshold in [0, 1].
    entropy <= T : confident -> use predicted class as next row's previous-window label
    entropy >  T : uncertain -> probe user (true label available), add window, retrain
    """
    probe_count = 0
    entropy_scores = []

    for i in range(len(user_data) - look_back - 1):
        retrain_test_data = user_data[i:i + look_back]

        testX, _ = create_dataset(retrain_test_data, look_back)
        testX = np.array(testX).astype(np.float32)
        testX = testX.reshape((1, testX.shape[1], testX.shape[2]))

        y_pred_probs = model_retrained.predict(testX, verbose=0)
        entropy = entropy_score(y_pred_probs)
        entropy_scores.append(entropy)

        predicted_class = int(np.argmax(y_pred_probs[0]))

        print(f"Model prediction: {y_pred_probs}, Entropy: {entropy:.4f}")

        if not should_probe(y_pred_probs, T):
            print("→ Entropy low enough (confident).")
            if (i + 1) < len(user_data):
                print(f"Updating label at row {i+1} from {user_data[i+1, 5:9]}")
                one_hot_label = np.zeros(4, dtype=int)
                one_hot_label[predicted_class] = 1
                user_data[i + 1, 5:9] = one_hot_label
                print(f"Updated label at row {i+1} to {user_data[i+1, 5:9]}")
        else:
            print("→ Entropy above threshold. Probing & retraining...")
            probe_count += 1
            selected_training_data = np.concatenate([selected_training_data, retrain_test_data])
            model_retrained = model_train(selected_training_data, look_back)

    print(f"Total retrains (probes): {probe_count}")
    return probe_count, model_retrained, entropy_scores


# ----------------------------------------------------------------------
# Load data
# ----------------------------------------------------------------------
df = pd.read_csv("datasets/updated_modified_alluser_norm_mean_normalized_allfeatures.csv")
data = df[['Score', 'GSRmean_persen_diff', 'HRmean_persen_diff', 'valence_acc_video',
           'arousal_acc_video', 'prev_window', 'P_id', 'Probe', 'video_flag']]

target_features = ['Score', 'GSRmean_persen_diff', 'HRmean_persen_diff',
                   'valence_acc_video', 'arousal_acc_video',
                   'pw_HH', 'pw_HL', 'pw_LH', 'pw_LL',
                   'probe_HH', 'probe_HL', 'probe_LH', 'probe_LL']

pw_onehot = pd.get_dummies(data['prev_window'], prefix='pw')
probe_onehot = pd.get_dummies(data['Probe'], prefix='probe')
data = pd.concat([data.drop(['prev_window', 'Probe'], axis=1), pw_onehot, probe_onehot], axis=1)

subject_ids = list(range(1, 43))
train_test_subject_ids = list(range(1, 43))

for n in range(1, 2):

    Number_of_training_videos = list(range(1, 3))
    Number_of_retraining_videos = list(range(3, 7))
    Number_of_test_videos = list(range(7, 9))

    training_dataset = pd.DataFrame()
    retraining_dataset = pd.DataFrame()
    test_dataset = pd.DataFrame()

    for s in train_test_subject_ids:
        for v in Number_of_training_videos:
            training_dataset = pd.concat([training_dataset, data[(data['P_id'] == s) & (data['video_flag'] == v)]])

    for s in subject_ids:
        for v in Number_of_retraining_videos:
            retraining_dataset = pd.concat([retraining_dataset, data[(data['P_id'] == s) & (data['video_flag'] == v)]])
        for v in Number_of_test_videos:
            test_dataset = pd.concat([test_dataset, data[(data['P_id'] == s) & (data['video_flag'] == v)]])

    print('Length of training set =', len(training_dataset))
    print('Length of re-training set =', len(retraining_dataset))
    print('Length of test set =', len(test_dataset))

    # ENTROPY thresholds (normalized to [0, 1]; lower = stricter, more probing). Tune, e.g. [0.3, 0.5, 0.7].
    threshold = [0.30]
    look_backs = [3]

    for look_back in look_backs:
        for T in threshold:

            Accuracy, F1_score, TPR, FPR, total_Probe, total_test_probe = [], [], [], [], [], []
            AUC = []
            F1_score_formula, F1_score_total, F1_score_mean, F1_score_nonzero_mean = [], [], [], []

            # Seed training
            training_data = training_dataset[target_features].values
            lstm_model = model_train(training_data, look_back)

            entropy_dict = {}
            for s in subject_ids:
                model_copy = clone_model(lstm_model)
                model_copy.build(input_shape=lstm_model.input_shape)
                model_copy.set_weights(lstm_model.get_weights())
                model_copy.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

                for v in Number_of_retraining_videos:
                    selected_retrain_user = retraining_dataset[
                        (retraining_dataset['P_id'] == s) & (retraining_dataset['video_flag'] == v)]

                    retraining_user_data = selected_retrain_user[target_features].values
                    print(f"Retrain start: {s}-->{v}")

                    probe_count, updated_model_copy, entropies = evaluate_and_retrain(
                        model_copy, retraining_user_data, T, training_data, look_back)
                    model_copy = updated_model_copy

                    with open(f"temp3/{Number_of_retraining_videos}_{T}_userwise_probe.csv", 'a', newline='') as csvfile:
                        csv.writer(csvfile).writerow([s, v, probe_count])

                    total_Probe.append(probe_count)
                    entropy_dict[f"Sub{s}_Vid{v}"] = entropies

                df_entropy = pd.DataFrame(dict([(k, pd.Series(vv)) for k, vv in entropy_dict.items()]))
                df_entropy.to_csv(f"temp3/{Number_of_retraining_videos}_{T}_all_entropies.csv", index=False)

                # ---------------- Evaluate the model ----------------
                user_Accuracy, user_TPR, user_FPR = [], [], []
                user_AUC = []
                user_F1_score_formula, user_F1_score_total, user_F1_score_mean, userwise_test_probe = [], [], [], []

                for v in Number_of_test_videos:
                    test_probe_count = 0
                    selected_test_user = test_dataset[(test_dataset['P_id'] == s) & (test_dataset['video_flag'] == v)]
                    test_data = selected_test_user[target_features].values.copy()

                    testX, testY = create_dataset(test_data, look_back)
                    testX = np.array(testX).astype(np.float32)
                    test_labels_actual = testY
                    pred_labels = []
                    pred_probs = []

                    for i in range(len(testX)):
                        input_seq = np.expand_dims(testX[i], axis=0)
                        y_pred = updated_model_copy.predict(input_seq, verbose=0)
                        entropy = entropy_score(y_pred)
                        pred_class = int(np.argmax(y_pred))
                        pred_labels.append(pred_class)
                        pred_probs.append(y_pred[0])

                        true_class = int(np.argmax(testY[i]))
                        print(f"[Video {v}] Step {i}: Pred={pred_class}, True={true_class}, Entropy={entropy:.4f}")

                        if not should_probe(y_pred, T):
                            print("→ Entropy low enough (confident).")
                            one_hot = np.zeros(4, dtype=bool)
                            one_hot[pred_class] = True
                            if (i + 1) < len(test_data):
                                print(f"Updating label at row {i+1} from {test_data[i+1, 5:9]}")
                                test_data[i + 1, 5:9] = one_hot
                                print(f"Updated label at row {i+1} to {test_data[i+1, 5:9]}")
                        else:
                            print("→ Entropy above threshold. Probing triggered.")
                            test_probe_count += 1

                    # ---------------- Metrics ----------------
                    test_label = np.argmax(np.array(test_labels_actual), axis=1)
                    y_predict = np.array(pred_labels)

                    f1_macro_formula = f1_score(test_label, y_predict, average='macro')
                    auc = safe_auc(test_label, np.array(pred_probs))
                    print(f"[Video {v}] Macro OvR AUC: {auc:.4f}")

                    tp = fp = fn = tn = 0
                    f1_list = []
                    for class_label in range(4):
                        tp1 = np.sum((y_predict == class_label) & (test_label == class_label))
                        fp1 = np.sum((y_predict == class_label) & (test_label != class_label))
                        fn1 = np.sum((y_predict != class_label) & (test_label == class_label))
                        tn1 = np.sum((y_predict != class_label) & (test_label != class_label))

                        tp += tp1; fp += fp1; fn += fn1; tn += tn1

                        fpr1 = float(fp1 / (fp1 + tn1)) if (fp1 + tn1) != 0 else 0.0
                        tpr1 = float(tp1 / (tp1 + fn1)) if (tp1 + fn1) != 0 else 0.0
                        accuracy1 = float((tp1 + tn1) / (tp1 + tn1 + fp1 + fn1))

                        precision = tp1 / (tp1 + fp1) if (tp1 + fp1) != 0 else 0.0
                        recall = tp1 / (tp1 + fn1) if (tp1 + fn1) != 0 else 0.0
                        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) != 0 else 0.0
                        f1_list.append(f1)

                        with open(f"temp3/test/{Number_of_retraining_videos}_{T}_test_classwise_result.csv", 'a', newline='') as csvfile:
                            csv.writer(csvfile).writerow([s, v, class_label, accuracy1, f1, tpr1, fpr1])

                    with open(f"temp3/test/{Number_of_retraining_videos}_{T}_userwise_test_probe.csv", 'a', newline='') as csvfile:
                        csv.writer(csvfile).writerow([s, v, test_probe_count])

                    total_test_probe.append(test_probe_count)

                    fpr = float(fp / (fp + tn)) if (fp + tn) != 0 else 0.0
                    tpr = float(tp / (tp + fn)) if (tp + fn) != 0 else 0.0
                    accuracy = float((tp + tn) / (tp + tn + fp + fn))

                    Accuracy.append(accuracy)
                    AUC.append(auc)
                    FPR.append(fpr)
                    TPR.append(tpr)

                    precision_1 = tp / (tp + fp) if (tp + fp) != 0 else 0.0
                    recall_1 = tp / (tp + fn) if (tp + fn) != 0 else 0.0
                    f1_total = (2 * precision_1 * recall_1 / (precision_1 + recall_1)
                                if (precision_1 + recall_1) != 0 else 0.0)

                    cm = confusion_matrix(test_label, y_predict, labels=[0, 1, 2, 3])
                    print(f"Confusion Matrix:\n{cm}")

                    y_true_cm, y_pred_cm = [], []
                    for a in range(4):
                        for b in range(4):
                            y_true_cm.extend([a] * cm[a][b])
                            y_pred_cm.extend([b] * cm[a][b])

                    f1_per_class = f1_score(y_true_cm, y_pred_cm, average=None, labels=np.unique(y_true_cm))
                    f1_macro_mean = np.mean(f1_per_class)

                    F1_score_formula.append(f1_macro_formula)
                    F1_score_total.append(f1_total)
                    F1_score_mean.append(f1_macro_mean)

                    with open(f"temp3/test/{Number_of_retraining_videos}_{T}_test_userAndvideowise_result.csv", 'a', newline='') as csvfile:
                        row = [s, v, accuracy, f1_macro_formula, f1_total, f1_macro_mean, tpr, fpr, auc] + list(f1_per_class)
                        csv.writer(csvfile).writerow(row)

                    user_Accuracy.append(accuracy)
                    user_AUC.append(auc)
                    user_FPR.append(fpr)
                    user_TPR.append(tpr)
                    user_F1_score_formula.append(f1_macro_formula)
                    user_F1_score_total.append(f1_total)
                    user_F1_score_mean.append(f1_macro_mean)
                    userwise_test_probe.append(test_probe_count)

                userwise_mean_Accuracy = round(statistics.mean(user_Accuracy), 4)
                userwise_mean_F1_score_mean = round(statistics.mean(user_F1_score_mean), 4)
                userwise_mean_TPR = round(statistics.mean(user_TPR), 4)
                userwise_mean_FPR = round(statistics.mean(user_FPR), 4)
                userwise_mean_AUC = round(float(np.nanmean(user_AUC)), 4) if not np.all(np.isnan(user_AUC)) else float('nan')
                userwise_total = sum(userwise_test_probe)
                user_probing_rate = float(userwise_total / len(Number_of_test_videos))

                with open(f"temp3/test/{Number_of_retraining_videos}_{T}_test_userwise_result.csv", 'a', newline='') as csvfile:
                    writer = csv.writer(csvfile)
                    if csvfile.tell() == 0:
                        writer.writerow(["User_ID", "Total_Probes", "Probing_Rate", "Mean_Accuracy",
                                         "Mean_F1_Score", "Mean_TPR", "Mean_FPR", "Mean_AUC"])
                    writer.writerow([s, userwise_total, user_probing_rate, userwise_mean_Accuracy,
                                     userwise_mean_F1_score_mean, userwise_mean_TPR, userwise_mean_FPR,
                                     userwise_mean_AUC])

            # ---------------- Final aggregate metrics ----------------
            Total_Accuracy = round(statistics.mean(Accuracy), 4)
            Std_Accuracy = round(statistics.stdev(Accuracy), 4)

            Total_F1_scores_formula = round(statistics.mean(F1_score_formula), 4)
            Std_F1_scores_formula = round(statistics.stdev(F1_score_formula), 4)

            Total_F1_scores_total = round(statistics.mean(F1_score_total), 4)
            Std_F1_scores_total = round(statistics.stdev(F1_score_total), 4)

            Total_F1_scores_mean = round(statistics.mean(F1_score_mean), 4)
            Std_F1_scores_mean = round(statistics.stdev(F1_score_mean), 4)

            Total_TPR = round(statistics.mean(TPR), 4)
            Std_TPR = round(statistics.stdev(TPR), 4)

            Total_FPR = round(statistics.mean(FPR), 4)
            Std_FPR = round(statistics.stdev(FPR), 4)

            # AUC (NaN entries = videos where AUC was undefined; ignored in the aggregate)
            if not np.all(np.isnan(AUC)):
                Total_AUC = round(float(np.nanmean(AUC)), 4)
                Std_AUC = round(float(np.nanstd(AUC, ddof=1)), 4)
            else:
                Total_AUC, Std_AUC = float('nan'), float('nan')

            total = sum(total_Probe)
            test_probe_count_total = sum(total_test_probe)

            Probing_rate = float(total / (len(subject_ids) * len(Number_of_retraining_videos)))
            test_Probing_rate = float(test_probe_count_total / (len(subject_ids) * len(Number_of_test_videos)))

            print(f"Total Probe Count (Train): {total}")
            print(f"Total Probe Count (Test): {test_probe_count_total}")
            print(f"Probing Rate (Train): {Probing_rate:.4f}")
            print(f"Probing Rate (Test): {test_Probing_rate:.4f}")

            LR = float(Total_TPR / Total_FPR) if Total_FPR != 0 else float("inf")

            csv_path = "temp3/test/all_result_entropy.csv"
            write_header = not os.path.exists(csv_path) or os.path.getsize(csv_path) == 0

            print(f"done n=:{n}, Entropy threshold:{T}")
            with open(csv_path, 'a', newline='') as csvfile:
                writer = csv.writer(csvfile)
                if write_header:
                    writer.writerow([
                        'Number_of_training_videos', 'Entropy_Threshold', 'look_back', 'Total_Probe', 'Probing_rate',
                        'Test_Probe', 'Test_Probing_rate', 'Total_Accuracy',
                        'Total_F1_scores_formula', 'Total_F1_scores_total', 'Total_F1_scores_mean',
                        'Total_TPR', 'Total_FPR', 'Total_AUC', 'LR+',
                        'Std_Accuracy', 'Std_F1_scores_formula', 'Std_F1_scores_total', 'Std_F1_scores_mean',
                        'std_TPR', 'std_FPR', 'Std_AUC'
                    ])
                writer.writerow([
                    len(Number_of_training_videos), T, look_back, total, Probing_rate,
                    test_probe_count_total, test_Probing_rate, Total_Accuracy,
                    Total_F1_scores_formula, Total_F1_scores_total, Total_F1_scores_mean,
                    Total_TPR, Total_FPR, Total_AUC, LR,
                    Std_Accuracy, Std_F1_scores_formula, Std_F1_scores_total, Std_F1_scores_mean,
                    Std_TPR, Std_FPR, Std_AUC
                ])