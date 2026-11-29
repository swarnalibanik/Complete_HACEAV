import os
import pandas as pd
import numpy as np
import copy
import csv
import statistics
from sklearn.ensemble import RandomForestClassifier
# import tensorflow as tf
# from tensorflow.keras.models import Sequential
# from tensorflow.keras.layers import LSTM, Dense, Dropout, PReLU
# from tensorflow.keras.utils import to_categorical
from keras.models import clone_model
from keras.models import Sequential
from keras.layers import LSTM, Dense, Dropout, PReLU
from keras.utils import to_categorical
from sklearn.metrics import accuracy_score, f1_score
# from tensorflow.keras.layers import LSTM
# from statsmodels.tsa.stattools import adfuller
# from tensorflow.keras import losses
# from tensorflow.keras.layers import Layer
# from tensorflow.keras import backend as K
# from tensorflow.keras.callbacks import Callback
from sklearn.metrics import confusion_matrix
from tensorflow.keras.models import Sequential, Model
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.decomposition import PCA
from mpl_toolkits.mplot3d import Axes3D
import matplotlib.pyplot as plt
import random
from sklearn.base import clone

def create_dataset(dataset, look_back=1):
    dataX, dataY = [], []
    for i in range(len(dataset) - look_back + 1):
        a = dataset[i:(i + look_back), 0:9]
        dataX.append(a)
        label_vector = dataset[i + look_back - 1, 9:13]
        dataY.append(label_vector)
    return np.array(dataX), np.array(dataY)


# Model Retraining
def evaluate_and_retrain(model_retrained, user_data, user_labels, T, training_data, training_labels):

    probe_count = 0
    threshold = T

    for i, (sample_data, sample_label) in enumerate(zip(user_data, user_labels)):
        # Predict probability
        y_preds = model_retrained.predict_proba([sample_data])
        max_confidence = y_preds.max()

        # Get predicted class or mark as probe
        if max_confidence >= threshold:
            pred = int(np.argmax(y_preds, axis=1))
        else:
            pred = None

        # If below threshold, probe and retrain
        if max_confidence < threshold:
            probe_count += 1
            X_train = np.vstack([training_data.values, sample_data])
            y_train = np.concatenate([training_labels, [sample_label]])
            model_retrained.fit(X_train, y_train)

        # Update next row's prev_window one-hot encoding
        if pred is not None and i + 1 < len(user_data):
            one_hot = np.zeros(4, dtype=bool)
            one_hot[pred] = True

            print("Previous prev_window (one-hot):", user_data[i + 1, 5:9])
            user_data[i + 1, 5:9] = one_hot
            print("Updated prev_window (one-hot):", user_data[i + 1, 5:9])

    return model_retrained, probe_count



# Load data
df = pd.read_csv("datasets/updated_modified_alluser_norm_mean_normalized_allfeatures.csv")
data = df[['Score','GSRmean_persen_diff','HRmean_persen_diff','valence_acc_video',
           'arousal_acc_video','prev_window','P_id','Probe','video_flag']]

# data['prev_window'] = pd.Categorical(data['prev_window']).codes
target_features = ['Score', 'GSRmean_persen_diff', 'HRmean_persen_diff',
                   'valence_acc_video', 'arousal_acc_video',
                   'pw_HH', 'pw_HL', 'pw_LH', 'pw_LL']
label_columns = ['probe_HH', 'probe_HL', 'probe_LH', 'probe_LL']


pw_onehot = pd.get_dummies(data['prev_window'], prefix='pw')
probe_onehot = pd.get_dummies(data['Probe'], prefix='probe')
data = pd.concat([data.drop(['prev_window', 'Probe'], axis=1), pw_onehot, probe_onehot], axis=1)


# data['prev_window'] = pd.Categorical(data['prev_window']).codes
# data['Probe'] = pd.Categorical(data['Probe']).codes
subject_ids = list(range(1, 43))
train_test_subject_ids = list(range(1, 43))

model = RandomForestClassifier()
# model = XGBClassifier(objective='multi:softprob', num_class=4, eval_metric='mlogloss')



for i in range(1,2):

    # Number_of_training_videos = list(range(1,i+1))
    # Number_of_retraining_videos = list(range(i+1, 7))
    # Number_of_test_videos = list(range(7,9))

    Number_of_training_videos = list(range(1,3))
    Number_of_retraining_videos = list(range(3,7))
    Number_of_test_videos = list(range(7,9))


    training_dataset = pd.DataFrame()
    retraining_dataset = pd.DataFrame()
    test_dataset = pd.DataFrame()

    for s in train_test_subject_ids:

        for v in Number_of_training_videos:
           training_dataset = pd.concat([training_dataset,data[(data['P_id'] == s) & (data['video_flag'] == v)]])

    for s in subject_ids:
        for v in Number_of_retraining_videos:
                retraining_dataset = pd.concat([retraining_dataset, data[(data['P_id'] == s) & (data['video_flag'] == v)]])

        for v in Number_of_test_videos:
                test_dataset = pd.concat([test_dataset,data[(data['P_id'] == s) & (data['video_flag'] == v)]])


    print('Length of training set =', len(training_dataset))
    print('Length of re-training set =', len(retraining_dataset))
    print('Length of test set =', len(test_dataset))

    threshold = [0.80]
    look_backs = [3]

    for look_back in look_backs:
        for T in threshold:

            # Seed sample for training
            Accuracy, F1_score, TPR, FPR, total_Probe,total_test_probe = [], [], [], [], [], []
            F1_score_formula , F1_score_total, F1_score_mean, F1_score_nonzero_mean = [], [], [], []

            training_labels = training_dataset[label_columns].values
            training_labels = np.argmax(training_labels, axis=1)
            training_data = training_dataset[target_features]

            model = RandomForestClassifier(n_estimators=100, random_state=42)
            # model = XGBClassifier(objective='multi:softprob', num_class=4, eval_metric='mlogloss')

            model.fit(training_data, training_labels)


            # Model Retraining
            confidence_dict = {}
            test_confidence_dict = {}
            total_Probe = []

            for s in subject_ids:
                # Initialize or clone the RandomForest model
                model_copy = clone(RandomForestClassifier(n_estimators=100, random_state=42))

                # First train on initial training data (if needed)
                model_copy.fit(training_data.values, training_labels)

                for v in Number_of_retraining_videos:
                    selected_retrain_user = retraining_dataset[(retraining_dataset['P_id'] == s) & (retraining_dataset['video_flag'] == v)]

                    retraining_user_data = selected_retrain_user[target_features].values
                    retraining_user_labels = selected_retrain_user[label_columns].values
                    retraining_user_labels = np.argmax(retraining_user_labels, axis=1)  # convert one-hot to integer labels

                    print("Retrain start")

                    # Perform evaluation and conditional retraining
                    updated_model_copy, probe_count = evaluate_and_retrain(
                        model_retrained=model_copy,
                        user_data=retraining_user_data,
                        user_labels=retraining_user_labels,
                        T=T,
                        training_data=training_data,
                        training_labels=training_labels
                    )
                    model_copy = updated_model_copy

                    with open(f"ml/{T}_userwise_probe.csv", 'a', newline='') as csvfile:
                        writer = csv.writer(csvfile)
                        writer.writerow([s, v, probe_count])

                    total_Probe.append(probe_count)

                    # Store confidence dictionary (optional — update evaluate_and_retrain if needed)
                    key = f"Sub{s}_Vid{v}"
                    confidence_dict[key] = [probe_count]  # Or actual confidences if you collect them

                # After loop: convert dict to DataFrame
                df_conf = pd.DataFrame(dict([(k, pd.Series(v)) for k, v in confidence_dict.items()]))
                df_conf.to_csv(f"ml/{T}_all_confidences.csv", index=False)


                #Evaluate the moidel
                test_probe_count = 0
                user_Accuracy ,user_TPR ,user_FPR,user_F1_score_formula, user_F1_score_total, user_F1_score_mean, userwise_test_probe = [], [], [], [], [], [], []

                for v in Number_of_test_videos:
                    selected_test_user = test_dataset[(test_dataset['P_id'] == s) & (test_dataset['video_flag'] == v)]
                    test_data = selected_test_user[target_features].values.copy()

                    test_labels_actual = selected_test_user[label_columns].values
                    test_labels_actual = np.argmax(test_labels_actual, axis=1)

                    pred_labels = []

                    for i in range(len(test_data)):
                        sample = test_data[i]

                        y_pred = updated_model_copy.predict_proba([sample])
                        max_conf = np.max(y_pred)
                        pred_class = np.argmax(y_pred)

                        pred_labels.append(pred_class)
                        true_class = test_labels_actual[i]

                        print(f"[Video {v}] Step {i}: Pred={pred_class}, True={true_class}, Conf={max_conf:.4f}")

                        if max_conf >= threshold:
                            print("→ Confidence sufficient.")
                            one_hot = np.zeros(4, dtype=bool)
                            one_hot[pred_class] = True

                            if (i + 1) < len(test_data):
                                print(f"Updating label at row {i+1} from {test_data[i+1, 5:9]}")
                                test_data[i + 1, 5:9] = one_hot
                                print(f"Updated label at row {i+1} to {test_data[i+1, 5:9]}")
                        else:
                            print("→ Confidence below threshold. Probing triggered.")
                            test_probe_count += 1

                    # --- METRICS CALCULATION --- #
                    test_label = test_labels_actual
                    y_predict = np.array(pred_labels)

                    f1_macro_formula = f1_score(test_label, y_predict, average='macro')
                    formula_accuracy = accuracy_score(test_label, y_predict)

                    tp = fp = fn = tn = 0
                    f1_list =[]
                    for class_label in range(4):
                        tp1 = np.sum((y_predict == class_label) & (test_label == class_label))
                        fp1 = np.sum((y_predict == class_label) & (test_label != class_label))
                        fn1 = np.sum((y_predict != class_label) & (test_label == class_label))
                        tn1 = np.sum((y_predict != class_label) & (test_label != class_label))

                        tp += tp1
                        fp += fp1
                        fn += fn1
                        tn += tn1

                        fpr1 = float(fp1 / (fp1 + tn1)) if (fp1 + tn1) != 0 else 0.0
                        tpr1 = float(tp1 / (tp1 + fn1)) if (tp1 + fn1) != 0 else 0.0
                        accuracy1 = float((tp1 + tn1) / (tp1 + tn1 + fp1 + fn1))

                        precision = tp1 / (tp1 + fp1) if (tp1 + fp1) != 0 else 0.0
                        recall = tp1 / (tp1 + fn1) if (tp1 + fn1) != 0 else 0.0
                        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) != 0 else 0.0
                        f1_list.append(f1)

                        with open(f"ml/test/{T}_test_classwise_result.csv", 'a', newline='') as csvfile:
                            writer = csv.writer(csvfile)
                            writer.writerow([s, v, class_label, accuracy1, f1, tpr1, fpr1])


                    with open(f"ml/test/{T}_userwise_test_probe.csv", 'a', newline='') as csvfile:
                        writer = csv.writer(csvfile)
                        writer.writerow([s, v, test_probe_count])

                    total_test_probe.append(test_probe_count)

                    fpr = float(fp / (fp + tn)) if (fp + tn) != 0 else 0.0
                    tpr = float(tp / (tp + fn)) if (tp + fn) != 0 else 0.0
                    accuracy = float((tp + tn) / (tp + tn + fp + fn))


                    Accuracy.append(accuracy)
                    FPR.append(fpr)
                    TPR.append(tpr)

                    precision_1 = tp / (tp + fp) if (tp + fp) != 0 else 0.0
                    recall_1 = tp / (tp + fn) if (tp + fn) != 0 else 0.0
                    f1_total = 2 * precision_1 * recall_1 / (precision_1 + recall_1) if (precision_1 + recall_1) != 0 else 0.0
                    correctf1 = np.mean(f1_list)

                    cm = confusion_matrix(test_label, y_predict, labels=[0, 1, 2, 3])
                    print(f"Confusion Matrix:\n{cm}")

                    y_true, y_pred = [], []
                    for i in range(4):
                        for j in range(4):
                            y_true.extend([i] * cm[i][j])
                            y_pred.extend([j] * cm[i][j])

                    f1_per_class = f1_score(y_true, y_pred, average=None, labels=np.unique(y_true))
                    f1_macro_mean = np.mean(f1_per_class)
                    nonzero_f1 = [score for score in f1_per_class if score > 0]
                    f1_macro_nonzero_mean = np.mean(nonzero_f1)

                    F1_score_formula.append(f1_macro_formula)
                    F1_score_total.append(f1_total)
                    F1_score_mean.append(f1_macro_mean)
                    F1_score_nonzero_mean.append(f1_macro_nonzero_mean)

                    with open(f"ml/test/{T}_test_userAndvideowise_result.csv", 'a', newline='') as csvfile:
                        writer = csv.writer(csvfile)
                        row = [s, v,  accuracy, f1_macro_formula, f1_total, f1_macro_mean, tpr, fpr] + list(f1_per_class)
                        writer.writerow(row)

                    user_Accuracy.append(accuracy)
                    user_FPR.append(fpr)
                    user_TPR.append(tpr)
                    user_F1_score_formula.append(f1_macro_formula)
                    user_F1_score_total.append(f1_total)
                    user_F1_score_mean.append(f1_macro_mean)
                    userwise_test_probe.append(test_probe_count)

                userwise_mean_Accuracy = round(statistics.mean(user_Accuracy), 4)
                userwise_mean_F1_scores_formula = round(statistics.mean(user_F1_score_formula), 4)
                userwise_mean_F1_score_total = round(statistics.mean(user_F1_score_total), 4)
                userwise_mean_F1_score_mean = round(statistics.mean(user_F1_score_mean), 4)
                userwise_mean_TPR = round(statistics.mean(user_TPR), 4)
                userwise_mean_FPR = round(statistics.mean(user_FPR), 4)
                userwise_total = sum(userwise_test_probe)
                Probing_rate = float(userwise_total / (len(Number_of_test_videos)))

                with open(f"ml/test/{T}_test_userwise_result.csv", 'a', newline='') as csvfile:
                    writer = csv.writer(csvfile)

                    # Write the header only once if the file is empty
                    if csvfile.tell() == 0:
                        header = [
                            "User_ID",  "Total_Probes", "Probing_Rate", "Mean_Accuracy",  "Mean_F1_Score",  "Mean_TPR", "Mean_FPR" ]
                        writer.writerow(header)

                    row = [ s,  userwise_total,  Probing_rate, userwise_mean_Accuracy, userwise_mean_F1_score_mean,
                       userwise_mean_TPR, userwise_mean_FPR]
                    writer.writerow(row)


            # --- FINAL AGGREGATE METRICS ---

            Total_Accuracy = round(statistics.mean(Accuracy), 4)
            Std_Accuracy = round(statistics.stdev(Accuracy), 4)

            Total_F1_scores_formula = round(statistics.mean(F1_score_formula), 4)
            Std_F1_scores_formula = round(statistics.stdev(F1_score_formula), 4)

            Total_F1_scores_total = round(statistics.mean(F1_score_total), 4)
            Std_F1_scores_total = round(statistics.stdev(F1_score_total), 4)

            Total_F1_scores_mean = round(statistics.mean(F1_score_mean), 4)
            Std_F1_scores_mean = round(statistics.stdev(F1_score_mean), 4)

            Total_F1_scores_nonzero_mean = round(statistics.mean(F1_score_nonzero_mean), 4)
            # Std_F1_scores_nonzero_mean = round(statistics.stdev(F1_score_nonzero_mean), 4)

            if isinstance(F1_score_nonzero_mean, list) and len(F1_score_nonzero_mean) > 1:
                Std_F1_scores_nonzero_mean = round(statistics.stdev(F1_score_nonzero_mean), 4)
            else:
                Std_F1_scores_nonzero_mean = 0.0


            Total_TPR = round(statistics.mean(TPR), 4)
            Std_TPR = round(statistics.stdev(TPR), 4)

            Total_FPR = round(statistics.mean(FPR), 4)
            Std_FPR = round(statistics.stdev(FPR), 4)

            # Probing counts
            total = sum(total_Probe)
            test_probe_count_total = sum(total_test_probe)

            Probing_rate = float(total / (len(subject_ids) * len(Number_of_retraining_videos)))
            test_Probing_rate = float(test_probe_count_total / (len(subject_ids) * len(Number_of_test_videos)))

            print(f"Total Probe Count (Train): {total}")
            print(f"Total Probe Count (Test): {test_probe_count_total}")
            print(f"Probing Rate (Train): {Probing_rate:.4f}")
            print(f"Probing Rate (Test): {test_Probing_rate:.4f}")

            LR = float(Total_TPR / Total_FPR) if Total_FPR != 0 else float("inf")

            csv_path = 'ml/test/all_result.csv'
            write_header = not os.path.exists(csv_path) or os.path.getsize(csv_path) == 0

            with open(csv_path, 'a', newline='') as csvfile:
                writer = csv.writer(csvfile)
                if write_header:
                    writer.writerow([
                        'Threshold', 'Total_Probe', 'Probing_rate',
                        'Test_Probe', 'Test_Probing_rate',
                        'Total_Accuracy',
                        'Total_F1_scores_formula', 'Total_F1_scores_total',
                        'Total_F1_scores_mean',
                        'Total_F1_scores_nonzero_mean',
                        'Total_TPR', 'Total_FPR', 'LR+',
                        'Std_Accuracy',
                        'Std_F1_scores_formula', 'Std_F1_scores_total',
                        'Std_F1_scores_mean',
                        'Std_F1_scores_nonzero_mean',
                        'std_TPR', 'std_FPR'
                    ])
                writer.writerow([
                    T, total, Probing_rate,
                    test_probe_count_total, test_Probing_rate,
                    Total_Accuracy,
                    Total_F1_scores_formula,
                    Total_F1_scores_total,
                    Total_F1_scores_mean,
                    Total_F1_scores_nonzero_mean,
                    Total_TPR, Total_FPR, LR,
                    Std_Accuracy,
                    Std_F1_scores_formula, Std_F1_scores_total,
                    Std_F1_scores_mean,
                    Std_F1_scores_nonzero_mean,
                    Std_TPR, Std_FPR
                ])

