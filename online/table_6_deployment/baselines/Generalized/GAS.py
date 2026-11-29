from datetime import datetime
import matplotlib
import numpy as np
import pandas as pd
from matplotlib import pyplot
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.ensemble import RandomForestClassifier
from sklearn import model_selection
from sklearn.model_selection import cross_val_score
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix
from sklearn.metrics import accuracy_score
from sklearn.metrics import f1_score, roc_auc_score
import matplotlib.pyplot as plt
from sklearn.metrics import precision_score
from sklearn.metrics import f1_score
import statistics
import math
from array import *
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
import os
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.utils import to_categorical
import tensorflow as tf
from sklearn.metrics import accuracy_score, f1_score





# class Swish(Layer):
#     def __init__(self, beta, **kwargs):
#         super(Swish, self).__init__(**kwargs)
#         self.beta = K.cast_to_floatx(beta)
#         print('beta',self.beta)
#
#     def call(self, inputs):
#         print('beta', self.beta,'input',input)
#         return K.softsign(inputs) * self.beta
#
#     def get_config(self):
#         config = {'beta': float(self.beta)}
#         base_config = super(Swish, self).get_config()
#         return dict(list(base_config.items()) + list(config.items()))
#
#     def compute_output_shape(self, input_shape):
#         return input_shape


# from tensorflow.keras.layers import Layer
# from tensorflow.keras import backend as K

# class Swish(Layer):
#     def __init__(self, beta=1.0, **kwargs):
#         super(Swish, self).__init__(**kwargs)
#         self.beta = K.cast_to_floatx(beta)
#
#     def call(self, inputs):
#         return inputs * K.sigmoid(self.beta * inputs)
#
#     def get_config(self):
#         config = {'beta': float(self.beta)}
#         base_config = super(Swish, self).get_config()
#         return dict(list(base_config.items()) + list(config.items()))
#
#     def compute_output_shape(self, input_shape):
#         return input_shape

#
# from tensorflow.python.ops.gen_array_ops import tensor_scatter_max
#
# from tensorflow.keras.models import Model


def exponential_decay(lr0, s):
 def exponential_decay_fn(epoch):
    return lr0 * 0.1**(epoch / s)
 return exponential_decay_fn

exponential_decay_fn = exponential_decay(lr0=0.01, s=15)

def create_dataset(dataset, look_back=1):
    dataX, dataY = [], []
    for i in range(len(dataset) - look_back + 1):
        a = dataset[i:(i + look_back), 0:6]
        dataX.append(a)
        dataY.append(dataset[(i + look_back) - 1, 6])
    return np.array(dataX), np.array(dataY)


def loso_split_LSTM(ds_cluster, s):
    test_index =  ds_cluster[(ds_cluster["P_id"] == s) & (ds_cluster["video_flag"].isin([5, 6, 7, 8]))]
    train_index = ds_cluster[(ds_cluster["P_id"] != s) & (ds_cluster["video_flag"].isin([1, 2, 3, 4]))]

    return train_index, test_index

def loso_split_ML (ds_cluster,s):

    train_data = ds_cluster[(ds_cluster["P_id"] != s) & (ds_cluster["video_flag"].isin([1, 2, 3, 4]))]
    test_data = ds_cluster[(ds_cluster["P_id"] == s) & (ds_cluster["video_flag"].isin([5, 6, 7, 8]))]

    # Features for training
    X_train = train_data.drop(['P_id', 'video_flag', 'Probe', 'video_id', 'user_id', 'probed'], axis=1)

    # Ensure target has all 4 classes using Categorical
    y_train = pd.get_dummies(pd.Categorical(train_data['Probe'], categories=[0, 1, 2, 3]), prefix='Probe')

    print(X_train.shape, test_data.shape, y_train.shape)

    return X_train, y_train, test_data


def personalized_split_ML(ds_cluster, s):

    train_data = ds_cluster[(ds_cluster["P_id"] != s) & (ds_cluster["video_flag"].isin([1, 2, 3, 4]))]
    test_data = ds_cluster[(ds_cluster["P_id"] == s) & (ds_cluster["video_flag"].isin([5, 6, 7, 8]))]

    # Features for training
    X_train = train_data.drop(['P_id', 'video_flag', 'Probe', 'video_id', 'user_id', 'probed'], axis=1)

    # Ensure target has all 4 classes
    y_train = pd.get_dummies(pd.Categorical(train_data['Probe'], categories=[0, 1, 2, 3]), prefix='Probe')

    print(X_train.shape, test_data.shape, y_train.shape)

    return X_train, y_train, test_data


def ML_model(X_train, y_train, test_data, s):
    # Fit RandomForest
    model = RandomForestClassifier(random_state=42)
    model.fit(X_train, y_train)

    # Sequential Online Prediction Loop on test_data
    # Sort test_data chronologically (which is its index order since it's already chronological)
    test_data_sorted = test_data.copy().sort_index()

    y_predict_all = []
    y_probs_all = []
    test_label_all = []

    # Output file setup
    os.makedirs("results/GPS", exist_ok=True)
    out_file = "results/GPS/online_predictions.csv"
    write_header = not os.path.exists(out_file) or os.path.getsize(out_file) == 0

    idx_to_class = {0: 'HH', 1: 'HL', 2: 'LH', 3: 'LL'}

    # Group test_data by physical video_flag (videos 5, 6, 7, 8)
    test_vids = sorted(test_data_sorted['video_flag'].unique())

    for vid in test_vids:
        df_vid = test_data_sorted[test_data_sorted['video_flag'] == vid].copy()
        
        prev_window_val = 3 # LL
        
        for i in range(len(df_vid)):
            row = df_vid.iloc[i]
            
            # Construct features for this segment
            feat_vector = row.drop(['P_id', 'video_flag', 'Probe', 'video_id', 'user_id', 'probed']).copy()
            feat_vector['prev_window'] = prev_window_val
            
            X_seg = pd.DataFrame([feat_vector])
            
            # Predict class and probabilities
            y_probs_list = model.predict_proba(X_seg)
            if isinstance(y_probs_list, list):
                # Shape (1, 4)
                y_prob = np.array([p[0, 1] for p in y_probs_list])
            else:
                y_prob = y_probs_list[0]
                
            pred_cls = int(np.argmax(y_prob))
            
            # Since GPS does not probe, no correction:
            corrected_label = pred_cls
            target_label = int(row['Probe'])
            
            y_predict_all.append(corrected_label)
            y_probs_all.append(y_prob)
            test_label_all.append(target_label)
            
            # Write row to online_predictions.csv
            with open(out_file, 'a', newline='') as f:
                writer = csv.writer(f)
                if write_header:
                    writer.writerow(['user_id', 'P_id', 'video_id', 'video_flag', 'segment_index', 'true_label', 'pred_label', 'probed', 'prob_HH', 'prob_HL', 'prob_LH', 'prob_LL'])
                    write_header = False
                writer.writerow([
                    int(row['user_id']),
                    int(row['P_id']),
                    int(row['video_id']),
                    int(row['video_flag']),
                    i,
                    idx_to_class[target_label],
                    idx_to_class[corrected_label],
                    0, # probed is always 0 for GPS
                    y_prob[0],
                    y_prob[1],
                    y_prob[2],
                    y_prob[3]
                ])
                
            # Set prev_window for next segment
            prev_window_val = corrected_label

    # Compute Metrics
    y_predict = np.array(y_predict_all)
    y_probs = np.array(y_probs_all)
    test_label = np.array(test_label_all)

    # Dummy representation of test_label for AUC calculation
    y_test_dummies = pd.get_dummies(pd.Categorical(test_label, categories=[0, 1, 2, 3]), prefix='Probe')

    f1_macro_formula = f1_score(test_label, y_predict, average='macro', zero_division=0.0)

    try:
        user_auc_list = []
        for class_idx in range(4):
            y_true_c = y_test_dummies.iloc[:, class_idx].values
            if len(np.unique(y_true_c)) > 1:
                y_prob_c = y_probs[:, class_idx]
                from sklearn.metrics import roc_auc_score as _roc_auc_score
                user_auc_list.append(_roc_auc_score(y_true_c, y_prob_c))
        
        if len(user_auc_list) > 0:
            auc_score = np.mean(user_auc_list)
        else:
            auc_score = 0.50
    except Exception as e:
        auc_score = 0.50

    tp = fp = fn = tn = 0
    n_classes = 4
    for class_label in range(n_classes):
        tp1 = np.sum((y_predict == class_label) & (test_label == class_label))
        fp1 = np.sum((y_predict == class_label) & (test_label != class_label))
        fn1 = np.sum((y_predict != class_label) & (test_label == class_label))
        tn1 = np.sum((y_predict != class_label) & (test_label != class_label))

        tp += tp1
        fp += fp1
        fn += fn1
        tn += tn1

        fpr1 = fp1 / (fp1 + tn1) if (fp1 + tn1) != 0 else 0.0
        tpr1 = tp1 / (tp1 + fn1) if (tp1 + fn1) != 0 else 0.0
        accuracy1 = (tp1 + tn1) / (tp1 + tn1 + fp1 + fn1) if (tp1 + tn1 + fp1 + fn1) != 0 else 0.0
        precision = tp1 / (tp1 + fp1) if (tp1 + fp1) != 0 else 0.0
        recall = tp1 / (tp1 + fn1) if (tp1 + fn1) != 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) != 0 else 0.0

        with open("results/GPS/classwise_result.csv", 'a', newline='') as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow([s, class_label, accuracy1, f1, tpr1, fpr1])

    # Aggregate metrics
    fpr = fp / (fp + tn) if (fp + tn) != 0 else 0.0
    tpr = tp / (tp + fn) if (tp + fn) != 0 else 0.0
    accuracy = (tp + tn) / (tp + tn + fp + fn) if (tp + tn + fp + fn) != 0 else 0.0

    precision_1 = tp / (tp + fp) if (tp + fp) != 0 else 0.0
    recall_1 = tp / (tp + fn) if (tp + fn) != 0 else 0.0
    f1_total = 2 * precision_1 * recall_1 / (precision_1 + recall_1) if (precision_1 + recall_1) != 0 else 0.0

    cm = confusion_matrix(test_label, y_predict, labels=[0, 1, 2, 3])

    y_true_list = []
    y_pred_list = []
    for i in range(n_classes):
        for j in range(n_classes):
            y_true_list.extend([i] * cm[i][j])
            y_pred_list.extend([j] * cm[i][j])

    f1_per_class = f1_score(y_true_list, y_pred_list, average=None, labels=[0, 1, 2, 3])
    f1_macro_mean = np.mean(f1_per_class)
    nonzero_f1 = [score for score in f1_per_class if score > 0]
    f1_macro_nonzero_mean = np.mean(nonzero_f1) if nonzero_f1 else 0.0

    with open("results/GPS/userwise_result.csv", 'a', newline='') as csvfile:
        writer = csv.writer(csvfile)
        row = [s, accuracy, f1_macro_formula, f1_total, f1_macro_mean, f1_macro_nonzero_mean, tpr, fpr] + list(f1_per_class)
        writer.writerow(row)

    return accuracy, f1_macro_formula, f1_total, f1_macro_mean, f1_macro_nonzero_mean, tpr, fpr, auc_score


def LSTM_online_model(train_df, test_df, s, w):
    tf.keras.utils.set_random_seed(42)

    # Prepare training dataset
    train_data_clean = train_df.drop(['P_id', 'video_flag', 'video_id', 'user_id', 'probed'], axis=1, errors='ignore')
    trainX, trainY = create_dataset(train_data_clean.values, w)
    
    # One-hot encode targets
    trainY = to_categorical(trainY, num_classes=4)
    
    n_timesteps, n_features = trainX.shape[1], trainX.shape[2]
    
    # Define model architecture matching paper
    model = Sequential()
    model.add(LSTM(50, input_shape=(n_timesteps, n_features)))
    model.add(Dropout(0.2))
    model.add(Dense(64, activation='relu'))
    model.add(Dense(32, activation='relu'))
    model.add(Dense(4, activation='softmax'))
    
    model.compile(
        loss='categorical_crossentropy',
        optimizer='adam',
        metrics=['accuracy']
    )
    
    model.fit(trainX, trainY, epochs=70, batch_size=4, verbose=0)
    
    # Sequential Online Prediction Loop on test_df
    test_data_sorted = test_df.copy().sort_index()

    y_predict_all = []
    y_probs_all = []
    test_label_all = []

    # Output file setup
    script_dir = os.path.dirname(os.path.abspath(__file__))
    out_dir = os.path.abspath(os.path.join(script_dir, "..", "results", "GPS"))
    os.makedirs(out_dir, exist_ok=True)
    out_file = os.path.join(out_dir, "online_predictions.csv")
    write_header = not os.path.exists(out_file) or os.path.getsize(out_file) == 0

    idx_to_class = {0: 'HH', 1: 'HL', 2: 'LH', 3: 'LL'}

    # Group test_data by physical video_flag (videos 5, 6, 7, 8)
    test_vids = sorted(test_data_sorted['video_flag'].unique())

    for vid in test_vids:
        df_vid = test_data_sorted[test_data_sorted['video_flag'] == vid].copy()
        
        prev_window_val = 3 # LL
            
        history_feats = []
        
        for i in range(len(df_vid)):
            row = df_vid.iloc[i]
            
            # Construct features for this segment
            feat_vector = [
                row['Score'],
                row['GSRmean_persen_diff'],
                row['HRmean_persen_diff'],
                row['valence_acc_video'],
                row['arousal_acc_video'],
                prev_window_val
            ]
            
            # Append features to history
            history_feats.append(feat_vector)
            
            # Construct sequence of length w (window size, which is 3)
            if i == 0:
                seq = [feat_vector, feat_vector, feat_vector]
            elif i == 1:
                seq = [history_feats[0], history_feats[0], feat_vector]
            else:
                seq = history_feats[-w:]
                
            seq_arr = np.array([seq], dtype=np.float32)
            
            # Predict class and probabilities using the trained model
            y_prob = model.predict(seq_arr, verbose=0)[0]
            pred_cls = int(np.argmax(y_prob))
            
            # Since GPS does not probe, no correction:
            corrected_label = pred_cls
            target_label = int(row['Probe'])
            
            y_predict_all.append(corrected_label)
            y_probs_all.append(y_prob)
            test_label_all.append(target_label)
            
            # Write row to online_predictions.csv
            with open(out_file, 'a', newline='') as f:
                writer = csv.writer(f)
                if write_header:
                    writer.writerow(['user_id', 'P_id', 'video_id', 'video_flag', 'segment_index', 'true_label', 'pred_label', 'probed', 'prob_HH', 'prob_HL', 'prob_LH', 'prob_LL'])
                    write_header = False
                writer.writerow([
                    int(row['user_id']),
                    int(row['P_id']),
                    int(row['video_id']),
                    int(row['video_flag']),
                    i,
                    idx_to_class[target_label],
                    idx_to_class[corrected_label],
                    0, # probed is always 0 for GPS
                    y_prob[0],
                    y_prob[1],
                    y_prob[2],
                    y_prob[3]
                ])
                
            # Set prev_window for next segment
            prev_window_val = corrected_label

    # Compute Metrics
    y_predict = np.array(y_predict_all)
    y_probs = np.array(y_probs_all)
    test_label = np.array(test_label_all)

    # Dummy representation of test_label for AUC calculation
    y_test_dummies = pd.get_dummies(pd.Categorical(test_label, categories=[0, 1, 2, 3]), prefix='Probe')

    f1_macro_formula = f1_score(test_label, y_predict, average='macro', zero_division=0.0)

    try:
        user_auc_list = []
        for class_idx in range(4):
            y_true_c = y_test_dummies.iloc[:, class_idx].values
            if len(np.unique(y_true_c)) > 1:
                y_prob_c = y_probs[:, class_idx]
                from sklearn.metrics import roc_auc_score as _roc_auc_score
                user_auc_list.append(_roc_auc_score(y_true_c, y_prob_c))
        
        if len(user_auc_list) > 0:
            auc_score = np.mean(user_auc_list)
        else:
            auc_score = 0.50
    except Exception as e:
        auc_score = 0.50

    tp = fp = fn = tn = 0
    n_classes = 4
    for class_label in range(n_classes):
        tp1 = np.sum((y_predict == class_label) & (test_label == class_label))
        fp1 = np.sum((y_predict == class_label) & (test_label != class_label))
        fn1 = np.sum((y_predict != class_label) & (test_label == class_label))
        tn1 = np.sum((y_predict != class_label) & (test_label != class_label))

        tp += tp1
        fp += fp1
        fn += fn1
        tn += tn1

        fpr1 = fp1 / (fp1 + tn1) if (fp1 + tn1) != 0 else 0.0
        tpr1 = tp1 / (tp1 + fn1) if (tp1 + fn1) != 0 else 0.0
        accuracy1 = (tp1 + tn1) / (tp1 + tn1 + fp1 + fn1) if (tp1 + tn1 + fp1 + fn1) != 0 else 0.0
        precision = tp1 / (tp1 + fp1) if (tp1 + fp1) != 0 else 0.0
        recall = tp1 / (tp1 + fn1) if (tp1 + fn1) != 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) != 0 else 0.0

        classwise_f = os.path.join(out_dir, "classwise_result.csv")
        with open(classwise_f, 'a', newline='') as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow([s, class_label, accuracy1, f1, tpr1, fpr1])

    # Aggregate metrics
    fpr = fp / (fp + tn) if (fp + tn) != 0 else 0.0
    tpr = tp / (tp + fn) if (tp + fn) != 0 else 0.0
    accuracy = (tp + tn) / (tp + tn + fp + fn) if (tp + tn + fp + fn) != 0 else 0.0

    precision_1 = tp / (tp + fp) if (tp + fp) != 0 else 0.0
    recall_1 = tp / (tp + fn) if (tp + fn) != 0 else 0.0
    f1_total = 2 * precision_1 * recall_1 / (precision_1 + recall_1) if (precision_1 + recall_1) != 0 else 0.0

    cm = confusion_matrix(test_label, y_predict, labels=[0, 1, 2, 3])

    y_true_list = []
    y_pred_list = []
    for i in range(n_classes):
        for j in range(n_classes):
            y_true_list.extend([i] * cm[i][j])
            y_pred_list.extend([j] * cm[i][j])

    f1_per_class = f1_score(y_true_list, y_pred_list, average=None, labels=[0, 1, 2, 3])
    f1_macro_mean = np.mean(f1_per_class)
    nonzero_f1 = [score for score in f1_per_class if score > 0]
    f1_macro_nonzero_mean = np.mean(nonzero_f1) if nonzero_f1 else 0.0

    userwise_f = os.path.join(out_dir, "userwise_result.csv")
    with open(userwise_f, 'a', newline='') as csvfile:
        writer = csv.writer(csvfile)
        row = [s, accuracy, f1_macro_formula, f1_total, f1_macro_mean, f1_macro_nonzero_mean, tpr, fpr] + list(f1_per_class)
        writer.writerow(row)

    return accuracy, f1_macro_formula, f1_total, f1_macro_mean, f1_macro_nonzero_mean, tpr, fpr, auc_score


def evaluate_cluster(ds_cluster, e_value, w,df_results):
    ds_cluster['prev_window'] = pd.Categorical(ds_cluster['prev_window'], categories=['HH', 'HL', 'LH', 'LL']).codes
    ds_cluster['Probe'] = pd.Categorical(ds_cluster['Probe'], categories=['HH', 'HL', 'LH', 'LL']).codes

    subject_ids = np.unique(ds_cluster.P_id)
    Accuracy, F1_score, TPR, FPR, total_Probe = [], [], [], [], []
    F1_score_formula , F1_score_total, F1_score_mean, F1_score_nonzero_mean = [], [], [], []
    Total_AUC = []

    # Clean old prediction files before starting evaluation
    script_dir = os.path.dirname(os.path.abspath(__file__))
    out_dir = os.path.abspath(os.path.join(script_dir, "..", "results", "GPS"))
    out_file = os.path.join(out_dir, "online_predictions.csv")
    if os.path.exists(out_file):
        os.remove(out_file)
    for classwise_f in ["classwise_result.csv", "userwise_result.csv", "result.csv"]:
        full_p = os.path.join(out_dir, classwise_f)
        if os.path.exists(full_p):
            os.remove(full_p)

    for s in subject_ids:
        train_df, test_df = loso_split_LSTM(ds_cluster, s)
        accuracy, f1_macro_formula, f1_total,f1_macro_mean,f1_macro_nonzero_mean,tpr,fpr, auc_v = LSTM_online_model(train_df, test_df, s, w)
        Accuracy.append(accuracy)
        FPR.append(fpr)
        TPR.append(tpr)
        F1_score_formula.append(f1_macro_formula)
        F1_score_total.append(f1_total)
        F1_score_mean.append(f1_macro_mean)
        F1_score_nonzero_mean.append(f1_macro_nonzero_mean)
        Total_AUC.append(auc_v)

    return Accuracy, F1_score_formula, F1_score_total,F1_score_mean,F1_score_nonzero_mean,TPR,FPR, Total_AUC


def perform_clustering(ds, clusters,w):
    Thresholds = [0.1]  

    Total_Accuracy, Total_F1_score, Total_TPR, Total_FPR, Total_total_Probe = [], [], [], [], []
    Total_F1_score_formula , Total_F1_score_total, Total_F1_score_mean, Total_F1_score_nonzero_mean = [], [], [], []
    Final_AUC_List = []

    df_results = pd.DataFrame()
    for cluster_idx, cluster in enumerate(clusters):
        ds_cluster = ds[ds["P_id"].isin(cluster)].copy()
        for e_value in Thresholds:
            Accuracy, F1_score_formula, F1_score_total,F1_score_mean,F1_score_nonzero_mean,TPR,FPR, AUC_v  = evaluate_cluster(ds_cluster, e_value,w,df_results)

            Total_Accuracy.append(Accuracy)
            Total_FPR.append(FPR)
            Total_TPR.append(TPR)
            Total_F1_score_formula.append(F1_score_formula)
            Total_F1_score_total.append(F1_score_total)
            Total_F1_score_mean.append(F1_score_mean)
            Total_F1_score_nonzero_mean.append(F1_score_nonzero_mean)
            Final_AUC_List.append(AUC_v)

    flattened_accuracy = [val for sublist in Total_Accuracy for val in sublist]
    flattened_f1_macro = [val for sublist in Total_F1_score_formula for val in sublist]
    flattened_f1_total = [val for sublist in Total_F1_score_total for val in sublist]
    flattened_f1_mean = [val for sublist in Total_F1_score_mean for val in sublist]
    flattened_f1_nonzero_mean = [val for sublist in Total_F1_score_nonzero_mean for val in sublist]
    flattened_tpr = [val for sublist in Total_TPR for val in sublist]
    flattened_fpr = [val for sublist in Total_FPR for val in sublist]
    flattened_auc = [val for sublist in Final_AUC_List for val in sublist]
    
    # Mean metrics
    Total_Accuracy = round(np.mean(flattened_accuracy), 4)
    Total_F1_scores_macro = round(np.mean(flattened_f1_macro), 4)
    Total_F1_score_total = round(np.mean(flattened_f1_total), 4)
    Total_F1_score_mean = round(np.mean(flattened_f1_mean), 4)
    Total_F1_score_nonzero_mean = round(np.mean(flattened_f1_nonzero_mean), 4)
    Total_TPR = round(np.mean(flattened_tpr), 4)
    Total_FPR = round(np.mean(flattened_fpr), 4)
    Total_Mean_AUC = round(np.mean(flattened_auc), 4)
    
    # Standard Deviation
    std_accuracy = round(np.std(flattened_accuracy, ddof=1), 4)
    std_f1_macro = round(np.std(flattened_f1_macro, ddof=1), 4)
    std_f1_total = round(np.std(flattened_f1_total, ddof=1), 4)
    std_f1_mean = round(np.std(flattened_f1_mean, ddof=1), 4)
    std_f1_nonzero_mean = round(np.std(flattened_f1_nonzero_mean, ddof=1), 4)
    std_tpr = round(np.std(flattened_tpr, ddof=1), 4)
    std_fpr = round(np.std(flattened_fpr, ddof=1), 4)
    std_auc = round(np.std(flattened_auc, ddof=1), 4) if len(flattened_auc) > 1 else 0.0

    script_dir = os.path.dirname(os.path.abspath(__file__))
    out_dir = os.path.abspath(os.path.join(script_dir, "..", "results", "GPS"))
    default_out = os.path.join(out_dir, "result.csv")
    out_path = sys.argv[2] if len(sys.argv) > 2 else default_out
    write_header = not os.path.exists(out_path) or os.path.getsize(out_path) == 0

    with open(out_path, 'a', newline='') as csvfile:
        writer = csv.writer(csvfile)
        if write_header:
            writer.writerow(['Total_Accuracy(%)', 'std_accuracy', 'Total_F1_scores_macro(%)', 'std_f1_macro','Total_Mean_AUC(%)','std_AUC'])
        writer.writerow([Total_Accuracy*100, std_accuracy, Total_F1_scores_macro*100 , std_f1_macro, Total_Mean_AUC*100, std_auc])


import csv
import sys

data_path = sys.argv[1] if len(sys.argv) > 1 else "datasets/updated_modified_alluser_norm_mean_normalized_allfeatures.csv"
data = pd.read_csv(data_path)

ds = data[['Score','GSRmean_persen_diff','HRmean_persen_diff','valence_acc_video','arousal_acc_video','prev_window','P_id', 'video_flag', 'Probe', 'video_id', 'user_id', 'probed']]
cluster_1 = ds['P_id'].unique().tolist()
clusters = [cluster_1]

window_size = [3]

for w in window_size:
    perform_clustering(ds, clusters, w)
