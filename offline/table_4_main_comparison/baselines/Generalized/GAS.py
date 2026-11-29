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
from sklearn.metrics import f1_score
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
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from keras.models import clone_model
from keras.models import Sequential
from keras.layers import LSTM, Dense, Dropout, PReLU
from keras.utils import to_categorical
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
    test_index =  ds_cluster[(ds_cluster["P_id"] == s) & (ds_cluster["video_flag"].isin([1, 2, 3, 4]))]
    train_index = ds_cluster[(ds_cluster["P_id"] != s) & (ds_cluster["video_flag"].isin([ 5, 6, 7, 8]))]
    test_data = test_index.drop(['P_id','video_flag'], axis=1)
    train_data = train_index.drop(['P_id','video_flag'], axis=1)

    return train_data, test_data

def loso_split_ML (ds_cluster,s):

    train_data = ds_cluster[(ds_cluster["P_id"] == s) & (ds_cluster["video_flag"].isin([1, 2, 3, 4, 5, 6]))]
    test_data = ds_cluster[(ds_cluster["P_id"] != s) & (ds_cluster["video_flag"].isin([7, 8]))]

    # Features
    X_train = train_data.drop(['P_id', 'video_flag', 'Probe'], axis=1)
    X_test = test_data.drop(['P_id', 'video_flag', 'Probe'], axis=1)

    # One-hot encode target
    y_train = pd.get_dummies(train_data['Probe'], prefix='Probe')
    y_test = pd.get_dummies(test_data['Probe'], prefix='Probe')

    print(X_train.shape, X_test.shape, y_train.shape, y_test.shape)

    return X_train, X_test, y_train, y_test


def personalized_split_ML(ds_cluster, s):

    train_data = ds_cluster[(ds_cluster["P_id"] == s) & (ds_cluster["video_flag"].isin([1, 2, 3, 4, 5, 6]))]
    test_data = ds_cluster[(ds_cluster["P_id"] == s) & (ds_cluster["video_flag"].isin([7, 8]))]

    # Features
    X_train = train_data.drop(['P_id', 'video_flag', 'Probe'], axis=1)
    X_test = test_data.drop(['P_id', 'video_flag', 'Probe'], axis=1)

    # One-hot encode target
    y_train = pd.get_dummies(train_data['Probe'], prefix='Probe')
    y_test = pd.get_dummies(test_data['Probe'], prefix='Probe')

    print(X_train.shape, X_test.shape, y_train.shape, y_test.shape)

    return X_train, X_test, y_train, y_test




def ML_model(X_train, X_test, y_train, y_test, s):
    print(X_train.shape, X_test.shape, y_train.shape, y_test.shape)

    model = RandomForestClassifier()
    model.fit(X_train, y_train)

    # Predict class labels
    y_preds = model.predict(X_test)

    # If output is one-hot encoded, get class indices
    # if y_preds.ndim > 1:
    y_predict = np.argmax(y_preds, axis=1)
    # else:
    #     y_predict = y_preds

    test_label = np.argmax(y_test.values, axis=1)

    f1_macro_formula = f1_score(test_label, y_predict, average='macro')

    # Initialize totals
    tp = fp = fn = tn = 0
    n_classes = len(np.unique(test_label))

    # Ensure output directories exist
    os.makedirs("video_result", exist_ok=True)

    for class_label in range(n_classes):
        tp1 = np.sum((y_predict == class_label) & (test_label == class_label))
        fp1 = np.sum((y_predict == class_label) & (test_label != class_label))
        fn1 = np.sum((y_predict != class_label) & (test_label == class_label))
        tn1 = np.sum((y_predict != class_label) & (test_label != class_label))

        print(f"Class {class_label}: TP={tp1}, FP={fp1}, FN={fn1}, TN={tn1}")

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

        with open("video_result/classwise_result.csv", 'a', newline='') as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow([s, class_label, accuracy1, f1, tpr1, fpr1])

    # Aggregate metrics
    fpr = fp / (fp + tn) if (fp + tn) != 0 else 0.0
    tpr = tp / (tp + fn) if (tp + fn) != 0 else 0.0
    accuracy = (tp + tn) / (tp + tn + fp + fn) if (tp + tn + fp + fn) != 0 else 0.0

    precision_1 = tp / (tp + fp) if (tp + fp) != 0 else 0.0
    recall_1 = tp / (tp + fn) if (tp + fn) != 0 else 0.0
    f1_total = 2 * precision_1 * recall_1 / (precision_1 + recall_1) if (precision_1 + recall_1) != 0 else 0.0

    cm = confusion_matrix(test_label, y_predict, labels=list(range(n_classes)))
    print(f"Confusion Matrix:\n{cm}")

    # Flatten CM for computing per-class F1
    y_true = []
    y_pred = []
    for i in range(n_classes):
        for j in range(n_classes):
            y_true.extend([i] * cm[i][j])
            y_pred.extend([j] * cm[i][j])

    f1_per_class = f1_score(y_true, y_pred, average=None, labels=np.unique(y_true))
    f1_macro_mean = np.mean(f1_per_class)
    nonzero_f1 = [score for score in f1_per_class if score > 0]
    f1_macro_nonzero_mean = np.mean(nonzero_f1) if nonzero_f1 else 0.0

    # Save userwise result
    with open("video_result/userwise_result.csv", 'a', newline='') as csvfile:
        writer = csv.writer(csvfile)
        row = [s, accuracy, f1_macro_formula, f1_total, f1_macro_mean, f1_macro_nonzero_mean, tpr, fpr] + list(f1_per_class)
        writer.writerow(row)

    return accuracy, f1_macro_formula, f1_total, f1_macro_mean, f1_macro_nonzero_mean, tpr, fpr


def LSTM_model(train, test, s, w, df_results):
        train = train.values
        test = test.values

        look_back = w
        trainX, trainY = create_dataset(train, look_back)
        testX, testY = create_dataset(test, look_back)

        print(trainX.shape, trainY.shape, testX.shape, testY.shape)

        # One-hot encode labels
        trainY = to_categorical(trainY, num_classes=4)
        testY = to_categorical(testY, num_classes=4)

        # print(trainX.shape, trainY.shape, testX.shape, testY.shape)

        # print(testX)
        # print(testY)

        # Reshape input to [samples, time steps, features]
        trainX = np.reshape(trainX, (trainX.shape[0], trainX.shape[1], trainX.shape[2]))
        testX = np.reshape(testX, (testX.shape[0], testX.shape[1], testX.shape[2]))

        print(trainX.shape, trainY.shape, testX.shape, testY.shape)

        n_timesteps, n_features = trainX.shape[1], trainX.shape[2]


        # Define the LSTM model


        # model = Sequential()
        # model.add(LSTM(50, return_sequences=False, input_shape=(n_timesteps, n_features)))
        # model.add(Dropout(0.2))
        # model.add(Dense(64, activation=tf.keras.layers.PReLU()))
        # model.add(Dense(32, activation=tf.keras.layers.PReLU()))
        # # model.add(Swish(beta=1.5))
        # model.add(Dense(4, activation='softmax'))
        # model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
        # model.fit(trainX, trainY, epochs=20, batch_size=5, verbose=0)
        # model.save(f"3_pretrained_lstm_model1.h5")


        model = Sequential()
        model.add(LSTM(50, input_shape=(n_timesteps, n_features)))
        model.add(Dropout(0.2))
        model.add(Dense(64, activation='relu'))
        model.add(Dense(32, activation='relu'))
        model.add(Dense(4, activation='softmax'))

        # Compile using categorical_crossentropy
        model.compile(
            loss='categorical_crossentropy',
            optimizer='adam',
            metrics=['accuracy']
        )

        # Train model
        model.fit(trainX, trainY, epochs=70, batch_size=8, verbose=1)


        # model = MyModel()
        # lr_scheduler = keras.callbacks.LearningRateScheduler(exponential_decay_fn)
        # model.compile(loss='categorical_crossentropy', metrics=['accuracy'])
        # model.fit(trainX, trainY, epochs=25, batch_size=16, verbose=0, callbacks=[lr_scheduler])

        y_preds = model.predict(testX)

        # now = datetime.now()

        y_pred_classes = np.argmax(y_preds, axis=1)
        testY_classes = np.argmax(testY, axis=1)
        f1_macro = f1_score(testY_classes, y_pred_classes, average='macro')
        f1_micro = f1_score(testY_classes, y_pred_classes, average='micro')

        # f1_weighted = f1_score(testY_classes, y_pred_classes, average='weighted')
        accuracy = accuracy_score(testY_classes, y_pred_classes)

        print(f"F1 Score (Macro): {f1_macro}")
        print(f"Accuracy: {accuracy}")

        # # Generate confusion matrix
        # conf_matrix = confusion_matrix(testY_classes, y_pred_classes)
        # conf_matrix_flattened = conf_matrix.flatten()
        #
        # # Create a dictionary with column names
        # conf_dict = {f"CM_{j + 1}": conf_matrix_flattened[j] for j in range(len(conf_matrix_flattened))}
        #
        # # Append as a new row for this subject
        # df_results = pd.concat([df_results, pd.DataFrame([conf_dict])], ignore_index=True)
        #
        # with open('Analysis/cm.csv', 'a', newline='') as csvfile:
        #     writer = csv.writer(csvfile)
        #
        #     # Write the keys (header) only if the file is empty (or first time)
        #     if csvfile.tell() == 0:
        #         writer.writerow(conf_dict.keys())  # Writing the header
        #
        #     # Write the values as a new row
        #     writer.writerow(conf_dict.values())

            # Plot the confusion matrix
        # plt.figure(figsize=(8, 6))
        # sns.heatmap(conf_matrix, annot=True, fmt="d", cmap="Blues", xticklabels=True, yticklabels=True)
        # plt.xlabel("Predicted Label")
        # plt.ylabel("True Label")
        # plt.savefig(f"CM_plot2/{s}_CM", dpi=300, bbox_inches="tight")
        # # plt.show()

        # Save results
        with open('temp/test.csv', 'a', newline='') as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow([s, accuracy, f1_macro, f1_micro])

        return accuracy, f1_macro, f1_micro,testY_classes.tolist(), y_pred_classes.tolist(),df_results


def evaluate_cluster(ds_cluster, e_value, w,df_results):
    ds_cluster['prev_window'] = pd.Categorical(ds_cluster['prev_window']).codes
    ds_cluster['Probe'] = pd.Categorical(ds_cluster['Probe']).codes

    subject_ids = np.unique(ds_cluster.P_id)
    Accuracy, F1_score, TPR, FPR, total_Probe = [], [], [], [], []
    F1_score_formula , F1_score_total, F1_score_mean, F1_score_nonzero_mean = [], [], [], []
    all_true_labels, all_pred_labels = [], []

    for s in subject_ids:
        # #Code for ML===============================================================================================
        # X_train, X_test,y_train, y_test = loso_split_ML(ds_cluster,s)
        # accuracy, f1_macro_formula, f1_total,f1_macro_mean,f1_macro_nonzero_mean,tpr,fpr = ML_model(X_train, X_test, y_train, y_test,s)

        # X_train, X_test,y_train, y_test = personalized_split_ML(ds_cluster,s)
        # accuracy, f1_macro_formula, f1_total,f1_macro_mean,f1_macro_nonzero_mean,tpr,fpr = ML_model(X_train, X_test, y_train, y_test,s)

        # #Code for LSTM===============================================================================================
        train, test = loso_split_LSTM(ds_cluster, s)
        accuracy, f1_macro, f1_weighted,y_true,y_pred,df_results = LSTM_model(train, test, s, w,df_results)

        all_true_labels.extend(y_true)
        all_pred_labels.extend(y_pred)


        Accuracy.append(accuracy)
        FPR.append(fpr)
        TPR.append(tpr)
        F1_score_formula.append(f1_macro_formula)
        F1_score_total.append(f1_total)
        F1_score_mean.append(f1_macro_mean)
        F1_score_nonzero_mean.append(f1_macro_nonzero_mean)


    return Accuracy, F1_score_formula, F1_score_total,F1_score_mean,F1_score_nonzero_mean,TPR,FPR



def perform_clustering(ds, clusters,w):
    # Threshold values
    Thresholds = [0.1]  # Additional thresholds can be added as needed

    # Initialize lists to store overall metrics
    Total_Accuracy, Total_F1_score, Total_TPR, Total_FPR, Total_total_Probe = [], [], [], [], []
    Total_F1_score_formula , Total_F1_score_total, Total_F1_score_mean, Total_F1_score_nonzero_mean = [], [], [], []
    actual_y_true, actual_y_pred  = [], []

    df_results = pd.DataFrame()
    # Iterate through each cluster
    for cluster_idx, cluster in enumerate(clusters):

        print(cluster_idx)
        # Filter the dataset for the current cluster
        ds_cluster = ds[ds["P_id"].isin(cluster)].copy()

        # Iterate over each threshold value
        for e_value in Thresholds:
            # Call the evaluation function with the current cluster and threshold
            Accuracy, F1_score_formula, F1_score_total,F1_score_mean,F1_score_nonzero_mean,TPR,FPR  = evaluate_cluster(ds_cluster, e_value,w,df_results)


            Total_Accuracy.append(Accuracy)
            Total_FPR.append(FPR)
            Total_TPR.append(TPR)
            Total_F1_score_formula.append(F1_score_formula)
            Total_F1_score_total.append(F1_score_total)
            Total_F1_score_mean.append(F1_score_mean)
            Total_F1_score_nonzero_mean.append(F1_score_nonzero_mean)



    # # Calculate overall summary statistics (mean and median)
    flattened_accuracy = [val for sublist in Total_Accuracy for val in sublist]
    flattened_f1_macro = [val for sublist in Total_F1_score_formula for val in sublist]
    flattened_f1_total = [val for sublist in Total_F1_score_total for val in sublist]
    flattened_f1_mean = [val for sublist in Total_F1_score_mean for val in sublist]
    flattened_f1_nonzero_mean = [val for sublist in Total_F1_score_nonzero_mean for val in sublist]
    flattened_tpr = [val for sublist in Total_TPR for val in sublist]
    flattened_fpr = [val for sublist in Total_FPR for val in sublist]

    # Mean metrics
    Total_Accuracy = round(statistics.mean(flattened_accuracy), 4)
    Total_F1_scores_macro = round(statistics.mean(flattened_f1_macro), 4)
    Total_F1_score_total = round(statistics.mean(flattened_f1_total), 4)
    Total_F1_score_mean = round(statistics.mean(flattened_f1_mean), 4)
    Total_F1_score_nonzero_mean = round(statistics.mean(flattened_f1_nonzero_mean), 4)
    Total_TPR = round(statistics.mean(flattened_tpr), 4)
    Total_FPR = round(statistics.mean(flattened_fpr), 4)

    # Median metrics (optional but useful)
    Median_Accuracy = round(statistics.median(flattened_accuracy), 4)
    Median_F1_scores_macro = round(statistics.median(flattened_f1_macro), 4)
    Median_F1_score_total = round(statistics.median(flattened_f1_total), 4)
    Median_F1_score_mean = round(statistics.median(flattened_f1_mean), 4)
    Median_F1_score_nonzero_mean = round(statistics.median(flattened_f1_nonzero_mean), 4)
    Median_TPR = round(statistics.median(flattened_tpr), 4)
    Median_FPR = round(statistics.median(flattened_fpr), 4)

    # Standard Deviation
    std_accuracy = round(statistics.stdev(flattened_accuracy), 4)
    std_f1_macro = round(statistics.stdev(flattened_f1_macro), 4)
    std_f1_total = round(statistics.stdev(flattened_f1_total), 4)
    std_f1_mean = round(statistics.stdev(flattened_f1_mean), 4)
    std_f1_nonzero_mean = round(statistics.stdev(flattened_f1_nonzero_mean), 4)
    std_tpr = round(statistics.stdev(flattened_tpr), 4)
    std_fpr = round(statistics.stdev(flattened_fpr), 4)

    LR = float(Total_TPR / Total_FPR)



    with open('temp/all_result.csv', 'a', newline='') as csvfile:
                    writer = csv.writer(csvfile)
                    writer.writerow([Total_Accuracy, Total_F1_scores_macro , Total_F1_score_total, Total_F1_score_mean , Total_F1_score_nonzero_mean, Total_TPR, Total_FPR, LR, std_accuracy,  std_f1_macro, std_f1_total, std_f1_mean,std_f1_nonzero_mean, std_tpr, std_fpr])


import csv
##read_dataset
data = pd.read_csv("datasets/updated_modified_alluser_norm_mean_normalized_allfeatures.csv")

# ds = data[['Score', 'EDA_diff', 'TEMP_diff', 'HR_diff', 'BVP_diff', 'P_id', 'Probe']]
# ds = data[['Score','GSR_mean','GSR_variance','HR_mean','HR_variance','75_percentile_GSR','75_percentile_HR',
#            'GSRmean_per_diff','HRmean_per_diff','valence_acc_video','arousal_acc_video','prev_window_2','P_id','Probe_2']]

ds = data[['Score','GSRmean_persen_diff','HRmean_persen_diff','valence_acc_video','arousal_acc_video','prev_window','P_id', 'video_flag', 'Probe']]
cluster_1 = list(range(1,43))
clusters = [cluster_1]

window_size = [3]

for w in window_size:
    perform_clustering(ds, clusters, w)
