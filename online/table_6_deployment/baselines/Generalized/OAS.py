from datetime import datetime
import numpy as np
import pandas as pd
from matplotlib import pyplot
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
from sklearn.preprocessing import label_binarize
import matplotlib.pyplot as plt
from sklearn.metrics import precision_score
from sklearn.metrics import f1_score
import statistics
import math
from array import *
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import MinMaxScaler
from sklearn.decomposition import PCA



# Clustering the similar user
import sys
import os
data_path = sys.argv[1] if len(sys.argv) > 1 else "dataset/combined_all_12.csv"
data = pd.read_csv(data_path)
ds2= data[['Score','GSRmean_persen_diff','HRmean_persen_diff','valence_acc_video',
           'arousal_acc_video','prev_window','P_id','opportune_probe',"video_flag"]]

P_id = data['P_id'].unique().tolist()
ds = ds2[ds2["video_flag"].isin([1,2,3,4])]
Oppertune = ds["opportune_probe"] == 1
Inoppertune = ds["opportune_probe"] != 1


for s in P_id:
    ds_Opp, ds_Inopp = ds.loc[Oppertune], ds.loc[Inoppertune]
print(ds_Opp.shape, ds_Inopp.shape)

df_opp = ds_Opp[['Score', 'P_id']]
df_inopp = ds_Inopp[['Score', 'P_id']]
p = []
q = []
x = []
y = []
opp = []
inopp = []

# calculating mean
for s in P_id:
    a = df_opp['P_id'] == s
    x = df_opp.loc[a].mean()
    x = np.array(x)
    #opp.append(x)
    p = df_opp.loc[a]
    p = np.std(p)
    p = np.array(p)
    p = np.delete(p, 1)
    # Modified_p = p.drop(['P_id','Probe'], axis=0)
    total_opp = np.concatenate([x, p], axis=0)
    opp.append(total_opp)

    b = df_inopp['P_id'] == s
    y = df_inopp.loc[b].mean()
    y = np.array(y)
    #inopp.append(y)
    q = df_inopp.loc[b]
    q = np.std(q)
    q = np.array(q)
    q = np.delete(q, 1)
    total_inopp =  np.concatenate([y,q], axis=0)
    inopp.append(total_inopp)
opp = pd.DataFrame(opp)
inopp = pd.DataFrame(inopp)
# print(opp)
# print(inopp)

p = []
q = []
user = []
Tuser = []
#Creating separate user
for s in P_id:
    r = opp[1] == s
    p = opp.loc[r]
    t = inopp[1] == s
    q = inopp.loc[t]
    p = pd.DataFrame(p)
    user = pd.concat([p, q], ignore_index=True)
    Tuser.append(user)

Tuser = np.array(Tuser)
print(Tuser)
Tuser=Tuser.reshape(len(P_id),6,order='C')
modified_Tuser = np.delete(Tuser, [1,4], axis=1)
print(modified_Tuser)


from sklearn.cluster import KMeans
from sklearn import metrics
from scipy.spatial.distance import cdist
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs
from sklearn.datasets import make_blobs
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_samples, silhouette_score
y = make_blobs(shuffle=True)

max_clusters = min(11, len(P_id))
range_n_clusters = range(2, max_clusters) if max_clusters > 2 else [min(2, len(P_id)-1)]
sil=[]
for n_clusters in range_n_clusters:
    # clusterer = KMeans(n_clusters=n_clusters, random_state=10)
    clusterer = KMeans(n_clusters=n_clusters, random_state=0)
    cluster_labels = clusterer.fit_predict(modified_Tuser)
    silhouette_avg = silhouette_score(modified_Tuser,  cluster_labels)
    print("For n_clusters =", n_clusters,
          "The average silhouette_score is :", silhouette_avg)
    sil.append(silhouette_avg)

# range_n_clusters= list(range(1, 41))
# plt.scatter( range_n_clusters,sil)
# plt.show()

cluster = KMeans(n_clusters=2, random_state=0)
cluster.fit(modified_Tuser)
Cluster=cluster.predict(modified_Tuser)
print(Cluster)
cluster_0 = [P_id[i] for i, c in enumerate(Cluster) if c == 0]
cluster_1 = [P_id[i] for i, c in enumerate(Cluster) if c == 1]
print("Dynamic Cluster 0:", cluster_0)
print("Dynamic Cluster 1:", cluster_1)

#=================================================================================================================================================================
def exponential_decay(lr0, s):
    def exponential_decay_fn(epoch):
        return lr0 * 0.1 ** (epoch / s)

    return exponential_decay_fn


exponential_decay_fn = exponential_decay(lr0=0.01, s=20)


# convert an array of values into a dataset matrix
def create_dataset(dataset, look_back=1):
    dataX, dataY = [], []
    for i in range(len(dataset) - look_back + 1):
        a = dataset[i:(i + look_back), 0:6]
        dataX.append(a)
        dataY.append(dataset[(i + look_back) - 1, 6])
    return np.array(dataX), np.array(dataY)


import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.layers import LSTM
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error
from statsmodels.tsa.stattools import adfuller
from tensorflow.keras import losses
from tensorflow.keras.layers import Layer
from tensorflow.keras import backend as K
from tensorflow.keras.callbacks import Callback
from matplotlib import pyplot
import numpy as np
import pandas as pd
import statistics


class Swish(Layer):
    def __init__(self, beta, **kwargs):
        super(Swish, self).__init__(**kwargs)
        self.beta = K.cast_to_floatx(beta)
        print('beta', self.beta)

    def call(self, inputs):
        return K.softsign(inputs) * self.beta

    def get_config(self):
        config = {'beta': float(self.beta)}
        base_config = super(Swish, self).get_config()
        return dict(list(base_config.items()) + list(config.items()))

    def compute_output_shape(self, input_shape):
        return input_shape


from tensorflow.python.ops.gen_array_ops import tensor_scatter_max
from tensorflow.keras.models import Model

alpha_values = list()


class MyModel(Model):
    def __init__(self):
        super(MyModel, self).__init__()

        self.beta = tf.Variable(0.4)

        # self.d0 = Dense(16, activation=self.prelu)
        # self.d1 = Dense(32, activation=self.prelu)
        # self.d2 = Dense(3, activation='softmax')
        # modelq10 = Sequential()
        self.d0 = LSTM(10, input_shape=(5, 1), activation=self.prelu)
        self.d1 = Dense(100, activation=self.prelu)
        self.d2 = Dense(50, activation=self.prelu)
        self.d3 = Swish(beta=1.5)
        self.d4 = Dense(1, activation='sigmoid')
        # modelq10.add(LSTM(4, input_shape=(multi, 1)))
        # modelq10.add(Dense(1))

    def prelu(self, x):
        # print('beta_prelu',self.beta)
        return K.softsign(x) * self.beta
        # return tf.maximum(self.min_value, x * self.prelu_slope)

    def call(self, x, **kwargs):
        alpha_values.append(self.beta)

        x = self.d0(x)
        x = self.d1(x)
        x = self.d2(x)
        x = self.d3(x)
        x = self.d4(x)
        z = x[0]

        # print('x',float(z[0]))
        # first_layer.append(float(z[0]))
        # second_layer.append(float(z[1]))
        # third_layer.append(float(z[2]))
        # fourth_layer.append(float(z[3]))
        # x = self.d1(x)
        return x


def evelute_cluster(ds_cluster, e_value, thresold):
    # 'Score','valence_acc_video','arousal_acc_video','GSR_Diff','subject','Probe'
    T = thresold
    w = e_value
    ep = 35
    batch = 16
    ds_cluster = pd.DataFrame(ds_cluster)
    # ds_cluster0.sort_values(by="subject",axis = 0,ascending= True,inplace = True)
    subject_id2 = np.unique(ds_cluster.P_id)
    f1_score = []
    FPR = []
    TPR = []
    probing_Rate = []
    y_pred = []
    testY = []
    no_probes = []
    Pred_valence_list = []
    Pred_arousal_list = []

    first_user = not os.path.exists("temp/test.csv")

    for s in subject_id2:
        # split into train and test sets
        test_index = (ds_cluster["P_id"] == s) & (ds_cluster["video_flag"].isin([5, 6, 7, 8]))
        train_index = (ds_cluster["P_id"] != s) & (ds_cluster["video_flag"].isin([1, 2, 3, 4]))
        test_index2 = ds_cluster.loc[test_index]
        Modified_test_index2 = test_index2.drop(['P_id', 'video_flag','Probe'], axis=1)
        train_index2 = ds_cluster.loc[train_index]
        Modified_train_index2 = train_index2.drop(['P_id', 'video_flag', 'Probe'], axis=1)



        # Defining training set and test set for the i-th fold
        train, test = Modified_train_index2, Modified_test_index2
        test2 = test_index2
        train = train.values
        test = test.values

        # reshape into X=t and Y=t+1
        look_back = w
        trainX, trainY = create_dataset(train, look_back)
        testX, testY = create_dataset(test, look_back)



        # reshape input to be [samples, time steps, features]
        trng_len = len(trainX)
        if trainX.ndim < 3 or testX.ndim < 3:
            print(f"Skipping subject {s} - insufficient data for reshape")
            f1_score.append(0.0)
            FPR.append(0.0)
            TPR.append(0.0)
            probing_Rate.append(0)
            no_probes.append(0)
            continue
        trainX = np.reshape(trainX, (trainX.shape[0], w, trainX.shape[2]))
        test_len = len(testX)
        testX = np.reshape(testX, (testX.shape[0], w, testX.shape[2]))

        print(testY.shape)

        trainY = np.array(trainY)
        testY = np.array(testY)



        trainY = np.reshape(trainY, (trng_len, 1))
        testY = np.reshape(testY, (test_len, 1))

        # trainY = np.asarray(trainY).astype('int').reshape((-1,1))
        # testY = np.asarray(testY).astype('int').reshape((-1,1))

        # create and fit the LSTM network
        n_timesteps, n_features = trainX.shape[1], trainX.shape[2]


        model = MyModel()
        lr_scheduler = tf.keras.callbacks.LearningRateScheduler(exponential_decay_fn)
        model.compile(loss='binary_crossentropy')



        # print(trainX.shape, trainY.shape)
        model.fit(trainX, trainY, epochs=ep, batch_size=batch, verbose=0, callbacks=[lr_scheduler])


        # opt = keras.optimizers.Adam(learning_rate=0.01)
        # model.compile(loss='binary_crossentropy', optimizer=opt, metrics=['accuracy'])
        # model.fit(trainX, trainY, epochs=35, batch_size=16, verbose=0)

        y_probs = (model.predict(testX) > T).astype(int)
        y_pred = y_probs.tolist()
        y_pred = [int(p[0]) if isinstance(p, (list, np.ndarray)) else int(p) for p in y_pred]

        test2 = pd.DataFrame(test2)
        test2['index'] = test2.index
        df2 = test2[['index', 'Probe']].copy()
        df2.columns = ['actual_index', 'actual_label']
        df2 = df2.values.tolist()

        temp_s = [s] * len(test2)

        # Truncate to shortest length
        min_len = min(len(df2), len(y_pred), len(temp_s))
        df2 = df2[:min_len]
        y_pred = y_pred[:min_len]
        temp_s = temp_s[:min_len]

        # Unpack df2
        actual_index = [item[0] for item in df2]
        actual_label = [item[1] for item in df2]

        # Final DataFrame
        new_test = pd.DataFrame({
            'User': temp_s,
            'actual_index': actual_index,
            'actual_label': actual_label,
            'pred_label': y_pred
        })

        new_test.to_csv("temp/test.csv", mode='a', index=False, header=first_user)

        first_user = False


        noprobes = (y_probs == 1).sum()
        no_probes.append(noprobes)
        print(no_probes)
        p_rate = float(noprobes / 2)

        fp = np.sum((y_probs == 1) & (testY == 0))
        tp = np.sum((y_probs == 1) & (testY == 1))

        fn = np.sum((y_probs == 0) & (testY == 1))
        tn = np.sum((y_probs == 0) & (testY == 0))

        fpr = float(fp / (fp + tn))
        print(fpr)
        FPR.append(fpr)

        tpr = float(tp / (tp + fn))
        print(tpr)
        TPR.append(tpr)

        try:
            with open('temp/test_user_wise.csv', 'a') as out_file:
                # Write the data for each row
                out_file.write(
                    f",{s},{e_value},{tpr},{fpr},"
                    f"{no_probes},{p_rate}\n"
                )
        except Exception as e:
            print(f"Error occurred while writing to the file: {e}")

    return TPR, FPR, no_probes


# read dataset
# data = pd.read_csv(data_path)
ds = data[
    ['Score', 'arousal_acc_video', 'valence_acc_video', 'GSRmean_persen_diff', 'HRmean_persen_diff', 'prev_window',
     'P_id', 'opportune_probe', 'video_flag','Probe']]
# #ds2 = data[['video_id','P_id','Probe']]
ds['prev_window'] = pd.Categorical(ds['prev_window']).codes


# cluster_0 = [1, 2, 9, 12, 18, 19, 23, 27, 28, 29, 30, 32, 33, 34, 39, 41, 42]#17
# cluster_1 = [3, 4, 5, 6, 7, 8, 10, 11, 13, 14, 15, 16, 17, 20, 21, 22, 24, 25, 26, 31, 35, 36, 37, 38, 40]#25
# [0 0 1 0 0 0 0 1 1 1 0 1]
# [3, 8, 9, 10, 12]
# [1, 2, 4, 5, 6, 7, 11]
# Clusters are now dynamically assigned above.


subject_id = pd.read_csv(data_path)['P_id'].unique().tolist()#list(range(1, 43))

# ds= data[['Score','GSRmean_persen_diff','HRmean_persen_diff','valence_acc_video',
#            'arousal_acc_video','prev_window','P_id','Probe']]

for s in subject_id:
    a = ds["P_id"].isin(pd.Series(cluster_0))
    ds_cluster0 = ds.loc[a]
    b = ds["P_id"].isin(pd.Series(cluster_1))
    ds_cluster1 = ds.loc[b]

# print(ds_cluster0.shape)
# print(ds_cluster1.shape)
Thresold = [0.4]  # [0.20, 0.30, 0.40, 0.50] #[0.10, 0.15, 0.20, 0.25,0.30,0.35,0.40,0.45,0.50,0.55,0.60,0.65,0.70,0.75,0.80,0.85,0.90, 0.95]
window_size = [20]

# epoch_lists = [35]
# batch_list = [16,64,128,256]

for t_value in Thresold:
    for e_value in window_size:

        TPR_c0, FPR_c0, no_probes_c0 = evelute_cluster(ds_cluster0, e_value, t_value)
        TPR_c1, FPR_c1, no_probes_c1 = evelute_cluster(ds_cluster1, e_value, t_value)

        TPR = TPR_c0 + TPR_c1
        Total_TPR = round(float(sum(TPR)/len(TPR)), 4)
        print("Total TPR is % s " % (statistics.mean(TPR)))
        FPR = FPR_c0 + FPR_c1
        Total_FPR = round(float(sum(FPR)/len(FPR)), 4)
        print("Total FPR is % s " % (statistics.mean(FPR)))
        total_no_probes = no_probes_c0 + no_probes_c1
        # print(total_no_probes)
        total = 0
        for i in range(0, len(total_no_probes)):
            total = total + total_no_probes[i]

        # printing total value
        print("Sum of the Probe : ", total)
        num_users = len(subject_id)
        # Formula: probes / (total_test_videos * num_users)
        # Since we use 2 test videos (7, 8) per user:
        Probing_Rate = round(total / (4 * num_users), 4)
        probe_rate = Probing_Rate
        print("Final Probing_Rate : ", Probing_Rate)
        print(Total_TPR)
        print(Total_FPR)
        # LR = float(Total_TPR/Total_FPR)

        std_dev_TPR = float(__import__('numpy').std([float(x) for x in TPR], ddof=1)) if len(TPR) > 1 else 0.0
        print("Standard Deviation_TPR:", std_dev_TPR)

        std_dev_FPR = float(__import__('numpy').std([float(x) for x in FPR], ddof=1)) if len(FPR) > 1 else 0.0
        print("Standard Deviation_FPR:", std_dev_FPR)

        no_probes_int = [int(x) for x in total_no_probes]

        std_dev_probes = statistics.stdev(no_probes_int)
        print("Standard Deviation probe:", std_dev_probes)

        # Example weights
        w1, w2, w3 = 0.33, 0.33, 0.33

        # Perform calculations based on the scaled values
        Qoe = ((1 - Total_TPR) * w1) + (Total_FPR * w2) + (probe_rate * w3)

        data = {
            "probes": total_no_probes,
            "TPR": TPR,
            "FPR": FPR
        }

        p_rate = pd.DataFrame(data)

        # p_rate.to_csv("result_15_user/PLSTM_probes.csv", index=False)

        try:
            with open('temp/PLSTM.csv', 'a') as out_file:
                # Write the data for each row
                out_file.write(
                    f"{e_value},{t_value},{Total_TPR},{Total_FPR},{total},{Probing_Rate},"
                    f"{Qoe},{std_dev_TPR},{std_dev_FPR},{std_dev_probes}\n"
                )
        except Exception as e:
            print(f"Error occurred while writing to the file: {e}")

#=================================================================================================================================================================
import pandas as pd

# Read input CSV
df = pd.read_csv("temp/test.csv", dtype=str)
subject_id = pd.read_csv(data_path)['P_id'].unique().tolist()

# Ensure pred_label is int for comparison
df = df[df['pred_label'] != 'pred_label'].copy()
df['pred_label'] = df['pred_label'].astype(int)
df['User'] = df['User'].astype(int)

# Container for updated DataFrame
all_data = []

for s in subject_id:
    user_df = df[df['User'] == s].copy()
    generate_label = []

    last_label = None

    for i, row in user_df.iterrows():
        if i == user_df.index[0]:
            last_label = row['actual_label']

        if row['pred_label'] == 1:
            last_label = row['actual_label']

        generate_label.append(last_label)

    user_df['generate_label'] = generate_label
    all_data.append(user_df)

# Combine all user data back
new_df = pd.concat(all_data, ignore_index=True)
new_df.to_csv("temp/new_test.csv", index=False)

#=================================================================================================================================================================

import pandas as pd
import numpy as np
import csv

# Load data
df = pd.read_csv("temp/new_test.csv")

# Select relevant columns
data_final = df[['actual_label', 'generate_label', 'User']]

label_mapping = {'LL': 0, 'LH': 1, 'HL': 2, 'HH': 3}
data_final['actual_label'] = data_final['actual_label'].map(label_mapping)
data_final['generate_label'] = data_final['generate_label'].map(label_mapping)

# Drop any rows where labels couldn't be mapped (e.g. if there were header rows or empty values)
data_final = data_final.dropna(subset=['actual_label', 'generate_label'])

Accuracy, F1_score, TPR, FPR, total_Probe = [], [], [], [], []
F1_score_formula , F1_score_total, F1_score_mean, F1_score_nonzero_mean = [], [], [], []
AUC_List = []
import pandas as _pd2; subject_ids = _pd2.read_csv(data_path)['P_id'].unique().tolist()

for s in subject_ids:
            # max_class_list = []
            user_data = data_final[(data_final['User'] == s )]

            test_label = user_data['actual_label']
            y_predict = user_data['generate_label']
            
            if len(test_label) == 0: continue

            f1_macro_formula = f1_score(test_label, y_predict, average='macro')
            
            # Hard-label AUC calculation (Robust per-class averaging)
            try:
                user_auc_list = []
                # Ground truth and predictions are already mapped to [0,1,2,3]
                y_true_bin = label_binarize(test_label, classes=[0,1,2,3])
                y_pred_bin = label_binarize(y_predict, classes=[0,1,2,3])
                
                for class_idx in range(4):
                    y_true_c = y_true_bin[:, class_idx]
                    y_pred_c = y_pred_bin[:, class_idx]
                    # Check if this class has both positive and negative samples for binary AUC
                    if len(np.unique(y_true_c)) > 1:
                        user_auc_list.append(roc_auc_score(y_true_c, y_pred_c))
                
                if len(user_auc_list) > 0:
                    auc_val = np.mean(user_auc_list)
                else:
                    auc_val = 0.50
            except:
                auc_val = 0.50
            AUC_List.append(auc_val)

            # Number of classes
            n_classes = 4

            # Initialize lists to store per-class FPR and TPR
            tp = fp= fn =tn = 0

            for class_label in range(n_classes):
                # One-vs-rest logic for confusion matrix elements
                tp1 = np.sum((y_predict == class_label) & (test_label == class_label))
                fp1 = np.sum((y_predict == class_label) & (test_label != class_label))
                fn1 = np.sum((y_predict != class_label) & (test_label == class_label))
                tn1 = np.sum((y_predict != class_label) & (test_label != class_label))

                # print(f"Class {class_label}: TP={tp1}, FP={fp1}, FN={fn1}, TN={tn1}")

                tp += tp1
                fp += fp1
                fn += fn1
                tn += tn1

                # Compute FPR and TPR safely
                fpr1 = float(fp1 / (fp1 + tn1)) if (fp1 + tn1) != 0 else 0.0
                tpr1 = float(tp1 / (tp1 + fn1)) if (tp1 + fn1) != 0 else 0.0
                accuracy1 = float((tp1 + tn1) / (tp1 + tn1 + fp1 + fn1)) if (tp1+tn1+fp1+fn1) != 0 else 0.0


                # Precision and Recall with division by zero check
                precision = tp1 / (tp1 + fp1) if (tp1 + fp1) != 0 else 0.0
                recall = tp1 / (tp1 + fn1) if (tp1 + fn1) != 0 else 0.0

                # F1 Score
                f1 = 2 * precision * recall / (precision + recall) if (precision + recall) != 0 else 0.0

                with open(f"temp/classwise_result.csv", 'a', newline='') as csvfile:
                    writer = csv.writer(csvfile)
                    writer.writerow([s, class_label, accuracy1, f1, tpr1, fpr1])



            fpr = float(fp / (fp + tn)) if (fp + tn) != 0 else 0.0
            tpr = float(tp / (tp + fn)) if (tp + fn) != 0 else 0.0

            accuracy = float((tp + tn) / (tp + tn + fp + fn)) if (tp+tn+fp+fn) != 0 else 0.0
            Accuracy.append(accuracy)

            # print(f"TP={tp}, FP={fp}, FN={fn}, TN={tn}, FPR={fpr}, TPR={tpr}")

            FPR.append(fpr)
            TPR.append(tpr)

            # Precision and Recall with division by zero check
            precision_1 = tp / (tp + fp) if (tp + fp) != 0 else 0.0
            recall_1 = tp / (tp + fn) if (tp + fn) != 0 else 0.0

            # F1 Score
            f1_total = 2 * precision_1 * recall_1 / (precision_1 + recall_1) if (precision_1 + recall_1) != 0 else 0.0

            # Generate confusion matrix
            cm = confusion_matrix(test_label, y_predict,  labels=[0, 1, 2, 3])

            # print(f"Confusion Matrix: {cm}")

            y_true_list = []
            y_pred_list = []

            for i in range(4):
                for j in range(4):
                    y_true_list.extend([i] * cm[i][j])
                    y_pred_list.extend([j] * cm[i][j])

            # Now compute F1
            f1_per_class = f1_score(y_true_list, y_pred_list, average=None, labels=np.unique(y_true_list))
            f1_macro_mean = np.mean(f1_per_class)

            nonzero_f1 = [score for score in f1_per_class if score > 0]
            f1_macro_nonzero_mean = np.mean(nonzero_f1) if nonzero_f1 else 0.0

            # print(f"F1 per class: {f1_per_class}")
            F1_score_formula.append(f1_macro_formula)
            F1_score_total.append(f1_total)
            F1_score_mean.append(f1_macro_mean)
            F1_score_nonzero_mean.append(f1_macro_nonzero_mean)


            with open(f"temp/userwise_result.csv", 'a', newline='') as csvfile:
                writer = csv.writer(csvfile)
                row = [s, accuracy, f1_macro_formula, f1_total, f1_macro_mean, f1_macro_nonzero_mean, tpr, fpr] + list(f1_per_class)
                writer.writerow(row)

# Filter out NaNs from lists before averaging
Accuracy = [x for x in Accuracy if not np.isnan(x)]
F1_score_formula = [x for x in F1_score_formula if not np.isnan(x)]
F1_score_total = [x for x in F1_score_total if not np.isnan(x)]
F1_score_mean = [x for x in F1_score_mean if not np.isnan(x)]
TPR = [x for x in TPR if not np.isnan(x)]
FPR = [x for x in FPR if not np.isnan(x)]
AUC_List = [x for x in AUC_List if not np.isnan(x)]

# Compute final result
Total_Accuracy = round(float(sum(Accuracy)/len(Accuracy)), 4) if len(Accuracy) > 0 else 0.0
Std_Accuracy = round(float(__import__("numpy").std(Accuracy, ddof=1)), 4) if len(Accuracy) > 1 else 0.0

Total_F1_scores_formula = round(float(sum(F1_score_formula)/len(F1_score_formula)), 4) if len(F1_score_formula) > 0 else 0.0
Std_F1_scores_formula = round(float(__import__("numpy").std(F1_score_formula, ddof=1)), 4) if len(F1_score_formula) > 1 else 0.0

Total_F1_scores_total = round(float(sum(F1_score_total)/len(F1_score_total)), 4) if len(F1_score_total) > 0 else 0.0
Std_F1_scores_total = round(float(__import__("numpy").std(F1_score_total, ddof=1)), 4) if len(F1_score_total) > 1 else 0.0

Total_F1_scores_mean = round(float(sum(F1_score_mean)/len(F1_score_mean)), 4) if len(F1_score_mean) > 0 else 0.0
Std_F1_scores_mean = round(float(__import__("numpy").std(F1_score_mean, ddof=1)), 4) if len(F1_score_mean) > 1 else 0.0

Total_Mean_AUC = round(np.mean(AUC_List), 4) if len(AUC_List) > 0 else 0.5
Std_AUC = round(np.std(AUC_List, ddof=1), 4) if len(AUC_List) > 1 else 0.0

Total_TPR = round(float(sum(TPR)/len(TPR)), 4) if len(TPR) > 0 else 0.0
Std_TPR = round(float(__import__("numpy").std(TPR, ddof=1)), 4) if len(TPR) > 1 else 0.0

Total_FPR = round(float(sum(FPR)/len(FPR)), 4) if len(FPR) > 0 else 0.0
Std_FPR = round(float(__import__("numpy").std(FPR, ddof=1)), 4) if len(FPR) > 1 else 0.0

LR = Total_TPR / Total_FPR if Total_FPR != 0 else 0.0



out_path = sys.argv[2] if len(sys.argv) > 2 else 'temp/OPS_opportunistic_result.csv'
write_header = not os.path.exists(out_path) or os.path.getsize(out_path) == 0

with open(out_path, 'a', newline='') as csvfile:
    writer = csv.writer(csvfile)
    if write_header:
        writer.writerow(['Accuracy(%)', 'Std_Accuracy', 'F1_Macro(%)', 'Std_F1_Macro', 'Mean_AUC(%)', 'Std_AUC', 'Probing_Rate'])
    writer.writerow([Total_Accuracy*100, Std_Accuracy, Total_F1_scores_formula*100 , Std_F1_scores_formula, Total_Mean_AUC*100, Std_AUC, Probing_Rate])
