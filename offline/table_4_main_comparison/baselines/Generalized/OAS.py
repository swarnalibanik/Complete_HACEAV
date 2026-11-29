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
from sklearn.metrics import f1_score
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
data =pd.read_csv('datasets/combined_probe_binary_df.csv')
ds2= data[['Score','GSRmean_persen_diff','HRmean_persen_diff','valence_acc_video',
           'arousal_acc_video','prev_window','P_id','opportune_probe',"video_flag"]]

P_id = [6,11,12,14,15,16,21,28,30,39,40,41]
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
Tuser=Tuser.reshape(12,6,order='C')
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

range_n_clusters = range(2,11)
sil=[]
for n_clusters in range_n_clusters:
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
cluster_1 = []
cluster_0 = []
count = 1
for i in Cluster:
    if i == 0:
        cluster_0.append(count)
    else:
        cluster_1.append(count)
    count = count + 1
print(cluster_1)
print(cluster_0)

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
        print('beta', self.beta, 'input', input)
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
        # print('beta',self.beta)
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

    first_user = True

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
data = pd.read_csv('datasets/combined_probe_binary_df.csv')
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
cluster_0 = [12,28,30,39,41]
cluster_1 = [6,11,14,15,16,21,40]


subject_id = [6,11,12,14,15,16,21,28,30,39,40,41]#list(range(1, 43))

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

        TPR_c0, FPR_c0, no_probes_c0 = evelute_cluster(ds_cluster0, e_value, Thresold)
        TPR_c1, FPR_c1, no_probes_c1 = evelute_cluster(ds_cluster1, e_value, Thresold)

        TPR = TPR_c0 + TPR_c1
        Total_TPR = round(statistics.mean(TPR), 4)
        print("Total TPR is % s " % (statistics.mean(TPR)))
        FPR = FPR_c0 + FPR_c1
        Total_FPR = round(statistics.mean(FPR), 4)
        print("Total FPR is % s " % (statistics.mean(FPR)))
        total_no_probes = no_probes_c0 + no_probes_c1
        # print(total_no_probes)
        total = 0
        for i in range(0, len(total_no_probes)):
            total = total + total_no_probes[i]

        # printing total value
        print("Sum of the Probe : ", total)
        Probing_Rate = (total / 248)
        probe_rate = round((Probing_Rate / 29.89), 4)
        print("Final Probing_Rate : ", Probing_Rate)
        print(Total_TPR)
        print(Total_FPR)
        # LR = float(Total_TPR/Total_FPR)

        std_dev_TPR = statistics.stdev(TPR)
        print("Standard Deviation_TPR:", std_dev_TPR)

        std_dev_FPR = statistics.stdev(FPR)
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
df = pd.read_csv("temp/test.csv")
subject_id = [6,11,12,14,15,16,21,28,30,39,40,41]

# Ensure pred_label is int for comparison
df['pred_label'] = df['pred_label'].astype(int)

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
data = df[['actual_label', 'generate_label', 'User']]

data['actual_label'] = pd.Categorical(data['actual_label']).codes
data['generate_label'] = pd.Categorical(data['generate_label']).codes
Accuracy, F1_score, TPR, FPR, total_Probe = [], [], [], [], []
F1_score_formula , F1_score_total, F1_score_mean, F1_score_nonzero_mean = [], [], [], []
subject_ids = [6,11,12,14,15,16,21,28,30,39,40,41]

for s in subject_ids:
            # max_class_list = []
            user_data = data[(data['User'] == s )]

            test_label = user_data['actual_label']
            y_predict = user_data['generate_label']

            f1_macro_formula = f1_score(test_label, y_predict, average='macro')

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

                print(f"Class {class_label}: TP={tp1}, FP={fp1}, FN={fn1}, TN={tn1}")

                tp += tp1
                fp += fp1
                fn += fn1
                tn += tn1

                # Compute FPR and TPR safely
                fpr1 = float(fp1 / (fp1 + tn1))
                tpr1 = float(tp1 / (tp1 + fn1))
                accuracy1 = float((tp1 + tn1) / (tp1 + tn1 + fp1 + fn1))


                # Precision and Recall with division by zero check
                precision = tp1 / (tp1 + fp1) if (tp1 + fp1) != 0 else 0.0
                recall = tp1 / (tp1 + fn1) if (tp1 + fn1) != 0 else 0.0

                # F1 Score
                f1 = 2 * precision * recall / (precision + recall) if (precision + recall) != 0 else 0.0

                with open(f"temp/classwise_result.csv", 'a', newline='') as csvfile:
                    writer = csv.writer(csvfile)
                    writer.writerow([s, class_label, accuracy1, f1, tpr1, fpr1])



            fpr = float(fp / (fp + tn))
            tpr = float(tp / (tp + fn))

            accuracy = float((tp + tn) / (tp + tn + fp + fn))
            Accuracy.append(accuracy)

            print(f"TP={tp}, FP={fp}, FN={fn}, TN={tn}, FPR={fpr}, TPR={tpr}")

            FPR.append(fpr)
            TPR.append(tpr)

            # Precision and Recall with division by zero check
            precision_1 = tp / (tp + fp) if (tp + fp) != 0 else 0.0
            recall_1 = tp / (tp + fn) if (tp + fn) != 0 else 0.0

            # F1 Score
            f1_total = 2 * precision_1 * recall_1 / (precision_1 + recall_1) if (precision_1 + recall_1) != 0 else 0.0

            # Generate confusion matrix
            cm = confusion_matrix(test_label, y_predict,  labels=[0, 1, 2, 3])

            print(f"Confusion Matrix: {cm}")

            y_true = []
            y_pred = []

            for i in range(4):
                for j in range(4):
                    y_true.extend([i] * cm[i][j])
                    y_pred.extend([j] * cm[i][j])

            # Now compute F1
            f1_per_class = f1_score(y_true, y_pred, average=None, labels=np.unique(y_true))
            f1_macro_mean = np.mean(f1_per_class)

            nonzero_f1 = [score for score in f1_per_class if score > 0]
            f1_macro_nonzero_mean = np.mean(nonzero_f1)

            print(f"F1 per class: {f1_per_class}")
            F1_score_formula.append(f1_macro_formula)
            F1_score_total.append(f1_total)
            F1_score_mean.append(f1_macro_mean)
            F1_score_nonzero_mean.append(f1_macro_nonzero_mean)


            with open(f"temp/userwise_result.csv", 'a', newline='') as csvfile:
                writer = csv.writer(csvfile)
                row = [s, accuracy, f1_macro_formula, f1_total, f1_macro_mean, f1_macro_nonzero_mean, tpr, fpr] + list(f1_per_class)
                writer.writerow(row)

# Compute final result
Total_Accuracy = round(statistics.mean(Accuracy), 4)
Std_Accuracy = round(statistics.stdev(Accuracy), 4)

Total_F1_scores_formula = round(statistics.mean(F1_score_formula), 4)
Std_F1_scores_formula = round(statistics.stdev(F1_score_formula), 4)

Total_F1_scores_total = round(statistics.mean(F1_score_total), 4)
Std_F1_scores_total = round(statistics.stdev(F1_score_total), 4)

Total_F1_scores_mean = round(statistics.mean(F1_score_mean), 4)
Std_F1_scores_mean = round(statistics.stdev(F1_score_mean), 4)

# Total_F1_scores_nonzero_mean = round(statistics.mean(F1_score_nonzero_mean), 4)
# Std_F1_scores_nonzero_mean = round(statistics.stdev(F1_score_nonzero_mean), 4)


Total_TPR = round(statistics.mean(TPR), 4)
Std_TPR = round(statistics.stdev(TPR), 4)

Total_FPR = round(statistics.mean(FPR), 4)
Std_FPR = round(statistics.stdev(FPR), 4)

LR = Total_TPR/ Total_FPR



with open('temp/all_result.csv', 'a', newline='') as csvfile:
    writer = csv.writer(csvfile)
    writer.writerow([Total_Accuracy, Total_F1_scores_formula , Total_F1_scores_total, Total_F1_scores_mean, Total_TPR, Total_FPR, LR, Std_Accuracy,  Std_F1_scores_formula, Std_F1_scores_total, Std_F1_scores_mean, Std_TPR, Std_FPR])





