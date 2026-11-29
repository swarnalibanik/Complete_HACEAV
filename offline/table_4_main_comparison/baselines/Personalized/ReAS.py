import pandas as pd
import numpy as np
import csv
import os

# Load data
data = pd.read_csv('datasets/2_updated_modified_alluser_norm_mean_normalized_allfeatures.csv')

# Feature selection
features = ['Score', 'GSRmean_persen_diff', 'HRmean_persen_diff', 'valence_acc_video',
            'arousal_acc_video', 'prev_window', 'P_id', 'video_flag', 'Probe']
ds = data[features].copy()

# Encode the 'probe' column as categorical codes
# ds['probe'] = pd.Categorical(ds['Probe']).codes

# Get unique subject IDs
subject_ids = np.unique(ds['P_id'])

# Ensure output directories exist
os.makedirs('temp', exist_ok=True)

# Clear previous results
with open("Resp_classwise_result.csv", 'w', newline='') as csvfile:
    writer = csv.writer(csvfile)
    writer.writerow(['Subject', 'Class', 'Accuracy', 'F1', 'TPR', 'FPR'])

# Clear previous per-user prediction summary
with open('temp/Resptest_user_wise.csv', 'w') as f:
    f.write("Subject,Predicted_Probes,Prediction_Rate\n")

no_probes = []
first_user = True

for s in subject_ids:
    # Select training data for threshold calculation
    users_data = ds[(ds["P_id"] == s) & (ds["video_flag"].isin([1, 2, 3, 4, 5, 6]))]
    
    if users_data.empty:
        continue

    max_gsr = users_data['GSRmean_persen_diff'].max()
    min_gsr = users_data['GSRmean_persen_diff'].min()
    threshold = min_gsr + (max_gsr * 0.0001)

    # Select test data for prediction
    test_userdata = ds[(ds['P_id'] == s) & (ds["video_flag"].isin([7, 8]))].copy()
    
    if test_userdata.empty:
        continue

    y_true = test_userdata['Probe'].values
    gsr_values = test_userdata['GSRmean_persen_diff'].values

    # Predict using threshold
    y_pred = (gsr_values >= threshold).astype(int)

    n_probes = y_pred.sum()
    no_probes.append(n_probes)
    print(f"User {s}: Number of predicted probes = {n_probes}")

    p_rate = float(n_probes) / len(y_pred)
    temp_s = [s] * len(y_true)

    # Save individual predictions
    new_test = pd.DataFrame({
        'User': temp_s,
        'actual_label': y_true,
        'pred_label': y_pred
    })

    new_test.to_csv("temp/Resptest.csv", mode='a', index=False, header=first_user)
    first_user = False

    # Save per-user summary
    try:
        with open('temp/Resptest_user_wise.csv', 'a') as out_file:
            out_file.write(f"{s},{n_probes},{p_rate:.2f}\n")
    except Exception as e:
        print(f"Error occurred while writing to the file for user {s}: {e}")

#=================================================================================================================================================================
import pandas as pd

# Read input CSV
df = pd.read_csv("temp/Resptest.csv")
subject_id = list(range(1, 43))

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
new_df.to_csv("temp/Resp_new_test.csv", index=False)

#=================================================================================================================================================================

import pandas as pd
import numpy as np
import csv

# Load data
df = pd.read_csv("temp/Resp_new_test.csv")

# Select relevant columns
data = df[['actual_label', 'generate_label', 'User']]

data['actual_label'] = pd.Categorical(data['actual_label']).codes
data['generate_label'] = pd.Categorical(data['generate_label']).codes  
Accuracy, F1_score, TPR, FPR, total_Probe = [], [], [], [], []
F1_score_formula , F1_score_total, F1_score_mean, F1_score_nonzero_mean = [], [], [], []
subject_ids = list(range(1, 43))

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
                
                with open(f"temp/Respclasswise_result.csv", 'a', newline='') as csvfile:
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
                        
        
            with open(f"temp/Respuserwise_result.csv", 'a', newline='') as csvfile:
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
        
Total_F1_scores_nonzero_mean = round(statistics.mean(F1_score_nonzero_mean), 4)
Std_F1_scores_nonzero_mean = round(statistics.stdev(F1_score_nonzero_mean), 4)

        
Total_TPR = round(statistics.mean(TPR), 4)
Std_TPR = round(statistics.stdev(TPR), 4)
        
Total_FPR = round(statistics.mean(FPR), 4)
Std_FPR = round(statistics.stdev(FPR), 4)

LR = Total_TPR/ Total_FPR
        
        
                
with open('temp/Respall_result.csv', 'a', newline='') as csvfile:
    writer = csv.writer(csvfile)
    writer.writerow([Total_Accuracy, Total_F1_scores_formula , Total_F1_scores_total, Total_F1_scores_mean , Total_F1_scores_nonzero_mean, Total_TPR, Total_FPR, LR, Std_Accuracy,  Std_F1_scores_formula, Std_F1_scores_total, Std_F1_scores_mean,Std_F1_scores_nonzero_mean, Std_TPR, Std_FPR])


