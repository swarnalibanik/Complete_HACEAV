import pandas as pd
import numpy as np

# Load data
df = pd.read_csv("allfeatures.csv")

# Select relevant columns
data = df[['Score', 'GSRmean_persen_diff', 'HRmean_persen_diff', 'valence_acc_video',
           'arousal_acc_video', 'prev_window', 'P_id', 'Probe', 'video_flag']]

data['prev_window'] = pd.Categorical(data['prev_window']).codes
data['Probe'] = pd.Categorical(data['Probe']).codes  # Now Probe will have integer labels like 0,1,2,3
Accuracy, F1_score, TPR, FPR, total_Probe = [], [], [], [], []
F1_score_formula , F1_score_total, F1_score_mean, F1_score_nonzero_mean = [], [], [], []
subject_ids = list(range(1, 43))

for s in subject_ids:
            # max_class_list = [] 
            user_data = data[(data['P_id'] == s) & (data["video_flag"].isin([1,2,3,4,5,6]))]
            probe_counts = user_data['Probe'].value_counts()
            # print(s,probe_counts)
        
            # Print the max class count for the user
            max_class = probe_counts.idxmax()  # Class with the highest count
            max_count = probe_counts[max_class]
            # max_class_list.append(max_class)
            # print(f"User {s}: Max class = {max_class} with count = {max_count}")
            
            selected_test_user = data[(data['P_id'] == s) & (data["video_flag"].isin([7, 8]))]
            test_label = selected_test_user['Probe']
            y_predict = [max_class] * len(test_label)
            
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
                
                with open(f"video_result/MRQclasswise_result.csv", 'a', newline='') as csvfile:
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
                        
        
            with open(f"video_result/MRQuserwise_result.csv", 'a', newline='') as csvfile:
                writer = csv.writer(csvfile)
                row = [s, accuracy, f1_macro_formula, f1_total, f1_macro_mean, f1_macro_nonzero_mean, tpr, fpr] + list(f1_per_class)
                writer.writerow(row)
        
# Compute final result
Total_Accuracy = round(statistics.mean(Accuracy), 4)
Std_Accuracy = round(statistics.stdev(Accuracy), 4)
        
Total_F1_scores_formula = round(statistics.mean(F1_score_formula), 4)
Std_F1_scores_formula = round(statistics.stdev(F1_score_formula), 4)
        
# Total_F1_scores_total = round(statistics.mean(F1_score_total), 4)
# Std_F1_scores_total = round(statistics.stdev(F1_score_total), 4)
        
Total_F1_scores_mean = round(statistics.mean(F1_score_mean), 4)
Std_F1_scores_mean = round(statistics.stdev(F1_score_mean), 4)
        
# Total_F1_scores_nonzero_mean = round(statistics.mean(F1_score_nonzero_mean), 4)
# Std_F1_scores_nonzero_mean = round(statistics.stdev(F1_score_nonzero_mean), 4)

        
Total_TPR = round(statistics.mean(TPR), 4)
Std_TPR = round(statistics.stdev(TPR), 4)
        
Total_FPR = round(statistics.mean(FPR), 4)
Std_FPR = round(statistics.stdev(FPR), 4)
        
        
                
with open('video_result/MRQall_result.csv', 'a', newline='') as csvfile:
    writer = csv.writer(csvfile)
    writer.writerow([Total_Accuracy, Total_F1_scores_formula , Total_F1_scores_mean ,  Total_TPR, Total_FPR, Std_Accuracy,  Std_F1_scores_formula, Std_F1_scores_mean,Std_TPR, Std_FPR])
          
      
