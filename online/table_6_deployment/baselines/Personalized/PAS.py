import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
import os
import sys
import csv

def evaluate_pas(data_path, out_path):
    df = pd.read_csv(data_path)
    
    # Standard mapping: HH:0, HL:1, LH:2, LL:3
    label_map = {'HH': 0, 'HL': 1, 'LH': 2, 'LL': 3}
    idx_to_class = {0: 'HH', 1: 'HL', 2: 'LH', 3: 'LL'}
    
    pids = sorted(df['P_id'].unique().tolist())
    
    # Absolute paths setup
    script_dir = os.path.dirname(os.path.abspath(__file__))
    out_dir = os.path.abspath(os.path.join(script_dir, "..", "results", "PAS"))
    os.makedirs(out_dir, exist_ok=True)
    
    online_pred_file = os.path.join(out_dir, "online_predictions.csv")
    if os.path.exists(online_pred_file):
        os.remove(online_pred_file)
        
    for f in ["classwise_result.csv", "userwise_result.csv", "result.csv"]:
        fp = os.path.join(out_dir, f)
        if os.path.exists(fp):
            os.remove(fp)
            
    write_header = True
    
    Acc_list, F1_list, Auc_list = [], [], []
    
    for s in pids:
        # Split per user: training = vids 1-4, testing = vids 5-8
        train_df = df[(df['P_id'] == s) & (df['video_flag'].isin([1, 2, 3, 4]))].copy()
        test_df = df[(df['P_id'] == s) & (df['video_flag'].isin([5, 6, 7, 8]))].copy()
        
        if train_df.empty or test_df.empty:
            continue
            
        # Map categorical variables in training
        train_df['prev_window'] = train_df['prev_window'].map(label_map)
        train_df['Probe'] = train_df['Probe'].map(label_map)
        
        # Features
        feature_cols = ['Score', 'GSRmean_persen_diff', 'HRmean_persen_diff', 'valence_acc_video', 'arousal_acc_video', 'prev_window']
        X_train = train_df[feature_cols].copy()
        y_train = train_df['Probe'].copy()
        
        # Fit Random Forest Classifier
        model = RandomForestClassifier(random_state=42)
        model.fit(X_train.values, y_train)
        
        test_data_sorted = test_df.sort_index()
        
        y_predict_all = []
        y_probs_all = []
        test_label_all = []
        
        test_vids = sorted(test_data_sorted['video_flag'].unique())
        
        for vid in test_vids:
            df_vid = test_data_sorted[test_data_sorted['video_flag'] == vid].copy()
            
            # PAS predicts with injected LL state
            prev_window_val = 3 # LL
                
            for i in range(len(df_vid)):
                row = df_vid.iloc[i].copy()
                
                # Replace prev_window with the simulated state
                row['prev_window'] = prev_window_val
                
                # Extract features for prediction
                feat = np.array([row[c] for c in feature_cols]).reshape(1, -1)
                
                # Predict probabilities
                raw_probs = model.predict_proba(feat)[0]
                
                # Map to standard 4-class probabilities
                y_prob = [0.0, 0.0, 0.0, 0.0]
                for idx, class_val in enumerate(model.classes_):
                    y_prob[class_val] = raw_probs[idx]
                    
                # Predict class with highest probability
                pred_cls = int(np.argmax(y_prob))
                
                target_cls = label_map[row['Probe']]
                
                y_predict_all.append(pred_cls)
                y_probs_all.append(y_prob)
                test_label_all.append(target_cls)
                
                with open(online_pred_file, 'a', newline='') as f:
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
                        idx_to_class[target_cls],
                        idx_to_class[pred_cls],
                        0, # probed is always 0
                        y_prob[0],
                        y_prob[1],
                        y_prob[2],
                        y_prob[3]
                    ])
                    
                prev_window_val = pred_cls
                
        # Compute user s metrics
        y_predict = np.array(y_predict_all)
        y_probs = np.array(y_probs_all)
        test_label = np.array(test_label_all)
        
        acc_s = accuracy_score(test_label, y_predict)
        f1_s = f1_score(test_label, y_predict, average='macro', zero_division=0.0)
        
        y_test_dummies = pd.get_dummies(pd.Categorical(test_label, categories=[0, 1, 2, 3]), prefix='Probe')
        try:
            user_auc_list = []
            for class_idx in range(4):
                y_true_c = y_test_dummies.iloc[:, class_idx].values
                if len(np.unique(y_true_c)) > 1:
                    y_prob_c = y_probs[:, class_idx]
                    from sklearn.metrics import roc_auc_score as _roc_auc_score
                    user_auc_list.append(_roc_auc_score(y_true_c, y_prob_c))
            auc_s = np.mean(user_auc_list) if len(user_auc_list) > 0 else 0.50
        except Exception:
            auc_s = 0.50
            
        Acc_list.append(acc_s)
        F1_list.append(f1_s)
        Auc_list.append(auc_s)
        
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
            f1_c = 2 * precision * recall / (precision + recall) if (precision + recall) != 0 else 0.0

            classwise_f = os.path.join(out_dir, "classwise_result.csv")
            with open(classwise_f, 'a', newline='') as csvfile:
                writer = csv.writer(csvfile)
                writer.writerow([s, class_label, accuracy1, f1_c, tpr1, fpr1])

        # Write user s to userwise_result.csv
        fpr_s = fp / (fp + tn) if (fp + tn) != 0 else 0.0
        tpr_s = tp / (tp + fn) if (tp + fn) != 0 else 0.0
        precision_s = tp / (tp + fp) if (tp + fp) != 0 else 0.0
        recall_s = tp / (tp + fn) if (tp + fn) != 0 else 0.0
        f1_tot_s = 2 * precision_s * recall_s / (precision_s + recall_s) if (precision_s + recall_s) != 0 else 0.0
        
        from sklearn.metrics import confusion_matrix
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
            row = [s, acc_s, f1_s, f1_tot_s, f1_macro_mean, f1_macro_nonzero_mean, tpr_s, fpr_s] + list(f1_per_class)
            writer.writerow(row)
            
    # Calculate overall metrics
    mean_acc = np.mean(Acc_list) * 100
    std_acc = np.std(Acc_list, ddof=1) if len(Acc_list) > 1 else 0.0
    mean_f1 = np.mean(F1_list) * 100
    std_f1 = np.std(F1_list, ddof=1) if len(F1_list) > 1 else 0.0
    mean_auc = np.mean(Auc_list) * 100
    std_auc = np.std(Auc_list, ddof=1) if len(Auc_list) > 1 else 0.0
    
    p_rate = 0.0
    
    print(f"Final Statistics for PAS:")
    print(f"Accuracy: {mean_acc:.2f} \u00b1 {std_acc:.2f}")
    print(f"F1-macro: {mean_f1:.2f} \u00b1 {std_f1:.2f}")
    print(f"AUC:      {mean_auc:.2f} \u00b1 {std_auc:.2f}")
    
    # Save overall summary results to results/PAS/result.csv
    result_csv = os.path.join(out_dir, "result.csv")
    with open(result_csv, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(['Total_Accuracy(%)', 'std_accuracy', 'Total_F1_scores_macro(%)', 'std_f1_macro','Total_Mean_AUC(%)','std_AUC'])
        writer.writerow([mean_acc, std_acc, mean_f1, std_f1, mean_auc, std_auc])
        
    # Save overall summary results to temp/PAS_result.csv
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(['Mean_Acc', 'Std_Acc', 'Mean_F1', 'Std_F1', 'Mean_AUC', 'Std_AUC', 'Probing_Rate'])
        writer.writerow([mean_acc / 100.0, std_acc / 100.0, mean_f1 / 100.0, std_f1 / 100.0, mean_auc / 100.0, std_auc / 100.0, p_rate])

if __name__ == "__main__":
    input_file = sys.argv[1] if len(sys.argv) > 1 else "dataset/combined_all_12.csv"
    output_file = sys.argv[2] if len(sys.argv) > 2 else "temp/PAS_result.csv"
    evaluate_pas(input_file, output_file)
