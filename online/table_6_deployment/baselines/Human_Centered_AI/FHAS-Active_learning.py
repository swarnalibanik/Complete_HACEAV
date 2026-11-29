import os
import sys
import pandas as pd
import numpy as np
import csv
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.preprocessing import label_binarize
from sklearn.base import clone

def preprocess_df(df):
    df = df.copy()
    # Map prev_window to dummy variables consistently
    for cat in ['HH', 'HL', 'LH', 'LL']:
        df[f'pw_{cat}'] = (df['prev_window'].astype(str).str.strip().str.upper() == cat).astype(float)
    # Map Probe to integer label: HH:0, HL:1, LH:2, LL:3
    label_map = {'HH': 0, 'HL': 1, 'LH': 2, 'LL': 3}
    df['Probe_label'] = df['Probe'].astype(str).str.strip().str.upper().map(label_map)
    return df

def main():
    # Setup paths
    script_dir = os.path.dirname(os.path.abspath(__file__))
    # Base training dataset
    base_train_path = os.path.abspath(os.path.join(script_dir, "..", "..", "final metrics", "updated_v1_modified_alluser_norm_mean_normalized_allfeatures.csv"))
    # Target 12 users dataset
    target_data_path = os.path.abspath(os.path.join(script_dir, "..", "dataset", "gt_mapped.csv"))
    
    if not os.path.exists(base_train_path):
        print(f"Error: Base training file not found at {base_train_path}")
        sys.exit(1)
        
    if not os.path.exists(target_data_path):
        print(f"Error: Target data file not found at {target_data_path}")
        sys.exit(1)
        
    # Output setup
    out_dir = os.path.abspath(os.path.join(script_dir, "..", "results", "FHAS"))
    os.makedirs(out_dir, exist_ok=True)
    
    online_pred_file = os.path.join(out_dir, "online_predictions.csv")
    if os.path.exists(online_pred_file):
        os.remove(online_pred_file)
        
    # Read files
    base_df = pd.read_csv(base_train_path)
    target_df = pd.read_csv(target_data_path)
    
    # Target subject IDs (using P_id)
    subject_ids = sorted(target_df['P_id'].unique().tolist())
    
    # 1. Base Model Training
    # We train on video_flag 1 and 2 across the 30 non-target users
    base_train_slice = base_df[
        base_df['video_flag'].isin([1, 2]) & 
        (~base_df['P_id'].isin(subject_ids))
    ].copy()
    base_train_processed = preprocess_df(base_train_slice)
    
    target_features = ['Score', 'GSRmean_persen_diff', 'HRmean_persen_diff',
                       'valence_acc_video', 'arousal_acc_video',
                       'pw_HH', 'pw_HL', 'pw_LH', 'pw_LL']
                       
    X_base = base_train_processed[target_features].values
    y_base = base_train_processed['Probe_label'].values
    
    # Train the general base model
    base_model = RandomForestClassifier(n_estimators=100, random_state=42)
    base_model.fit(X_base, y_base)
    
    Acc_list, F1_list, Auc_list = [], [], []
    Total_Retrain_Probes = 0
    Total_Test_Probes = 0
    
    write_header = True
    
    for s in subject_ids:
        # Get target user data
        user_df = target_df[target_df['P_id'] == s].copy()
        
        # Clone base model and fit on base training data
        model_copy = RandomForestClassifier(n_estimators=100, random_state=42)
        model_copy.fit(X_base, y_base)
        
        # 2. Retraining Phase (video_flag 1, 2, 3, 4)
        user_X_base = X_base.copy()
        user_y_base = y_base.copy()
        for v in [1, 2, 3, 4]:
            vid_df = user_df[user_df['video_flag'] == v].sort_index().copy()
            if vid_df.empty:
                continue
                
            vid_df_processed = preprocess_df(vid_df)
            
            # Inject LL for constant baseline environment
            curr_pw = 'LL'
            probed_features = []
            probed_labels = []
                
            for i in range(len(vid_df_processed)):
                # Update features dynamically with curr_pw
                for cat in ['HH', 'HL', 'LH', 'LL']:
                    vid_df_processed.iloc[i, vid_df_processed.columns.get_loc(f'pw_{cat}')] = 1.0 if curr_pw == cat else 0.0
                    
                features = vid_df_processed[target_features].iloc[i].values
                probs = model_copy.predict_proba([features])[0]
                conf = max(probs)
                pred_idx = np.argmax(probs)
                pred_label = ['HH', 'HL', 'LH', 'LL'][pred_idx]
                true_label = vid_df_processed.iloc[i]['Probe']
                
                if conf < 0.80:
                    Total_Retrain_Probes += 1
                    # Accumulate the probed row (ground truth)
                    probed_features.append(features)
                    probed_labels.append(vid_df_processed.iloc[i]['Probe_label'])
                    curr_pw = true_label
                else:
                    curr_pw = pred_label
            
            # Retrain once at the end of the video if there were probes
            if len(probed_features) > 0:
                user_X_base = np.vstack([user_X_base] + [f.reshape(1, -1) for f in probed_features])
                user_y_base = np.concatenate([user_y_base, probed_labels])
                model_copy = RandomForestClassifier(n_estimators=100, random_state=42)
                model_copy.fit(user_X_base, user_y_base)
                    
        # 3. Testing Phase (video_flag 5, 6, 7, 8)
        y_predict_all = []
        y_probs_all = []
        test_label_all = []
        
        for v in [5, 6, 7, 8]:
            vid_df = user_df[user_df['video_flag'] == v].sort_index().copy()
            if vid_df.empty:
                continue
                
            vid_df_processed = preprocess_df(vid_df)
            
            # Inject LL for constant baseline environment
            curr_pw = 'LL'
                
            for i in range(len(vid_df_processed)):
                for cat in ['HH', 'HL', 'LH', 'LL']:
                    vid_df_processed.iloc[i, vid_df_processed.columns.get_loc(f'pw_{cat}')] = 1.0 if curr_pw == cat else 0.0
                    
                features = vid_df_processed[target_features].iloc[i].values
                probs = model_copy.predict_proba([features])[0]
                conf = max(probs)
                pred_idx = np.argmax(probs)
                pred_label = ['HH', 'HL', 'LH', 'LL'][pred_idx]
                true_label = vid_df_processed.iloc[i]['Probe']
                
                probed_val = 0
                if conf < 0.80:
                    Total_Test_Probes += 1
                    probed_val = 1
                    curr_pw = true_label
                else:
                    curr_pw = pred_label
                    
                y_predict_all.append(pred_idx)
                y_probs_all.append(probs)
                test_label_all.append(vid_df_processed.iloc[i]['Probe_label'])
                
                with open(online_pred_file, 'a', newline='') as f:
                    writer = csv.writer(f)
                    if write_header:
                        writer.writerow(['user_id', 'P_id', 'video_id', 'video_flag', 'segment_index', 'true_label', 'pred_label', 'probed', 'prob_HH', 'prob_HL', 'prob_LH', 'prob_LL'])
                        write_header = False
                    row_data = vid_df_processed.iloc[i]
                    writer.writerow([
                        int(row_data['user_id']),
                        int(row_data['P_id']),
                        int(row_data['video_id']),
                        int(row_data['video_flag']),
                        i,
                        true_label,
                        pred_label,
                        probed_val,
                        probs[0],
                        probs[1],
                        probs[2],
                        probs[3]
                    ])
                    
        # Compute user s metrics
        y_predict = np.array(y_predict_all)
        y_probs = np.array(y_probs_all)
        test_label = np.array(test_label_all)
        
        acc_s = accuracy_score(test_label, y_predict)
        present_labels = np.unique(test_label)
        f1_s = f1_score(test_label, y_predict, average='macro', labels=present_labels, zero_division=0.0)
        
        y_test_bin = label_binarize(test_label, classes=[0,1,2,3])
        try:
            valid_cols = [idx for idx in range(4) if y_test_bin[:, idx].sum() > 0]
            if len(valid_cols) > 1:
                auc_s = roc_auc_score(y_test_bin[:, valid_cols], y_probs[:, valid_cols], average='macro', multi_class='ovr')
            else:
                auc_s = 0.50
        except Exception:
            auc_s = 0.50
            
        Acc_list.append(acc_s)
        F1_list.append(f1_s)
        Auc_list.append(auc_s)
        
    # Calculate overall metrics across 12 users
    mean_acc = np.mean(Acc_list) * 100
    std_acc = np.std(Acc_list, ddof=1) if len(Acc_list) > 1 else 0.0
    mean_f1 = np.mean(F1_list) * 100
    std_f1 = np.std(F1_list, ddof=1) if len(F1_list) > 1 else 0.0
    mean_auc = np.mean(Auc_list) * 100
    std_auc = np.std(Auc_list, ddof=1) if len(Auc_list) > 1 else 0.0
    
    num_users = len(subject_ids)
    retrain_pr = float(Total_Retrain_Probes / (num_users * 4))
    test_pr = float(Total_Test_Probes / (num_users * 4))
    
    print(f"Final Statistics for FHAS:")
    print(f"Accuracy: {mean_acc:.2f} \u00b1 {std_acc:.2f}")
    print(f"F1-macro: {mean_f1:.2f} \u00b1 {std_f1:.2f}")
    print(f"AUC:      {mean_auc:.2f} \u00b1 {std_auc:.2f}")
    print(f"PR Retrain: {retrain_pr:.4f}, PR Test: {test_pr:.4f}")
    
    # Save overall summary results to results/FHAS/result.csv
    result_csv = os.path.join(out_dir, "result.csv")
    with open(result_csv, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(['Total_Accuracy(%)', 'std_accuracy', 'Total_F1_scores_macro(%)', 'std_f1_macro', 'Total_Mean_AUC(%)', 'std_AUC'])
        writer.writerow([mean_acc, std_acc, mean_f1, std_f1, mean_auc, std_auc])
        
    # Save overall summary results to temp/FHAS_all_12_result.csv
    temp_out_path = os.path.abspath(os.path.join(script_dir, "..", "temp", "FHAS_all_12_result.csv"))
    os.makedirs(os.path.dirname(temp_out_path), exist_ok=True)
    with open(temp_out_path, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(['Mean_Acc', 'Std_Acc', 'Mean_F1', 'Std_F1', 'Mean_AUC', 'Std_AUC', 'Probing_Rate', 'Test_Probing_Rate'])
        writer.writerow([mean_acc / 100.0, std_acc / 100.0, mean_f1 / 100.0, std_f1 / 100.0, mean_auc / 100.0, std_auc / 100.0, retrain_pr, test_pr])

if __name__ == "__main__":
    main()
