# Load data
data = pd.read_csv('datasets/updated_modified_alluser_norm_mean_normalized_allfeatures.csv')

# Feature selection
features = ['Score', 'GSRmean_persen_diff', 'HRmean_persen_diff', 'valence_acc_video',
            'arousal_acc_video', 'prev_window', 'P_id', 'video_flag', 'Probe']
ds = data[features].copy()

# Encode labels
ds['Probe'] = pd.Categorical(ds['Probe']).codes

# Config
v_flag = [7, 8]
seed_value = 42
random.seed(seed_value)
subject_ids = np.unique(ds['P_id'])
n_classes = 4

# Collect metrics
all_macro_f1 = []
all_micro_f1 = []
all_accuracy = []
all_tpr = []
all_fpr = []

# Optional: clear previous results
with open("Random_classwise_result.csv", 'w', newline='') as csvfile:
    writer = csv.writer(csvfile)
    writer.writerow(['Subject', 'Class', 'Accuracy', 'F1', 'TPR', 'FPR'])

# 20 Iterations
for i in range(1, 21):
    iteration_macro_f1 = []
    iteration_micro_f1 = []
    iteration_accuracy = []
    iteration_tpr = []
    iteration_fpr = []

    for s in subject_ids:
        for v in v_flag:
            subset = ds[(ds['P_id'] == s) & (ds['video_flag'] == v)].copy()
            if len(subset) == 0:
                continue

            # Random predictions
            y_true = subset['Probe'].values
            y_pred = random.choices(range(n_classes), k=len(subset))

            # Store for global confusion matrix if needed
            cm = confusion_matrix(y_true, y_pred, labels=list(range(n_classes)))

            # Overall metrics
            macro_f1 = f1_score(y_true, y_pred, average='macro')
            micro_f1 = f1_score(y_true, y_pred, average='micro')
            accuracy = accuracy_score(y_true, y_pred)

            iteration_macro_f1.append(macro_f1)
            iteration_micro_f1.append(micro_f1)
            iteration_accuracy.append(accuracy)

            # Per-class TPR, FPR, F1, Accuracy
            tp = fp = fn = tn = 0
            for class_label in range(n_classes):
                tp1 = np.sum((np.array(y_pred) == class_label) & (y_true == class_label))
                fp1 = np.sum((np.array(y_pred) == class_label) & (y_true != class_label))
                fn1 = np.sum((np.array(y_pred) != class_label) & (y_true == class_label))
                tn1 = np.sum((np.array(y_pred) != class_label) & (y_true != class_label))

                fpr1 = fp1 / (fp1 + tn1) if (fp1 + tn1) != 0 else 0.0
                tpr1 = tp1 / (tp1 + fn1) if (tp1 + fn1) != 0 else 0.0
                acc1 = (tp1 + tn1) / (tp1 + tn1 + fp1 + fn1) if (tp1 + tn1 + fp1 + fn1) != 0 else 0.0

                precision = tp1 / (tp1 + fp1) if (tp1 + fp1) != 0 else 0.0
                recall = tp1 / (tp1 + fn1) if (tp1 + fn1) != 0 else 0.0
                f1 = 2 * precision * recall / (precision + recall) if (precision + recall) != 0 else 0.0

                with open("Random_classwise_result.csv", 'a', newline='') as csvfile:
                    writer = csv.writer(csvfile)
                    writer.writerow([s, class_label, acc1, f1, tpr1, fpr1])

                # Accumulate for overall TPR/FPR
                tp += tp1
                fp += fp1
                fn += fn1
                tn += tn1   

            tpr_total = tp / (tp + fn) if (tp + fn) != 0 else 0.0
            fpr_total = fp / (fp + tn) if (fp + tn) != 0 else 0.0

            iteration_tpr.append(tpr_total)
            iteration_fpr.append(fpr_total)

    # Append mean of this iteration
    all_macro_f1.append(statistics.mean(iteration_macro_f1))
    all_micro_f1.append(statistics.mean(iteration_micro_f1))
    all_accuracy.append(statistics.mean(iteration_accuracy))
    all_tpr.append(statistics.mean(iteration_tpr))
    all_fpr.append(statistics.mean(iteration_fpr))

# === Final Output ===
print("===============================================")
print("Macro F1: Mean = {:.4f}, STD = {:.4f}".format(statistics.mean(all_macro_f1), statistics.stdev(all_macro_f1)))
print("Micro F1: Mean = {:.4f}, STD = {:.4f}".format(statistics.mean(all_micro_f1), statistics.stdev(all_micro_f1)))
print("Accuracy: Mean = {:.4f}, STD = {:.4f}".format(statistics.mean(all_accuracy), statistics.stdev(all_accuracy)))
print("TPR: Mean = {:.4f}, STD = {:.4f}".format(statistics.mean(all_tpr), statistics.stdev(all_tpr)))
print("FPR: Mean = {:.4f}, STD = {:.4f}".format(statistics.mean(all_fpr), statistics.stdev(all_fpr)))

print("===============================================")

# Write final results to CSV
final_result_path = "Random_overall_result.csv"
with open(final_result_path, 'w', newline='') as csvfile:
    writer = csv.writer(csvfile)
    writer.writerow(['Metric', 'Mean', 'Standard Deviation'])
    writer.writerow(['Macro F1', round(statistics.mean(all_macro_f1), 4), round(statistics.stdev(all_macro_f1), 4)])
    writer.writerow(['Micro F1', round(statistics.mean(all_micro_f1), 4), round(statistics.stdev(all_micro_f1), 4)])
    writer.writerow(['Accuracy', round(statistics.mean(all_accuracy), 4), round(statistics.stdev(all_accuracy), 4)])
    writer.writerow(['TPR', round(statistics.mean(all_tpr), 4), round(statistics.stdev(all_tpr), 4)])
    writer.writerow(['FPR', round(statistics.mean(all_fpr), 4), round(statistics.stdev(all_fpr), 4)])

print(f"Final aggregated results written to {final_result_path}")
