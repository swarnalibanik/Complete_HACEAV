def create_dataset(dataset, look_back=1):
    dataX, dataY = [], []
    for i in range(len(dataset) - look_back + 1):
        a = dataset[i:(i + look_back), 0:9]
        dataX.append(a)
        label_vector = dataset[i + look_back - 1, 9:13]
        dataY.append(label_vector)
    return np.array(dataX), np.array(dataY)

from keras.layers import SimpleRNN
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.layers import Conv1D, MaxPooling1D, Flatten, GRU
def model_train(training_data, look_back):
    # Create sequences and one-hot labels
    trainX, trainY = create_dataset(training_data, look_back)
    print("Shape after reshaping:", trainX.shape, trainY.shape)  # e.g., (2498, 20, 9), (2498, 4)

    # Ensure correct dtype
    trainX = trainX.astype('float32')
    trainY = trainY.astype('float32')  # must remain float if one-hot

    # Extract input shape
    n_timesteps, n_features = trainX.shape[1], trainX.shape[2]


    #CNN
    model = Sequential()
    model.add(Conv1D(filters=5, kernel_size=2, activation='relu', input_shape=(n_timesteps, n_features)))
    model.add(MaxPooling1D(pool_size=2))
    model.add(Flatten())
    model.add(Dense(4, activation='softmax'))

    #RNN
    # model = Sequential()
    # model.add(SimpleRNN(5, input_shape=(n_timesteps, n_features)))
    # model.add(Dense(4, activation='softmax'))

    # #GRU
    # model = Sequential()
    # model.add(GRU(5, input_shape=(n_timesteps, n_features)))
    # model.add(Dense(4, activation='softmax'))


    model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])
    # model.compile(
    #     loss='categorical_crossentropy',
    #     optimizer=Adam(),
    #     metrics=['accuracy']
    # )

    model.fit(trainX, trainY, epochs=10, batch_size=32, verbose=0)

    print("Training done")
    return model


def evaluate_and_retrain(model_retrained, user_data, T, selected_training_data, look_back):
    probe_count = 0
    threshold = T
    confidence_scores = []

    for i in range(len(user_data) - look_back - 1):  # -1 to update next row
        # Get test window
        retrain_test_data = user_data[i:i + look_back]

        # Prepare testX and testY
        testX, testY = create_dataset(retrain_test_data, look_back)
        testX = np.array(testX).astype(np.float32)

        # Shape should be (1, look_back, features)
        testX = testX.reshape((1, testX.shape[1], testX.shape[2]))

        # Predict
        y_pred_probs = model_retrained.predict(testX, verbose=0)
        max_conf = np.max(y_pred_probs)
        confidence_scores.append(max_conf)

        predicted_class = np.argmax(y_pred_probs[0])

        print(f"Model prediction: {y_pred_probs}, Max confidence: {max_conf:.4f}")

        if max_conf >= threshold:
            print("→ Confidence sufficient.")

            if (i + 1) < len(user_data):
                print(f"Updating label at row {i+1} from {user_data[i+1, 5:9]}")
                # One-hot encode predicted class
                one_hot_label = np.zeros(4, dtype=int)
                one_hot_label[predicted_class] = True
                user_data[i + 1, 5:9] = one_hot_label
                print(f"Updated label at row {i+1} to {user_data[i+1, 5:9]}")

        else:
            print("→ Confidence below threshold. Retraining...")
            probe_count += 1

            # Add current window to training data
            selected_training_data = np.concatenate([selected_training_data, retrain_test_data])
            model_retrained = model_train(selected_training_data, look_back)

    print(f"Total retrains (probes): {probe_count}")
    return probe_count, model_retrained, confidence_scores

# Load data
df = pd.read_csv("datasets/updated_modified_alluser_norm_mean_normalized_allfeatures.csv")
data = df[['Score','GSRmean_persen_diff','HRmean_persen_diff','valence_acc_video',
           'arousal_acc_video','prev_window','P_id','Probe','video_flag']]

# data['prev_window'] = pd.Categorical(data['prev_window']).codes
target_features = ['Score', 'GSRmean_persen_diff', 'HRmean_persen_diff',
                   'valence_acc_video', 'arousal_acc_video',
                   'pw_HH', 'pw_HL', 'pw_LH', 'pw_LL',
                   'probe_HH', 'probe_HL', 'probe_LH', 'probe_LL']


pw_onehot = pd.get_dummies(data['prev_window'], prefix='pw')
probe_onehot = pd.get_dummies(data['Probe'], prefix='probe')
data = pd.concat([data.drop(['prev_window', 'Probe'], axis=1), pw_onehot, probe_onehot], axis=1)


# data['prev_window'] = pd.Categorical(data['prev_window']).codes
# data['Probe'] = pd.Categorical(data['Probe']).codes
subject_ids = list(range(1, 43))
train_test_subject_ids = list(range(1, 43))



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

    threshold = [0.60]
    look_backs = [20]

    for look_back in look_backs:
        for T in threshold:

            Accuracy, F1_score, TPR, FPR, total_Probe,total_test_probe = [], [], [], [], [], []
            F1_score_formula , F1_score_total, F1_score_mean, F1_score_nonzero_mean = [], [], [], []

            # Seed sample for training
            training_data = training_dataset[target_features].values
            lstm_model = model_train (training_data, look_back)

            # Model Retraining
            confidence_dict = {}
            test_confidence_dict = {}
            first_user = True
            for s in subject_ids:
                model_copy = None
                                    # Clone model architecture
                model_copy = clone_model(lstm_model)

                # Build the model with the same input shape
                model_copy.build(input_shape=lstm_model.input_shape)

                # Copy weights
                model_copy.set_weights(lstm_model.get_weights())

                # Compile again using same settings
                model_copy.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

                for v in Number_of_retraining_videos:
                    selected_retrain_user = retraining_dataset[((retraining_dataset['P_id'] == s) & (retraining_dataset['video_flag'] == v))]

                    retraining_user_data = selected_retrain_user[target_features].values
                    print("Retrain start")


                    probe_count,updated_model_copy, confidence = evaluate_and_retrain(model_copy, retraining_user_data,T,training_data, look_back)
                    model_copy = updated_model_copy

                    with open(f"RNN/{T}_userwise_probe.csv", 'a', newline='') as csvfile:
                        writer = csv.writer(csvfile)
                        writer.writerow([s, v, probe_count])

                    total_Probe.append(probe_count)


                    key = f"Sub{s}_Vid{v}"
                    confidence_dict[key] = confidence

                # After loop: convert dict to DataFrame
                df_conf = pd.DataFrame(dict([(k, pd.Series(v)) for k, v in confidence_dict.items()]))

                # Save to CSV
                df_conf.to_csv(f"RNN/{T}_all_confidences.csv", index=False)


                #Evaluate the moidel
                test_probe_count = 0
                user_Accuracy ,user_TPR ,user_FPR,user_F1_score_formula, user_F1_score_total, user_F1_score_mean, userwise_test_probe = [], [], [], [], [], [], []

                for v in Number_of_test_videos:
                    selected_test_user = test_dataset[(test_dataset['P_id'] == s) & (test_dataset['video_flag'] == v)]
                    test_data = selected_test_user[target_features].values.copy()

                    testX, testY = create_dataset(test_data, look_back)
                    testX = np.array(testX).astype(np.float32)
                    test_labels_actual = testY
                    pred_labels = []

                    for i in range(len(testX)):
                        input_seq = np.expand_dims(testX[i], axis=0)
                        y_pred = updated_model_copy.predict(input_seq, verbose=0)
                        max_conf = np.max(y_pred)
                        pred_class = np.argmax(y_pred)

                        pred_labels.append(pred_class)

                        true_class = np.argmax(testY[i])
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

                    # --- METRICS CALCULATION ---#
                    test_label =  np.argmax(np.array(test_labels_actual), axis=1)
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

                        with open(f"RNN/test/{T}_test_classwise_result.csv", 'a', newline='') as csvfile:
                            writer = csv.writer(csvfile)
                            writer.writerow([s, v, class_label, accuracy1, f1, tpr1, fpr1])


                    with open(f"RNN/test/{T}_userwise_test_probe.csv", 'a', newline='') as csvfile:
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

                    with open(f"RNN/test/{T}_test_userAndvideowise_result.csv", 'a', newline='') as csvfile:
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

                with open(f"RNN/test/{T}_test_userwise_result.csv", 'a', newline='') as csvfile:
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

            # Total_F1_scores_nonzero_mean = round(statistics.mean(F1_score_nonzero_mean), 4)
            # # Std_F1_scores_nonzero_mean = round(statistics.stdev(F1_score_nonzero_mean), 4)
            #
            # if isinstance(F1_score_nonzero_mean, list) and len(F1_score_nonzero_mean) > 1:
            #     Std_F1_scores_nonzero_mean = round(statistics.stdev(F1_score_nonzero_mean), 4)
            # else:
            #     Std_F1_scores_nonzero_mean = 0.0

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

            csv_path = 'RNN/test/all_result.csv'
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
                        # 'Total_F1_scores_nonzero_mean',
                        'Total_TPR', 'Total_FPR', 'LR+',
                        'Std_Accuracy',
                        'Std_F1_scores_formula', 'Std_F1_scores_total',
                        'Std_F1_scores_mean',
                        # 'Std_F1_scores_nonzero_mean',
                        'std_TPR', 'std_FPR'
                    ])
                writer.writerow([
                    T, total, Probing_rate,
                    test_probe_count_total, test_Probing_rate,
                    Total_Accuracy,
                    Total_F1_scores_formula,
                    Total_F1_scores_total,
                    Total_F1_scores_mean,
                    # Total_F1_scores_nonzero_mean,
                    Total_TPR, Total_FPR, LR,
                    Std_Accuracy,
                    Std_F1_scores_formula, Std_F1_scores_total,
                    Std_F1_scores_mean,
                    # Std_F1_scores_nonzero_mean,
                    Std_TPR, Std_FPR
                ])
