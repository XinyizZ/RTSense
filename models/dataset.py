def target_subject(target_subj):
    file_path = './full_data_0307.h5'
    fabric_data = []
    angle_data = []
    task_data = []
    trial_data = []
    with h5py.File(f'./RTSense major reattach.h5', 'r') as f:
        subj = target_subj
        
        ori_cali_max_l, ori_cali_min_l, ori_angle_max_l, ori_angle_min_l = get_cali_data(subj, side='L')
        ori_cali_max_r, ori_cali_min_r, ori_angle_max_r, ori_angle_min_r = get_cali_data(subj, side='R')
        fabric_max = np.array([ori_cali_max_l, ori_cali_max_r])
        fabric_min = np.array([ori_cali_min_l, ori_cali_min_r])
        angle_max = np.array([ori_angle_max_l, ori_angle_max_r])
        angle_min = np.array([ori_angle_min_l, ori_angle_min_r])

        dj_flag = False
        for i in range(len(task_list)):
            if task_list[i] == 'CALI':
                continue
            for j in range(len(trial_list)):
                subj, task, trial = subj, task_list[i], trial_list[j]
                target_path = f"{subj}/{task}/{trial}/{'ble'}"
                filename = subj + '_' + task_list[i] + '_' + trial_list[j]
                if target_path not in f:
                    continue
 
                cali_fabric_min = fabric_min
                cali_fabric_max = fabric_max
                cali_angle_min = angle_min
                cali_angle_max = angle_max


                if task == 'DJ':
                    ble1_data = f[subj][task_list[i]][trial_list[j]]['ble']['ble1_data'][:]
                    ble2_data = f[subj][task_list[i]][trial_list[j]]['ble']['ble2_data'][:]
                    fe_l = f[subj][task_list[i]][trial_list[j]]['ik_l']['knee_angle_l'][:]
                    fe_r = f[subj][task_list[i]][trial_list[j]]['ik_r']['knee_angle_r'][:]
                    add_l = f[subj][task_list[i]][trial_list[j]]['ik_l']['knee_add_l'][:]
                    add_r = f[subj][task_list[i]][trial_list[j]]['ik_r']['knee_add_r'][:]
                    rot_l = f[subj][task_list[i]][trial_list[j]]['ik_l']['knee_rot_l'][:]
                    rot_r = f[subj][task_list[i]][trial_list[j]]['ik_r']['knee_rot_r'][:]

                    CL_l = ((ble1_data[0, :, 1] - cali_fabric_min[0, 0]) * (cali_angle_max[0] - cali_angle_min[0]) / (cali_fabric_max[0, 0] - cali_fabric_min[0, 0]) + cali_angle_min[0])/120
                    CN_l = ((ble1_data[1, :, 1] - cali_fabric_min[0, 1]) * (cali_angle_max[0] - cali_angle_min[0]) / (cali_fabric_max[0, 1] - cali_fabric_min[0, 1]) + cali_angle_min[0])/120
                    CM_l = ((ble1_data[2, :, 1] - cali_fabric_min[0, 2]) * (cali_angle_max[0] - cali_angle_min[0]) / (cali_fabric_max[0, 2] - cali_fabric_min[0, 2]) + cali_angle_min[0])/120
                    CL_r = ((ble2_data[2, :, 1] - cali_fabric_min[1, 2]) * (cali_angle_max[1] - cali_angle_min[1]) / (cali_fabric_max[1, 2] - cali_fabric_min[1, 2]) + cali_angle_min[1])/120
                    CN_r = ((ble2_data[1, :, 1] - cali_fabric_min[1, 1]) * (cali_angle_max[1] - cali_angle_min[1]) / (cali_fabric_max[1, 1] - cali_fabric_min[1, 1]) + cali_angle_min[1])/120
                    CM_r = ((ble2_data[0, :, 1] - cali_fabric_min[1, 0]) * (cali_angle_max[1] - cali_angle_min[1]) / (cali_fabric_max[1, 0] - cali_fabric_min[1, 0]) + cali_angle_min[1])/120

                elif task[2] =='L':
                    ble1_data = f[subj][task_list[i]][trial_list[j]]['ble']['ble1_data'][:]
                    fe_l = f[subj][task_list[i]][trial_list[j]]['ik_l']['knee_angle_l'][:]
                    add_l = f[subj][task_list[i]][trial_list[j]]['ik_l']['knee_add_l'][:]
                    rot_l = f[subj][task_list[i]][trial_list[j]]['ik_l']['knee_rot_l'][:]
                    
                    CL_l = ((ble1_data[0, :, 1] - cali_fabric_min[0, 0]) * (cali_angle_max[0] - cali_angle_min[0]) / (cali_fabric_max[0, 0] - cali_fabric_min[0, 0]) + cali_angle_min[0])/120
                    CN_l = ((ble1_data[1, :, 1] - cali_fabric_min[0, 1]) * (cali_angle_max[0] - cali_angle_min[0]) / (cali_fabric_max[0, 1] - cali_fabric_min[0, 1]) + cali_angle_min[0])/120
                    CM_l = ((ble1_data[2, :, 1] - cali_fabric_min[0, 2]) * (cali_angle_max[0] - cali_angle_min[0]) / (cali_fabric_max[0, 2] - cali_fabric_min[0, 2]) + cali_angle_min[0])/120

                elif task[2] =='R':
                    ble2_data = f[subj][task_list[i]][trial_list[j]]['ble']['ble2_data'][:]
                    fe_r = f[subj][task_list[i]][trial_list[j]]['ik_r']['knee_angle_r'][:]
                    add_r = f[subj][task_list[i]][trial_list[j]]['ik_r']['knee_add_r'][:]
                    rot_r = f[subj][task_list[i]][trial_list[j]]['ik_r']['knee_rot_r'][:]
                    
                    CL_r = ((ble2_data[2, :, 1] - cali_fabric_min[1, 2]) * (cali_angle_max[1] - cali_angle_min[1]) / (cali_fabric_max[1, 2] - cali_fabric_min[1, 2]) + cali_angle_min[1])/120
                    CN_r = ((ble2_data[1, :, 1] - cali_fabric_min[1, 1]) * (cali_angle_max[1] - cali_angle_min[1]) / (cali_fabric_max[1, 1] - cali_fabric_min[1, 1]) + cali_angle_min[1])/120
                    CM_r = ((ble2_data[0, :, 1] - cali_fabric_min[1, 0]) * (cali_angle_max[1] - cali_angle_min[1]) / (cali_fabric_max[1, 0] - cali_fabric_min[1, 0]) + cali_angle_min[1])/120


                if (task == 'DJ' and dj_flag == False) or (len(task) > 2 and task[2] == 'L'):
                    angle_data.append(np.vstack((fe_l/120, add_l/10, rot_l/10)))
                    fabric_data.append(np.vstack((CN_l, CM_l, CL_l)))
                    task_data.append('DJL' if task == 'DJ' else task)
                    trial_data.append(trial)

                if (task == 'DJ' and dj_flag == True) or (len(task) > 2 and task[2] == 'R'):
                    angle_data.append(np.vstack((fe_r/120, add_r/10, rot_r/10)))
                    fabric_data.append(np.vstack((CN_r, CM_r, CL_r)))
                    task_data.append('DJR' if task == 'DJ' else task)
                    trial_data.append(trial)

            dj_flag = True
    return fabric_data, angle_data, task_data, trial_data

def other_subject(target_subj):
    file_path = './full_data_0307.h5'
    fabric_data = []
    angle_data = []
    angle_critical_points = []
    task_data = []
    trial_data = []
    if target_subj != 'ZRHA' and len(target_subj)>3:
        target_subj = target_subj[0:3]
    with h5py.File(f'./reconstructed_data_{target_subj}.h5', 'r') as f:

        for t in range(len(train_subj_list)):
            subj = train_subj_list[t]

            dj_flag = False
            for i in range(len(task_list)):
                if task_list[i] == 'CALI':
                    continue
                for j in range(len(trial_list)):
                    subj, task, trial = train_subj_list[t], task_list[i], trial_list[j]
                    target_path = f"{subj}/{task}/{trial}/{'0'}/{'0'}/{'ble'}"
                    filename = train_subj_list[t] + '_' + task_list[i] + '_' + trial_list[j]
                    if target_path not in f:
                        continue

                    if len(subj) < 4:
                        if subj == target_subj[0:3] or subj == target_subj:
                            continue

                    if len(subj) > 3:
                        if subj[0:3] == target_subj or  subj == target_subj:
                            continue

                
                    aug_list = list(f[train_subj_list[t]][task_list[i]][trial_list[j]])
                    
                    for aug in aug_list:

                        cali_fabric_min = f[subj][task_list[i]]['0'][aug]['0']['cali']['fabric_min'][:]
                        cali_fabric_max = f[subj][task_list[i]]['0'][aug]['0']['cali']['fabric_max'][:]
                        cali_angle_min = f[subj][task_list[i]]['0'][aug]['0']['cali']['angle_min'][:]
                        cali_angle_max = f[subj][task_list[i]]['0'][aug]['0']['cali']['angle_max'][:]

                        idx_list = list(f[train_subj_list[t]][task_list[i]][trial_list[j]][aug])

                        for idx in idx_list:

                            if task == 'DJ':
                                ble1_data = f[subj][task_list[i]][trial_list[j]][aug][idx]['ble']['ble1_data'][:]
                                ble2_data = f[subj][task_list[i]][trial_list[j]][aug][idx]['ble']['ble2_data'][:]
                                fe_l = f[subj][task_list[i]][trial_list[j]][aug][idx]['ik_l']['knee_angle_l'][:]
                                fe_r = f[subj][task_list[i]][trial_list[j]][aug][idx]['ik_r']['knee_angle_r'][:]
                                add_l = f[subj][task_list[i]][trial_list[j]][aug][idx]['ik_l']['knee_add_l'][:]
                                add_r = f[subj][task_list[i]][trial_list[j]][aug][idx]['ik_r']['knee_add_r'][:]
                                rot_l = f[subj][task_list[i]][trial_list[j]][aug][idx]['ik_l']['knee_rot_l'][:]
                                rot_r = f[subj][task_list[i]][trial_list[j]][aug][idx]['ik_r']['knee_rot_r'][:]

                                CL_l = ((ble1_data[0, :, 1] - cali_fabric_min[0, 0]) * (cali_angle_max[0] - cali_angle_min[0]) / (cali_fabric_max[0, 0] - cali_fabric_min[0, 0]) + cali_angle_min[0])/120
                                CN_l = ((ble1_data[1, :, 1] - cali_fabric_min[0, 1]) * (cali_angle_max[0] - cali_angle_min[0]) / (cali_fabric_max[0, 1] - cali_fabric_min[0, 1]) + cali_angle_min[0])/120
                                CM_l = ((ble1_data[2, :, 1] - cali_fabric_min[0, 2]) * (cali_angle_max[0] - cali_angle_min[0]) / (cali_fabric_max[0, 2] - cali_fabric_min[0, 2]) + cali_angle_min[0])/120
                                CL_r = ((ble2_data[2, :, 1] - cali_fabric_min[1, 2]) * (cali_angle_max[1] - cali_angle_min[1]) / (cali_fabric_max[1, 2] - cali_fabric_min[1, 2]) + cali_angle_min[1])/120
                                CN_r = ((ble2_data[1, :, 1] - cali_fabric_min[1, 1]) * (cali_angle_max[1] - cali_angle_min[1]) / (cali_fabric_max[1, 1] - cali_fabric_min[1, 1]) + cali_angle_min[1])/120
                                CM_r = ((ble2_data[0, :, 1] - cali_fabric_min[1, 0]) * (cali_angle_max[1] - cali_angle_min[1]) / (cali_fabric_max[1, 0] - cali_fabric_min[1, 0]) + cali_angle_min[1])/120

                            elif task[2] =='L':
                                ble1_data = f[subj][task_list[i]][trial_list[j]][aug][idx]['ble']['ble1_data'][:]
                                fe_l = f[subj][task_list[i]][trial_list[j]][aug][idx]['ik_l']['knee_angle_l'][:]
                                add_l = f[subj][task_list[i]][trial_list[j]][aug][idx]['ik_l']['knee_add_l'][:]
                                rot_l = f[subj][task_list[i]][trial_list[j]][aug][idx]['ik_l']['knee_rot_l'][:]
                                CL_l = ((ble1_data[0, :, 1] - cali_fabric_min[0, 0]) * (cali_angle_max[0] - cali_angle_min[0]) / (cali_fabric_max[0, 0] - cali_fabric_min[0, 0]) + cali_angle_min[0])/120
                                CN_l = ((ble1_data[1, :, 1] - cali_fabric_min[0, 1]) * (cali_angle_max[0] - cali_angle_min[0]) / (cali_fabric_max[0, 1] - cali_fabric_min[0, 1]) + cali_angle_min[0])/120
                                CM_l = ((ble1_data[2, :, 1] - cali_fabric_min[0, 2]) * (cali_angle_max[0] - cali_angle_min[0]) / (cali_fabric_max[0, 2] - cali_fabric_min[0, 2]) + cali_angle_min[0])/120

                            elif task[2] =='R':
                                ble2_data = f[subj][task_list[i]][trial_list[j]][aug][idx]['ble']['ble2_data'][:]
                                fe_r = f[subj][task_list[i]][trial_list[j]][aug][idx]['ik_r']['knee_angle_r'][:]
                                add_r = f[subj][task_list[i]][trial_list[j]][aug][idx]['ik_r']['knee_add_r'][:]
                                rot_r = f[subj][task_list[i]][trial_list[j]][aug][idx]['ik_r']['knee_rot_r'][:]
                                CL_r = ((ble2_data[2, :, 1] - cali_fabric_min[1, 2]) * (cali_angle_max[1] - cali_angle_min[1]) / (cali_fabric_max[1, 2] - cali_fabric_min[1, 2]) + cali_angle_min[1])/120
                                CN_r = ((ble2_data[1, :, 1] - cali_fabric_min[1, 1]) * (cali_angle_max[1] - cali_angle_min[1]) / (cali_fabric_max[1, 1] - cali_fabric_min[1, 1]) + cali_angle_min[1])/120
                                CM_r = ((ble2_data[0, :, 1] - cali_fabric_min[1, 0]) * (cali_angle_max[1] - cali_angle_min[1]) / (cali_fabric_max[1, 0] - cali_fabric_min[1, 0]) + cali_angle_min[1])/120

                            if (task == 'DJ' and dj_flag == False) or (len(task) > 2 and task[2] == 'L'):
                                angle_data.append(np.vstack((fe_l/120, add_l/10, rot_l/10)))
                                fabric_data.append(np.vstack((CN_l, CM_l, CL_l)))
                                task_data.append('DJL' if task == 'DJ' else task)
                                trial_data.append(trial)

                            if (task == 'DJ' and dj_flag == True) or (len(task) > 2 and task[2] == 'R'):
                                angle_data.append(np.vstack((fe_r/120, add_r/10, rot_r/10)))
                                fabric_data.append(np.vstack((CN_r, CM_r, CL_r)))
                                task_data.append('DJR' if task == 'DJ' else task)
                                trial_data.append(trial)

                dj_flag = True
        # print(max_len)
    return fabric_data, angle_data, task_data, trial_data


def mirror_extend(sample, target_length):
    sample = np.asarray(sample)
    C, T = sample.shape

    mirror = np.concatenate([sample, sample[:, ::-1][:, 1:-1]], axis=1)  # shape [C, 2*T-2]

    repeat_count = 5
    extended = np.tile(mirror, (1, repeat_count))  # shape [C, ?]

    return extended[:, :target_length]

class CustomDataset(Dataset):
    def __init__(self, samples, targets1, task, trial):
        self.max_length = 160

        # Pad samples and convert to tensor
        self.padded_samples = torch.zeros((len(samples), 3, self.max_length), dtype=torch.float32)
        self.padded_targets1 = torch.zeros((len(targets1), 3, self.max_length), dtype=torch.float32)
        self.masks = torch.zeros((len(samples), self.max_length), dtype=torch.float32)
        
        for i, sample in enumerate(samples):
            length = sample.shape[1]
            self.masks[i, :length] = 1
            
            self.padded_samples[i, :, :] = torch.tensor(mirror_extend(sample, self.max_length), dtype=torch.float32)

        for i, target in enumerate(targets1):    
            self.padded_targets1[i, :, :] = torch.tensor(mirror_extend(target, self.max_length), dtype=torch.float32)

        # Pad targets and convert to tensor

        self.tasks = task
        self.trial = trial


    def __len__(self):
        return len(self.padded_samples)

    def __getitem__(self, index):
        sample = self.padded_samples[index]
        target1 = self.padded_targets1[index]  
        # target2 = self.padded_targets2[index]
        mask = self.masks[index]


        return sample, target1, mask, self.tasks[index], self.trial[index]

r=learning_rate, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.5)

    losses = []

    for epoch in range(num_epochs):
        model.train()
        total_loss = 0
        count = 0
        for inputs, outputs, mask, task, trial in train_dataloader:
            inputs, outputs = inputs.to(device), outputs.to(device)
            outputs_fe = outputs[:, 0, :].unsqueeze(1)
            outputs_2dof = outputs[:, 1:, :]

            # print(inputs.shape)
            # print(outputs.shape)

            optimizer.zero_grad()
            # training loop
            (predictions, predictions_2dof, feature) = model(inputs)
            loss_fe = criterion(predictions, outputs_fe)
            loss_2dof = criterion(predictions_2dof, outputs_2dof)
            smooth_loss = torch.mean((predictions[:, :, 1:] - predictions[:, :, :-1])**2)
            loss = loss_fe + 0.01*loss_2dof + 0.01 * smooth_loss

            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            count += 1
        losses.append(total_loss / count)
        # scheduler.step()

        if (epoch+1) % 10 == 0:
            # print(f'Epoch [{epoch + 1}/{num_epochs}], Train Loss: {total_loss / count:.4f}')

            model.eval()  # Set the model to evaluation mode
            test_loss = 0
            test_rmse = 0
            test_rmse_peak = 0
            all_gt = []
            all_pred = []
            all_peak_gt = []
            all_peak_pred = []
            
            with torch.no_grad():  # No need to track gradients during testing
                for inputs, targets1, mask, task, trial in test_dataloader:
                    inputs, targets1 = inputs.to(device), targets1.to(device)
                    (output1, output2, feature) = model(inputs)
                    output1 = output1.to('cpu')
                    targets1 = targets1.to('cpu')
                    targets1 = targets1[:, 0, :].unsqueeze(1)

                    loss = criterion(output1, targets1)  # Adjust target shape if needed
                    # 收集用于 RMSE 的数据
                    gt = targets1.squeeze(1).numpy()
                    pred = output1.squeeze(1).numpy()
                    mask = mask.numpy().astype(bool)

                    for i in range(gt.shape[0]):
                        valid_indices = mask[i]
                        recover_gt_temp = gt[i][valid_indices]
                        recover_pred_temp = pred[i][valid_indices]

                        # 全局拼接
                        all_gt.append(recover_gt_temp)
                        all_pred.append(recover_pred_temp)

                        # peak / low 是 per-sample 指标
                        all_peak_gt.append(recover_gt_temp.max())
                        all_peak_pred.append(recover_pred_temp[recover_gt_temp.argmax()])
                    
                    test_loss += loss.item()
            
            all_gt = np.concatenate(all_gt) * 120
            all_pred = np.concatenate(all_pred) * 120

            rmse_global = np.sqrt(np.mean((all_gt - all_pred) ** 2))
            rmse_peak = np.sqrt(np.mean(((np.array(all_peak_gt)*120) - (np.array(all_peak_pred)*120)) ** 2))

            print(f"Epoch [{epoch+1}/{num_epochs}], Test Loss: {test_loss/len(test_dataloader):.4f}, "
                  f"Test RMSE: {rmse_global:.4f}, Test Peak RMSE: {rmse_peak:.4f}")


    return total_loss, count
