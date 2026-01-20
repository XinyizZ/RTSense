import numpy as np
import os
from torch.utils.data import Dataset, DataLoader
import random
from scipy.interpolate import interp1d
from fastdtw import fastdtw
from scipy.spatial.distance import euclidean

import h5py

from pytorch_lightning import seed_everything
seed_everything(42)


def mixup_channel(data, lam):
    """Mixup data augmentation for channel dimension."""
    mixed_data = data.copy()
    mixed_data[0, :, 1] = lam * data[0, :, 1] + (1 - lam) * data[1, :, 1]
    mixed_data[2, :, 1] = lam * data[2, :, 1] + (1 - lam) * data[1, :, 1]

    return mixed_data

def mixup_trial(data1, data2, lam):
    """Mixup data augmentation for trial dimension."""
    # lam = np.random.beta(alpha, alpha)
    if len(data1.shape) > 2:
        target_length = (data1.shape[1] + data2.shape[1]) // 2

        data1 = smooth_resample(data1[:, :, 1], target_length)
        data2 = smooth_resample(data2[:, :, 1], target_length)

        mixed_data = lam * data1 + (1 - lam) * data2
        return np.stack((mixed_data, mixed_data), axis=2)
    
    else:
        target_length = (data1.shape[0] + data2.shape[0]) // 2

        data1 = smooth_resample(data1, target_length)
        data2 = smooth_resample(data2, target_length)

        mixed_data = lam * data1 + (1 - lam) * data2
        return mixed_data


def smooth_resample(sample, target_length, kind='cubic'):
    sample = np.asarray(sample)
    
    # 处理一维输入 [t]
    if sample.ndim == 1:
        T = sample.shape[0]
        x = np.linspace(0, 1, T)
        x_new = np.linspace(0, 1, target_length)
        f = interp1d(x, sample, kind=kind, fill_value="extrapolate")
        return f(x_new)
    
    # 处理二维输入 [C, T]
    elif sample.ndim == 2:
        C, T = sample.shape
        x = np.linspace(0, 1, T)
        x_new = np.linspace(0, 1, target_length)
        resampled = np.zeros((C, target_length))
        for c in range(C):
            f = interp1d(x, sample[c], kind=kind, fill_value="extrapolate")
            resampled[c] = f(x_new)
        return resampled

def channel_recon_ble1(ori_ble1_data, recon_ble1_data, model, filename):
    # Process left BLE
    CL_l = ori_ble1_data[0, :, 1] / 280 - 1
    CN_l = ori_ble1_data[1, :, 1] / 280 - 1
    CM_l = ori_ble1_data[2, :, 1] / 280 - 1
    fabric_l = np.vstack((CN_l, CM_l, CL_l))
    padded_length = 160
    ori_length = fabric_l.shape[1]
    padded_fabric_l = mirror_extend(fabric_l, padded_length)
    fabric_l_tensor = torch.tensor(padded_fabric_l, dtype=torch.float32).unsqueeze(0).to(device)

    corr_MN = np.corrcoef(CM_l, CN_l)[0, 1]
    corr_LN = np.corrcoef(CL_l, CN_l)[0, 1]
    
    if corr_MN < 0.9 or corr_LN < 0.9:
        
        if corr_MN < 0.9 and corr_LN > corr_MN:
            fabric_l_tensor[0, 1, :] = 0.0  # mask ch1
            with torch.no_grad():
                reconstructed_l = model(fabric_l_tensor).squeeze(0).cpu().numpy()

            recon_ble1_data[2, :, 1] = (reconstructed_l[1, :ori_length] + 1) * 280

            recon_corr_MN = np.corrcoef(recon_ble1_data[1, :, 1] / 280 - 1, recon_ble1_data[2, :, 1] / 280 - 1)[0, 1]
            if recon_corr_MN < 0.8:
                print(f'Alert: reconstruction of M correlation MN is lower then 0.8! Which is {recon_corr_MN:.3f}, in trial: {filename}')
        elif corr_LN < 0.9 and corr_MN > corr_LN:
            fabric_l_tensor[0, 2, :] = 0.0  # mask ch2
            with torch.no_grad():
                reconstructed_l = model(fabric_l_tensor).squeeze(0).cpu().numpy()
            recon_ble1_data[0, :, 1] = (reconstructed_l[2, :ori_length] + 1) * 280

            recon_corr_LN = np.corrcoef(recon_ble1_data[1, :, 1] / 280 - 1, recon_ble1_data[0, :, 1] / 280 - 1)[0, 1]
            if recon_corr_LN < 0.8:
                print(f'Alert: reconstruction of L correlation LN is lower then 0.8! Which is {recon_corr_LN:.3f}, in trial: {filename}')

    return recon_ble1_data

def channel_recon_ble2(ori_ble2_data, recon_ble2_data, model, filename):
    # Process right BLE
    CL_r = ori_ble2_data[2, :, 1] / 280 - 1
    CN_r = ori_ble2_data[1, :, 1] / 280 - 1
    CM_r = ori_ble2_data[0, :, 1] / 280 - 1
    fabric_r = np.vstack((CN_r, CM_r, CL_r))
    padded_length = 160
    ori_length = fabric_r.shape[1]
    padded_fabric_r = mirror_extend(fabric_r, padded_length)
    fabric_r_tensor = torch.tensor(padded_fabric_r, dtype=torch.float32).unsqueeze(0).to(device)

    corr_MN = np.corrcoef(CM_r, CN_r)[0, 1]
    corr_LN = np.corrcoef(CL_r, CN_r)[0, 1]

    if corr_MN < 0.9 or corr_LN < 0.9:
        if corr_MN < 0.9 and corr_LN > corr_MN:
            fabric_r_tensor[0, 1, :] = 0.0  # mask ch1
            with torch.no_grad():
                reconstructed_r = model(fabric_r_tensor).squeeze(0).cpu().numpy()
            recon_ble2_data[0, :, 1] = (reconstructed_r[1, :ori_length] + 1) * 280

            recon_corr_MN = np.corrcoef(recon_ble2_data[1, :, 1] / 280 - 1, recon_ble2_data[0, :, 1] / 280 - 1)[0, 1]
            if recon_corr_MN < 0.8:
                print(f'Alert: reconstruction of M correlation MN is lower then 0.8! Which is {recon_corr_MN:.3f}, in trial: {filename}')
        elif corr_LN < 0.9 and corr_MN > corr_LN:
            fabric_r_tensor[0, 2, :] = 0.0  # mask ch2
            with torch.no_grad():
                reconstructed_r = model(fabric_r_tensor).squeeze(0).cpu().numpy()
            recon_ble2_data[2, :, 1] = (reconstructed_r[2, :ori_length] + 1) * 280

            recon_corr_LN = np.corrcoef(recon_ble2_data[2, :, 1] / 280 - 1, recon_ble2_data[1, :, 1] / 280 - 1)[0, 1]
            if recon_corr_LN < 0.8:
                print(f'Alert: reconstruction of L correlation LN is lower then 0.8! Which is {recon_corr_LN:.3f}, in trial: {filename}')

    return recon_ble2_data


def get_cali_data(fabric, angle):
    fabric = np.asarray(fabric)
    angle = np.asarray(angle)
    
    return fabric_at_90, fabric_at_min, angle_at_90, min_angle


def sign_agreement(a1, a2):
    same_sign = np.sign(a1) == np.sign(a2)
    return np.mean(same_sign.astype(float))

def fe_similarity(fe1, fe2):
    
    corr = np.corrcoef(fe1, fe2)[0, 1]
    
    distance, _ = fastdtw(fe1, fe2, dist=euclidean)
    return corr, distance

    

for subj in test_subj_list:
    print('processing subject:', subj)
    model = UNetWithSmooth().to(device)
    train_input1, train_output1, train_task, fabric_good = other_subject(subj)
    train_dataset = CustomDataset(fabric_good)
    train_dataloader = DataLoader(train_dataset, batch_size=64, shuffle=True, drop_last = True)
    total_loss, count = train_model(model, train_dataloader, num_epochs = 200, learning_rate=0.001, device=device)

    model.eval()
    
    ori_path = './full_data_0307.h5'
    aug_path = f'./reconstructed_data_{subj}_unet_smooth.h5'
    with h5py.File(ori_path, 'r') as f_ori:
        with h5py.File(aug_path, 'w') as f_aug:
            for subj_i in test_subj_list:
                lam_channel = np.random.beta(0.2, 0.2)

                chmixup_fabric_l = []
                chmixup_fabric_r = []
                chmixup_angle_l = []
                chmixup_angle_r = []
                ori_fabric_l = []
                ori_fabric_r = []
                ori_angle_l = []
                ori_angle_r = []
                for act in f_ori[subj_i].keys():

                    for trial in f_ori[subj_i][act].keys():

                        aug_idx = 0
                        count_idx = 0
            
                        filename = subj_i + '_' + act + '_' + trial

                        ori_ble1_data = f_ori[subj_i][act][trial]['ble']['ble1_data'][:]
                        ori_ble2_data = f_ori[subj_i][act][trial]['ble']['ble2_data'][:]
                        ori_fe_l = f_ori[subj_i][act][trial]['ik_l']['knee_angle_l'][:]
                        ori_fe_r = f_ori[subj_i][act][trial]['ik_r']['knee_angle_r'][:]
                        ori_add_l = f_ori[subj_i][act][trial]['ik_l']['knee_add_l'][:]
                        ori_add_r = f_ori[subj_i][act][trial]['ik_r']['knee_add_r'][:]
                        ori_rot_l = f_ori[subj_i][act][trial]['ik_l']['knee_rot_l'][:]
                        ori_rot_r = f_ori[subj_i][act][trial]['ik_r']['knee_rot_r'][:]

                        recon_ble1_data = ori_ble1_data.copy()
                        recon_ble2_data = ori_ble2_data.copy()
                        recon_ble1_data = channel_recon_ble1(ori_ble1_data, recon_ble1_data, model, filename)
                        recon_ble2_data = channel_recon_ble2(ori_ble2_data, recon_ble2_data, model, filename)

                        if act == 'DJ' or (len(act) > 2 and act[2] == 'L'):

                            ori_fabric_l.append(np.vstack((recon_ble1_data[0, :, 1],
                                                          recon_ble1_data[1, :, 1],
                                                          recon_ble1_data[2, :, 1])))
                            ori_angle_l.append(ori_fe_l)

                            f_aug.create_dataset(f"{subj_i}/{act}/{trial}/{aug_idx}/{count_idx}/ble/ble1_data", data=recon_ble1_data)
                            f_aug.create_dataset(f"{subj_i}/{act}/{trial}/{aug_idx}/{count_idx}/ik_l/knee_angle_l", data=ori_fe_l)
                            f_aug.create_dataset(f"{subj_i}/{act}/{trial}/{aug_idx}/{count_idx}/ik_l/knee_add_l", data=ori_add_l)
                            f_aug.create_dataset(f"{subj_i}/{act}/{trial}/{aug_idx}/{count_idx}/ik_l/knee_rot_l", data=ori_rot_l)

                            # print(f"writting to file: {subj_i}/{act}/{trial}/{aug_idx}/{count_idx}")

                        if act == 'DJ' or (len(act) > 2 and act[2] == 'R'):

                            ori_fabric_r.append(np.vstack((recon_ble2_data[0, :, 1],
                                                          recon_ble2_data[1, :, 1],
                                                          recon_ble2_data[2, :, 1])))
                            ori_angle_r.append(ori_fe_r)
                            
                            f_aug.create_dataset(f"{subj_i}/{act}/{trial}/{aug_idx}/{count_idx}/ble/ble2_data", data=recon_ble2_data)
                            f_aug.create_dataset(f"{subj_i}/{act}/{trial}/{aug_idx}/{count_idx}/ik_r/knee_angle_r", data=ori_fe_r)
                            f_aug.create_dataset(f"{subj_i}/{act}/{trial}/{aug_idx}/{count_idx}/ik_r/knee_add_r", data=ori_add_r)
                            f_aug.create_dataset(f"{subj_i}/{act}/{trial}/{aug_idx}/{count_idx}/ik_r/knee_rot_r", data=ori_rot_r)

                            # print(f"writting to file: {subj_i}/{act}/{trial}/{aug_idx}/{count_idx}")

                        ''' Channel Mixup Augmentation '''

                        aug_idx = 1
                        
                        if act == 'DJ' or (len(act) > 2 and act[2] == 'L'):

                            chmixup_ble1_data = mixup_channel(recon_ble1_data, lam_channel)
                            chmixup_fabric_l.append(np.vstack((chmixup_ble1_data[0, :, 1],
                                                              chmixup_ble1_data[1, :, 1],
                                                              chmixup_ble1_data[2, :, 1])))
                            chmixup_angle_l.append(ori_fe_l)

                            f_aug.create_dataset(f"{subj_i}/{act}/{trial}/{aug_idx}/{count_idx}/ble/ble1_data", data=chmixup_ble1_data)
                            f_aug.create_dataset(f"{subj_i}/{act}/{trial}/{aug_idx}/{count_idx}/ik_l/knee_angle_l", data=ori_fe_l)
                            f_aug.create_dataset(f"{subj_i}/{act}/{trial}/{aug_idx}/{count_idx}/ik_l/knee_add_l", data=ori_add_l)
                            f_aug.create_dataset(f"{subj_i}/{act}/{trial}/{aug_idx}/{count_idx}/ik_l/knee_rot_l", data=ori_rot_l)

                            # print(f"writting to file: {subj_i}/{act}/{trial}/{aug_idx}/{count_idx}")

                        if act == 'DJ' or (len(act) > 2 and act[2] == 'R'):

                            chmixup_ble2_data = mixup_channel(recon_ble2_data, lam_channel)
                            chmixup_fabric_r.append(np.vstack((chmixup_ble2_data[0, :, 1],
                                                              chmixup_ble2_data[1, :, 1],
                                                              chmixup_ble2_data[2, :, 1])))
                            chmixup_angle_r.append(ori_fe_r)

                            f_aug.create_dataset(f"{subj_i}/{act}/{trial}/{aug_idx}/{count_idx}/ble/ble2_data", data=chmixup_ble2_data)
                            f_aug.create_dataset(f"{subj_i}/{act}/{trial}/{aug_idx}/{count_idx}/ik_r/knee_angle_r", data=ori_fe_r)
                            f_aug.create_dataset(f"{subj_i}/{act}/{trial}/{aug_idx}/{count_idx}/ik_r/knee_add_r", data=ori_add_r)
                            f_aug.create_dataset(f"{subj_i}/{act}/{trial}/{aug_idx}/{count_idx}/ik_r/knee_rot_r", data=ori_rot_r)

                            # print(f"writting to file: {subj_i}/{act}/{trial}/{aug_idx}/{count_idx}")

                    ''' Trial Mixup Augmentation '''

                    aug_idx = 2

                    for subj_j in test_subj_list:
                        if subj_j == subj_i:
                            continue

                        count_idx = 0

                        lam_subj_j = np.random.beta(0.1, 0.1)
                        trmixup_fabric_l = []
                        trmixup_fabric_r = []
                        trmixup_angle_l = []
                        trmixup_angle_r = []
                        for trial_i in f_ori[subj_i][act].keys():
                            for trial_j in f_ori[subj_j][act].keys():
                                filename_i = subj_i + '_' + act + '_' + trial_i
                                filename_j = subj_j + '_' + act + '_' + trial_j
                                
                                ori_ble1_data_j = f_ori[subj_j][act][trial_j]['ble']['ble1_data'][:]
                                ori_ble2_data_j = f_ori[subj_j][act][trial_j]['ble']['ble2_data'][:]
                                ori_fe_l_j = f_ori[subj_j][act][trial_j]['ik_l']['knee_angle_l'][:]
                                ori_fe_r_j = f_ori[subj_j][act][trial_j]['ik_r']['knee_angle_r'][:]
                                ori_add_l_j = f_ori[subj_j][act][trial_j]['ik_l']['knee_add_l'][:]
                                ori_add_r_j = f_ori[subj_j][act][trial_j]['ik_r']['knee_add_r'][:]
                                ori_rot_l_j = f_ori[subj_j][act][trial_j]['ik_l']['knee_rot_l'][:]
                                ori_rot_r_j = f_ori[subj_j][act][trial_j]['ik_r']['knee_rot_r'][:]

                                recon_ble1_data_j = ori_ble1_data_j.copy()
                                recon_ble2_data_j = ori_ble2_data_j.copy()
                                # print('recon_ble1_data_j before shape:', recon_ble1_data_j.shape)
                                # print('recon_ble2_data_j before shape:', recon_ble2_data_j.shape)
                                recon_ble1_data_j = channel_recon_ble1(ori_ble1_data_j, recon_ble1_data_j, model, filename)
                                recon_ble2_data_j = channel_recon_ble2(ori_ble2_data_j, recon_ble2_data_j, model, filename)

                                # if these three corr >0.6 for all then do mixup augmentation
                                if act == 'DJ':
                                    # turn the ori_add_l_j into signed value
                                    corr_fe_l = np.corrcoef(smooth_resample(ori_fe_l, 100), smooth_resample(ori_fe_l_j, 100))[0, 1]
                                    corr_add_l = sign_agreement(smooth_resample(ori_add_l, 100), smooth_resample(ori_add_l_j, 100))
                                    corr_rot_l = sign_agreement(smooth_resample(ori_rot_l, 100), smooth_resample(ori_rot_l_j, 100))
                                    corr_fe_r = np.corrcoef(smooth_resample(ori_fe_r, 100), smooth_resample(ori_fe_r_j, 100))[0, 1]
                                    corr_add_r = sign_agreement(smooth_resample(ori_add_r, 100), smooth_resample(ori_add_r_j, 100))
                                    corr_rot_r = sign_agreement(smooth_resample(ori_rot_r, 100), smooth_resample(ori_rot_r_j, 100))

                                    if corr_fe_l > 0.6 and corr_add_l > 0.6 and corr_rot_l > 0.6 and corr_fe_r > 0.6 and corr_add_r > 0.6 and corr_rot_r > 0.6:
                                        trmixup_ble1_data = mixup_trial(recon_ble1_data, recon_ble1_data_j, lam_subj_j)
                                        trmixup_fe_l = mixup_trial(ori_fe_l, ori_fe_l_j, lam_subj_j)
                                        trmixup_add_l = mixup_trial(ori_add_l, ori_add_l_j, lam_subj_j)
                                        trmixup_rot_l = mixup_trial(ori_rot_l, ori_rot_l_j, lam_subj_j)

                                        trmixup_fabric_l.append(np.vstack((trmixup_ble1_data[0, :, 1],
                                                                        trmixup_ble1_data[1, :, 1],
                                                                        trmixup_ble1_data[2, :, 1])))
                                        trmixup_angle_l.append(trmixup_fe_l)

                                        f_aug.create_dataset(f"{subj_i}/{act}/{trial_i}/{aug_idx}/{trial_j}/ble/ble1_data", data=trmixup_ble1_data)
                                        f_aug.create_dataset(f"{subj_i}/{act}/{trial_i}/{aug_idx}/{trial_j}/ik_l/knee_angle_l", data=trmixup_fe_l)
                                        f_aug.create_dataset(f"{subj_i}/{act}/{trial_i}/{aug_idx}/{trial_j}/ik_l/knee_add_l", data=trmixup_add_l)
                                        f_aug.create_dataset(f"{subj_i}/{act}/{trial_i}/{aug_idx}/{trial_j}/ik_l/knee_rot_l", data=trmixup_rot_l)
                                        
                                        trmixup_ble2_data = mixup_trial(recon_ble2_data, recon_ble2_data_j, lam_subj_j)
                                        trmixup_fe_r = mixup_trial(ori_fe_r, ori_fe_r_j, lam_subj_j)
                                        trmixup_add_r = mixup_trial(ori_add_r, ori_add_r_j, lam_subj_j)
                                        trmixup_rot_r = mixup_trial(ori_rot_r, ori_rot_r_j, lam_subj_j)

                                        trmixup_fabric_r.append(np.vstack((trmixup_ble2_data[0, :, 1],
                                                                        trmixup_ble2_data[1, :, 1],
                                                                        trmixup_ble2_data[2, :, 1])))
                                        trmixup_angle_r.append(trmixup_fe_r)

                                        f_aug.create_dataset(f"{subj_i}/{act}/{trial_i}/{aug_idx}/{trial_j}/ble/ble2_data", data=trmixup_ble2_data)
                                        f_aug.create_dataset(f"{subj_i}/{act}/{trial_i}/{aug_idx}/{trial_j}/ik_r/knee_angle_r", data=trmixup_fe_r)
                                        f_aug.create_dataset(f"{subj_i}/{act}/{trial_i}/{aug_idx}/{trial_j}/ik_r/knee_add_r", data=trmixup_add_r)
                                        f_aug.create_dataset(f"{subj_i}/{act}/{trial_i}/{aug_idx}/{trial_j}/ik_r/knee_rot_r", data=trmixup_rot_r)

                                        # print(f"writting to file: {subj_i}/{act}/{trial}/{aug_idx}/{count_idx}")

                                        count_idx += 1
                                    
                                elif act[2] == 'L':
                                    corr_fe_l = np.corrcoef(smooth_resample(ori_fe_l, 100), smooth_resample(ori_fe_l_j, 100))[0, 1]
                                    corr_add_l = sign_agreement(smooth_resample(ori_add_l, 100), smooth_resample(ori_add_l_j, 100))
                                    corr_rot_l = sign_agreement(smooth_resample(ori_rot_l, 100), smooth_resample(ori_rot_l_j, 100))

                                    if corr_fe_l > 0.6 and corr_add_l > 0.6 and corr_rot_l > 0.6:
                                        trmixup_ble1_data = mixup_trial(recon_ble1_data, recon_ble1_data_j, lam_subj_j)
                                        trmixup_fe_l = mixup_trial(ori_fe_l, ori_fe_l_j, lam_subj_j)
                                        trmixup_add_l = mixup_trial(ori_add_l, ori_add_l_j, lam_subj_j)
                                        trmixup_rot_l = mixup_trial(ori_rot_l, ori_rot_l_j, lam_subj_j)

                                        trmixup_fabric_l.append(np.vstack((trmixup_ble1_data[0, :, 1],
                                                                        trmixup_ble1_data[1, :, 1],
                                                                        trmixup_ble1_data[2, :, 1])))
                                        trmixup_angle_l.append(trmixup_fe_l)

                                        f_aug.create_dataset(f"{subj_i}/{act}/{trial_i}/{aug_idx}/{trial_j}/ble/ble1_data", data=trmixup_ble1_data)
                                        f_aug.create_dataset(f"{subj_i}/{act}/{trial_i}/{aug_idx}/{trial_j}/ik_l/knee_angle_l", data=trmixup_fe_l)
                                        f_aug.create_dataset(f"{subj_i}/{act}/{trial_i}/{aug_idx}/{trial_j}/ik_l/knee_add_l", data=trmixup_add_l)
                                        f_aug.create_dataset(f"{subj_i}/{act}/{trial_i}/{aug_idx}/{trial_j}/ik_l/knee_rot_l", data=trmixup_rot_l)

                                        # print(f"writting to file: {subj_i}/{act}/{trial}/{aug_idx}/{count_idx}")

                                        count_idx += 1

                                elif act[2] == 'R':
                                    corr_fe_r = np.corrcoef(smooth_resample(ori_fe_r, 100), smooth_resample(ori_fe_r_j, 100))[0, 1]
                                    corr_add_r = sign_agreement(smooth_resample(ori_add_r, 100), smooth_resample(ori_add_r_j, 100))
                                    corr_rot_r = sign_agreement(smooth_resample(ori_rot_r, 100), smooth_resample(ori_rot_r_j, 100))

                                    if corr_fe_r > 0.6 and corr_add_r > 0.6 and corr_rot_r > 0.6:
                                        trmixup_ble2_data = mixup_trial(recon_ble2_data, recon_ble2_data_j, lam_subj_j)
                                        trmixup_fe_r = mixup_trial(ori_fe_r, ori_fe_r_j, lam_subj_j)
                                        trmixup_add_r = mixup_trial(ori_add_r, ori_add_r_j, lam_subj_j)
                                        trmixup_rot_r = mixup_trial(ori_rot_r, ori_rot_r_j, lam_subj_j)

                                        trmixup_fabric_r.append(np.vstack((trmixup_ble2_data[0, :, 1],
                                                                        trmixup_ble2_data[1, :, 1],
                                                                        trmixup_ble2_data[2, :, 1])))
                                        trmixup_angle_r.append(trmixup_fe_r)

                                        f_aug.create_dataset(f"{subj_i}/{act}/{trial_i}/{aug_idx}/{trial_j}/ble/ble2_data", data=trmixup_ble2_data)
                                        f_aug.create_dataset(f"{subj_i}/{act}/{trial_i}/{aug_idx}/{trial_j}/ik_r/knee_angle_r", data=trmixup_fe_r)
                                        f_aug.create_dataset(f"{subj_i}/{act}/{trial_i}/{aug_idx}/{trial_j}/ik_r/knee_add_r", data=trmixup_add_r)
                                        f_aug.create_dataset(f"{subj_i}/{act}/{trial_i}/{aug_idx}/{trial_j}/ik_r/knee_rot_r", data=trmixup_rot_r)

                                        # print(f"writting to file: {subj_i}/{act}/{trial}/{aug_idx}/{count_idx}")

                                        count_idx += 1

                        

                        if count_idx == 0:
                            # No valid mixup trials were created
                            continue
                        
                        if act == 'DJ':
                            trmixup_fabric_l = np.concatenate(trmixup_fabric_l, axis=1)
                            trmixup_fabric_r = np.concatenate(trmixup_fabric_r, axis=1)
                            trmixup_angle_l = np.concatenate(trmixup_angle_l, axis=0)
                            trmixup_angle_r = np.concatenate(trmixup_angle_r, axis=0)
                            trmixup_cali_max_l, trmixup_cali_min_l, trmixup_angle_max_l, trmixup_angle_min_l = get_cali_data(trmixup_fabric_l, trmixup_angle_l)
                            trmixup_cali_max_r, trmixup_cali_min_r, trmixup_angle_max_r, trmixup_angle_min_r = get_cali_data(trmixup_fabric_r, trmixup_angle_r)

                        elif act[2] == 'L':
                            trmixup_fabric_l = np.concatenate(trmixup_fabric_l, axis=1)
                            trmixup_angle_l = np.concatenate(trmixup_angle_l, axis=0)
                            trmixup_cali_max_l, trmixup_cali_min_l, trmixup_angle_max_l, trmixup_angle_min_l = get_cali_data(trmixup_fabric_l, trmixup_angle_l)
                            trmixup_cali_max_r, trmixup_cali_min_r, trmixup_angle_max_r, trmixup_angle_min_r = trmixup_cali_max_l, trmixup_cali_min_l, trmixup_angle_max_l, trmixup_angle_min_l

                        elif act[2] == 'R':
                            trmixup_fabric_r = np.concatenate(trmixup_fabric_r, axis=1)
                            trmixup_angle_r = np.concatenate(trmixup_angle_r, axis=0)
                            trmixup_cali_max_r, trmixup_cali_min_r, trmixup_angle_max_r, trmixup_angle_min_r = get_cali_data(trmixup_fabric_r, trmixup_angle_r)
                            trmixup_cali_max_l, trmixup_cali_min_l, trmixup_angle_max_l, trmixup_angle_min_l = trmixup_cali_max_r, trmixup_cali_min_r, trmixup_angle_max_r, trmixup_angle_min_r
                        # fabric_max shape is [6,], angle_max shape is [2,]
                        fabric_max = np.array([trmixup_cali_max_l, trmixup_cali_max_r])
                        fabric_min = np.array([trmixup_cali_min_l, trmixup_cali_min_r])
                        angle_max = np.array([trmixup_angle_max_l, trmixup_angle_max_r])
                        angle_min = np.array([trmixup_angle_min_l, trmixup_angle_min_r])

                        f_aug.create_dataset(f"{subj_i}/{act}/0/{aug_idx}/0/cali/fabric_max", data=fabric_max)
                        f_aug.create_dataset(f"{subj_i}/{act}/0/{aug_idx}/0/cali/fabric_min", data=fabric_min)
                        f_aug.create_dataset(f"{subj_i}/{act}/0/{aug_idx}/0/cali/angle_max", data=angle_max)
                        f_aug.create_dataset(f"{subj_i}/{act}/0/{aug_idx}/0/cali/angle_min", data=angle_min)

                        aug_idx += 1
                        

                        print(f'Finished mixup augmentation for subject {subj_i} and {subj_j}, action {act}')

                f_aug.flush()

                chmixup_fabric_l = np.concatenate(chmixup_fabric_l, axis=1)
                chmixup_fabric_r = np.concatenate(chmixup_fabric_r, axis=1)
                chmixup_angle_l = np.concatenate(chmixup_angle_l, axis=0)
                chmixup_angle_r = np.concatenate(chmixup_angle_r, axis=0)
                chmixup_cali_max_l, chmixup_cali_min_l, chmixup_angle_max_l, chmixup_angle_min_l = get_cali_data(chmixup_fabric_l, chmixup_angle_l)
                chmixup_cali_max_r, chmixup_cali_min_r, chmixup_angle_max_r, chmixup_angle_min_r = get_cali_data(chmixup_fabric_r, chmixup_angle_r)
                # fabric_max shape is [6,], angle_max shape is [2,]
                fabric_max = np.array([chmixup_cali_max_l, chmixup_cali_max_r])
                fabric_min = np.array([chmixup_cali_min_l, chmixup_cali_min_r])
                angle_max = np.array([chmixup_angle_max_l, chmixup_angle_max_r])
                angle_min = np.array([chmixup_angle_min_l, chmixup_angle_min_r])

                for act in f_ori[subj_i].keys():
                    f_aug.create_dataset(f"{subj_i}/{act}/0/1/0/cali/fabric_max", data=fabric_max)
                    f_aug.create_dataset(f"{subj_i}/{act}/0/1/0/cali/fabric_min", data=fabric_min)
                    f_aug.create_dataset(f"{subj_i}/{act}/0/1/0/cali/angle_max", data=angle_max)
                    f_aug.create_dataset(f"{subj_i}/{act}/0/1/0/cali/angle_min", data=angle_min)
                    

                ori_fabric_l = np.concatenate(ori_fabric_l, axis=1)
                ori_fabric_r = np.concatenate(ori_fabric_r, axis=1)
                ori_angle_l = np.concatenate(ori_angle_l, axis=0)
                ori_angle_r = np.concatenate(ori_angle_r, axis=0)
                ori_cali_max_l, ori_cali_min_l, ori_angle_max_l, ori_angle_min_l = get_cali_data(ori_fabric_l, ori_angle_l)
                ori_cali_max_r, ori_cali_min_r, ori_angle_max_r, ori_angle_min_r = get_cali_data(ori_fabric_r, ori_angle_r)
                # fabric_max shape is [6,], angle_max shape is [2,]
                fabric_max = np.array([ori_cali_max_l, ori_cali_max_r])
                fabric_min = np.array([ori_cali_min_l, ori_cali_min_r])
                angle_max = np.array([ori_angle_max_l, ori_angle_max_r])
                angle_min = np.array([ori_angle_min_l, ori_angle_min_r])

                for act in f_ori[subj_i].keys():
                    f_aug.create_dataset(f"{subj_i}/{act}/0/0/0/cali/fabric_max", data=fabric_max)
                    f_aug.create_dataset(f"{subj_i}/{act}/0/0/0/cali/fabric_min", data=fabric_min)
                    f_aug.create_dataset(f"{subj_i}/{act}/0/0/0/cali/angle_max", data=angle_max)
                    f_aug.create_dataset(f"{subj_i}/{act}/0/0/0/cali/angle_min", data=angle_min)


