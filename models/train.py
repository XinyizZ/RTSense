class DynamicSmoothL1Loss(nn.Module):
    """
    SmoothL1Loss with dynamic beta based on batch error.
    - beta is set to a fraction of mean absolute error in the batch.
    - Helps balance sensitivity to small errors vs robustness to large errors.
    """
    def __init__(self, reduction='mean', beta_fraction=0.5, min_beta=1e-3):
        super(DynamicSmoothL1Loss, self).__init__()
        self.reduction = reduction
        self.beta_fraction = beta_fraction  # fraction of MAE to set beta
        self.min_beta = min_beta  # minimum beta to avoid too small values

    def forward(self, pred, target):
        # Compute absolute error
        abs_error = torch.abs(pred - target)
        
        # Dynamic beta: fraction of mean absolute error
        beta = torch.max(abs_error.mean() * self.beta_fraction, torch.tensor(self.min_beta, device=pred.device))

        # SmoothL1 computation
        loss = torch.where(
            abs_error < beta,
            0.5 * (abs_error ** 2) / beta,
            abs_error - 0.5 * beta
        )

        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        return loss
    
def train_model(model, train_dataloader, test_dataloader, num_epochs, learning_rate, device):
    criterion = DynamicSmoothL1Loss(reduction='mean', beta_fraction=0.1, min_beta=1e-5)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-5)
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
