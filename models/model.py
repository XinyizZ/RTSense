import torch
import torch.nn as nn
import torch.nn.functional as F

class UNet(nn.Module):
    def __init__(self):
        super(UNet, self).__init__()

        # Encoder (2DOF)
        self.enc1_2dof = self.conv_block(3, 64)
        self.pool1_2dof = nn.MaxPool1d(kernel_size=2, stride=2)
        self.enc2_2dof = self.conv_block(64, 128)
        self.pool2_2dof = nn.MaxPool1d(kernel_size=2, stride=2)
        self.enc3_2dof = self.conv_block(128, 256)
        self.pool3_2dof = nn.MaxPool1d(kernel_size=2, stride=2)
        self.enc4_2dof = self.conv_block(256, 512)
        self.pool4_2dof = nn.MaxPool1d(kernel_size=2, stride=2)

        # Bottleneck
        self.bottleneck_2dof = self.conv_block(512, 1024)
        self.pool5_2dof = nn.MaxPool1d(kernel_size=2, stride=2)

        # Decoder
        self.upconv4_2dof = nn.ConvTranspose1d(1024, 512, kernel_size=2, stride=2)
        self.dec4_2dof = self.conv_block(1024, 512)
        self.upconv3_2dof = nn.ConvTranspose1d(512, 256, kernel_size=2, stride=2)
        self.dec3_2dof = self.conv_block(512, 256)
        self.upconv2_2dof = nn.ConvTranspose1d(256, 128, kernel_size=2, stride=2)
        self.dec2_2dof = self.conv_block(256, 128)
        self.upconv1_2dof = nn.ConvTranspose1d(128, 64, kernel_size=2, stride=2)
        self.dec1_2dof = self.conv_block(128, 64)

        # Output layer
        self.upconv0_2dof = nn.ConvTranspose1d(64, 2, kernel_size=2, stride=2)
        self.final_conv_2dof = nn.Conv1d(2, 2, kernel_size=1)

        # Encoder (main)
        self.enc1 = self.conv_block(3, 64)
        self.pool1 = nn.MaxPool1d(kernel_size=2, stride=2)
        self.enc2 = self.conv_block(64, 128)
        self.pool2 = nn.MaxPool1d(kernel_size=2, stride=2)
        self.enc3 = self.conv_block(128, 256)
        self.pool3 = nn.MaxPool1d(kernel_size=2, stride=2)
        self.enc4 = self.conv_block(256, 512)
        self.pool4 = nn.MaxPool1d(kernel_size=2, stride=2)

        # Bottleneck
        self.bottleneck = self.conv_block(512, 1024)
        self.pool5 = nn.MaxPool1d(kernel_size=2, stride=2)
        self.pool6 = nn.MaxPool1d(kernel_size=2, stride=2)

        # Decoder
        self.upconv4 = nn.ConvTranspose1d(1024, 512, kernel_size=2, stride=2)
        self.dec4 = self.conv_block(1024, 512)
        self.upconv3 = nn.ConvTranspose1d(512, 256, kernel_size=2, stride=2)
        self.dec3 = self.conv_block(512, 256)
        self.upconv2 = nn.ConvTranspose1d(256, 128, kernel_size=2, stride=2)
        self.dec2 = self.conv_block(256, 128)
        self.upconv1 = nn.ConvTranspose1d(128, 64, kernel_size=2, stride=2)
        self.dec1 = self.conv_block(128, 64)

        # Output layer
        self.upconv0 = nn.ConvTranspose1d(64, 1, kernel_size=2, stride=2)
        self.final_conv = nn.Conv1d(3, 1, kernel_size=1)
        

    def conv_block(self, in_channels, out_channels):
        return nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv1d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )
    
    def forward(self, x):
        # print("input", x.shape)
        x_2dof = x[:, 0:3, :]

        enc1_2dof = self.enc1_2dof(x_2dof)
        enc1_2dof = self.pool1_2dof(enc1_2dof)
        # print("enc1", enc1.shape)
        enc2_2dof = self.enc2_2dof(enc1_2dof)
        enc2_2dof = self.pool2_2dof(enc2_2dof)
        # print("enc2", enc2.shape)
        enc3_2dof = self.enc3_2dof(enc2_2dof)
        enc3_2dof = self.pool3_2dof(enc3_2dof)
        # print("enc3", enc3.shape)
        enc4_2dof = self.enc4_2dof(enc3_2dof)
        enc4_2dof = self.pool4_2dof(enc4_2dof)
        
        bottleneck_2dof = self.bottleneck_2dof(enc4_2dof)
        bottleneck_2dof = self.pool5_2dof(bottleneck_2dof)
        # print("bottleneck", bottleneck.shape)
        
        dec4_2dof = self.upconv4_2dof(bottleneck_2dof)
        # print("dec3", dec3.shape)
        dec4_2dof = torch.cat((dec4_2dof, enc4_2dof), dim=1)  # Skip connection
        dec4_2dof = self.dec4_2dof(dec4_2dof)
        dec3_2dof = self.upconv3_2dof(dec4_2dof)
        dec3_2dof = torch.cat((dec3_2dof, enc3_2dof), dim=1)  # Skip connection
        dec3_2dof = self.dec3_2dof(dec3_2dof)
        # print("dec3", dec3.shape)

        dec2_2dof = self.upconv2_2dof(dec3_2dof)
        # print("dec2", dec2.shape)
        dec2_2dof = torch.cat((dec2_2dof, enc2_2dof), dim=1)  # Skip connection
        dec2_2dof = self.dec2_2dof(dec2_2dof)
        # print("dec2", dec2.shape)
        dec1_2dof = self.upconv1_2dof(dec2_2dof)
        # print("dec1", dec1.shape)
        dec1_2dof = torch.cat((dec1_2dof, enc1_2dof), dim=1)  # Skip connection
        dec1_2dof = self.dec1_2dof(dec1_2dof)
        # print("dec1", dec1.shape)
        
        feature_2dof = self.upconv0_2dof(dec1_2dof)
        output_2dof = nn.ReLU()(self.final_conv_2dof(feature_2dof))

        # x_fe = x[:, 1, :]


        enc1 = self.enc1(x)
        # print("enc1", enc1.shape)
        enc1 = self.pool1(enc1)
        # print("enc1-pool", enc1.shape)
        enc2 = self.enc2(enc1)
        # print("enc2", enc2.shape)
        enc2 = self.pool2(enc2)
        # print("enc2-pool", enc2.shape)
        enc3 = self.enc3(enc2)
        # print("enc3", enc3.shape)
        enc3 = self.pool3(enc3)
        # print("enc3-pool", enc3.shape)
        enc4 = self.enc4(enc3)
        # print("enc3", enc3.shape)
        enc4 = self.pool4(enc4)
        
        bottleneck = self.bottleneck(enc4)
        # print("bottleneck", bottleneck.shape)
        # bottleneck = torch.cat((enc3, enc3_2dof), dim=1)
        bottleneck = self.pool5(bottleneck)
        # print("bottleneck-pool", bottleneck.shape)
        bottleneck = torch.cat((bottleneck, bottleneck_2dof), dim=2)
        # print("bottleneck_cat", bottleneck.shape)
        bottleneck = self.pool6(bottleneck)
        # print("bottleneck-cat-pool", bottleneck.shape)
        
        dec4 = self.upconv4(bottleneck)
        # print("dec3-upconv", dec3.shape)
        dec4 = torch.cat((dec4, enc4), dim=1)  # Skip connection
        # print("dec3-cat", dec3.shape)
        dec4 = self.dec4(dec4)

        dec3 = self.upconv3(dec4)
        # print("dec3-upconv", dec3.shape)
        dec3 = torch.cat((dec3, enc3), dim=1)  # Skip connection
        # print("dec3-cat", dec3.shape)
        dec3 = self.dec3(dec3)
        # print("dec3", dec3.shape)

        dec2 = self.upconv2(dec3)
        # print("dec2-upconv", dec2.shape)
        dec2 = torch.cat((dec2, enc2), dim=1)  # Skip connection
        # print("dec2-cat", dec2.shape)
        dec2 = self.dec2(dec2)
        # print("dec2", dec2.shape)
        dec1 = self.upconv1(dec2)
        # print("dec1-upconv", dec1.shape)
        dec1 = torch.cat((dec1, enc1), dim=1)  # Skip connection
        # print("dec1-cat", dec1.shape)
        dec1 = self.dec1(dec1)
        # print("dec1", dec1.shape)
        
        feature = self.upconv0(dec1)
        # print("feature-upconv", feature.shape)
        feature = torch.cat((feature, feature_2dof), dim=1)
        # print("feature-cat", feature.shape)
        output = self.final_conv(feature)
        # print("output", output.shape)

        return output, output_2dof, feature


class DifferentiableKalmanSmoothFixed(nn.Module):
    def __init__(self, num_channels=1, alpha=0.95):
        super().__init__()
        # 扩展成每个通道都有一个 alpha 值
        alpha_tensor = torch.full((1, num_channels, 1), alpha)
        self.register_buffer('alpha', alpha_tensor)

    def forward(self, x):
        """
        x: (B, C, T)
        输出: (B, C, T)
        """
        B, C, T = x.shape
        alpha = self.alpha  # 固定 alpha

        smoothed = [x[:, :, 0:1]]
        prev = x[:, :, 0:1]
        for t in range(1, T):
            new_val = alpha * prev + (1 - alpha) * x[:, :, t:t+1]
            smoothed.append(new_val)
            prev = new_val

        smoothed = torch.cat(smoothed, dim=2)
        return smoothed


class UNetWithSmooth(nn.Module):
    def __init__(self):
        super().__init__()
        self.unet = UNet()  # 你的原始网络
        self.smooth_layer_main = DifferentiableKalmanSmoothFixed(num_channels=1, alpha=0.95)
        self.smooth_layer_2dof = DifferentiableKalmanSmoothFixed(num_channels=2, alpha=0.95)

    def forward(self, x):
        output, output_2dof, feature = self.unet(x)

        # 对两个输出都做平滑
        output_smooth = self.smooth_layer_main(output)
        output_2dof_smooth = self.smooth_layer_2dof(output_2dof)

        return output_smooth, output_2dof_smooth, feature
