import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tm


class PairwiseAttentionModule(nn.Module):
    def __init__(self, in_channels, inter_channels):
        super(PairwiseAttentionModule, self).__init__()

        self.conv_q = nn.Conv2d(in_channels, inter_channels, kernel_size=1)
        self.conv_k = nn.Conv2d(in_channels, inter_channels, kernel_size=1)
        self.conv_v = nn.Conv2d(in_channels, inter_channels, kernel_size=1)

    def forward(self, s1, s2):
        # Apply convolution to get q, k, v
        q1 = self.conv_q(s1)
        k2 = self.conv_k(s2)
        v2 = self.conv_v(s2)

        # Get shapes
        b, c, h, w = q1.size()

        # Flatten and transpose q, k, v for attention calculation
        q1_flat = q1.view(b, c, -1).transpose(1, 2)  # (b, h*w, c)
        k2_flat = k2.view(b, c, -1)  # (b, c, h*w)
        v2_flat = v2.view(b, c, -1)  # (b, c, h*w)

        # Compute attention scores and weighted sum
        attn_scores = torch.bmm(q1_flat, k2_flat)  # (b, h*w, h*w)
        attn_scores = F.softmax(attn_scores, dim=-1)
        attn_out = torch.bmm(attn_scores, v2_flat.transpose(1, 2))  # (b, h*w, c)

        # Reshape back to original size
        attn_out = attn_out.transpose(1, 2).view(b, c, h, w)  # (b, c, h, w)
        return attn_out

class MultiPseudoLabelAttention(nn.Module):
    def __init__(self, in_channels, inter_channels):
        super(MultiPseudoLabelAttention, self).__init__()
        self.pairwise_attention = PairwiseAttentionModule(in_channels, inter_channels)

    def forward(self, s1, s2, s3, s4):
        # Apply pairwise attention for each pair of pseudo-labels
        s1_s2_attn = self.pairwise_attention(s1, s2)
        s1_s3_attn = self.pairwise_attention(s1, s3)
        s1_s4_attn = self.pairwise_attention(s1, s4)

        s2_s3_attn = self.pairwise_attention(s2, s3)
        s2_s4_attn = self.pairwise_attention(s2, s4)

        s3_s4_attn = self.pairwise_attention(s3, s4)

        # Aggregate the pairwise attention outputs (this step can be adjusted based on your needs)
        aggregated_s1 = s1 + s1_s2_attn + s1_s3_attn + s1_s4_attn
        aggregated_s2 = s2 + s1_s2_attn + s2_s3_attn + s2_s4_attn
        aggregated_s3 = s3 + s1_s3_attn + s2_s3_attn + s3_s4_attn
        aggregated_s4 = s4 + s1_s4_attn + s2_s4_attn + s3_s4_attn

        return aggregated_s1, aggregated_s2, aggregated_s3, aggregated_s4


class CrossAttentionModule(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(CrossAttentionModule, self).__init__()
        self.query_conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        self.key_conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        self.value_conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, f, s):
        q = self.query_conv(f)
        k = self.key_conv(s)
        v = self.value_conv(s)

        b, c, h, w = q.size()

        q_flat = q.view(b, c, -1).transpose(1, 2)  # (b, h*w, c)
        k_flat = k.view(b, c, -1)  # (b, c, h*w)
        v_flat = v.view(b, c, -1)  # (b, c, h*w)

        attn_scores = torch.bmm(q_flat, k_flat)  # (b, h*w, h*w)
        attn_scores = F.softmax(attn_scores, dim=-1)
        attn_out = torch.bmm(attn_scores, v_flat.transpose(1, 2))  # (b, h*w, c)
        attn_out = attn_out.transpose(1, 2).view(b, c, h, w)  # 恢复为 (b, c, h, w)

        return attn_out


class UncertaintyModule(nn.Module):
    def __init__(self, in_channels):
        super(UncertaintyModule, self).__init__()
        self.cross_attention = CrossAttentionModule(in_channels, in_channels)
        self.MultiPseudoLabelAttention = MultiPseudoLabelAttention(in_channels, in_channels)
        # 使用同一个卷积层生成不确定性图
        self.uncertainty_conv = nn.Conv2d(in_channels * 2, 256, kernel_size=1)  # 512 -> 256

    def forward(self, f, s1, s2, s3, s4):

        # 自注意力模块进行伪标签间交互
        attn_out1,attn_out2,attn_out3,attn_out4 = self.MultiPseudoLabelAttention(s1,s2,s3,s4)

        # 使用 cat 进行融合
        s1_fused = torch.cat([s1, attn_out1], dim=1)
        s2_fused = torch.cat([s2, attn_out2], dim=1)
        s3_fused = torch.cat([s3, attn_out3], dim=1)
        s4_fused = torch.cat([s4, attn_out4], dim=1)

        # 生成不确定性图
        sigma1 = self.uncertainty_conv(s1_fused)
        sigma2 = self.uncertainty_conv(s2_fused)
        sigma3 = self.uncertainty_conv(s3_fused)
        sigma4 = self.uncertainty_conv(s4_fused)

        return sigma1, sigma2, sigma3, sigma4


class ResFCN(nn.Module):
    def __init__(self):
        super(ResFCN, self).__init__()
        self.resnet = tm.resnet50(pretrained=True)
        #checkpoint = torch.load('cl_check/r-50-1000ep.pth.tar', map_location="cpu")
        #self.resnet.load_state_dict(checkpoint['state_dict'], strict=False)

        self.UM_8 = UncertaintyModule(in_channels=256)
        self.UM_16 = UncertaintyModule(in_channels=256)
        self.UM_32 = UncertaintyModule(in_channels=256)

        # 定义 sigma 特征提取部分
        self.sigma_conv = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1)
        )

        self.sigma_conv3 = nn.Conv2d(256, 256, kernel_size=3, stride=2, padding=1)
        self.sigma_conv4 = nn.Conv2d(256, 256, kernel_size=3, stride=2, padding=1)

        # 用于不同分辨率的特征映射
        self.score_32s = nn.Conv2d(2048, 256, kernel_size=1)
        self.score_16s = nn.Conv2d(1024, 256, kernel_size=1)
        self.score_8s = nn.Conv2d(512, 256, kernel_size=1)

        # Segmentation prediction head
        self.sigma_out_conv = nn.Conv2d(256, 1, kernel_size=1)
        self.mu_conv = nn.Conv2d(256, 1, kernel_size=1)


    def upsample_features(self, img_low, img_high):
        return img_low + F.interpolate(img_high, size=img_low.size()[2:], mode="bilinear", align_corners=True)

    def forward(self, img, sigma1, sigma2, sigma3, sigma4):
        img = self.resnet.conv1(img)
        img = self.resnet.maxpool(img)
        img = self.resnet.layer1(img)
        img = self.resnet.layer2(img)

        # 特征提取和 Sigma 处理
        sigma1 = self.sigma_conv(sigma1)
        sigma2 = self.sigma_conv(sigma2)
        sigma3 = self.sigma_conv(sigma3)
        sigma4 = self.sigma_conv(sigma4)

        img_8 = self.score_8s(img)

        img = self.resnet.layer3(img)
        sigma1 = self.sigma_conv3(sigma1)
        sigma2 = self.sigma_conv3(sigma2)
        sigma3 = self.sigma_conv3(sigma3)
        sigma4 = self.sigma_conv3(sigma4)

        img_16 = self.score_16s(img)
        sigma1_16, sigma2_16, sigma3_16, sigma4_16 = self.UM_16(img_16, sigma1, sigma2, sigma3, sigma4)

        img = self.resnet.layer4(img)
        sigma1 = self.sigma_conv4(sigma1)
        sigma2 = self.sigma_conv4(sigma2)
        sigma3 = self.sigma_conv4(sigma3)
        sigma4 = self.sigma_conv4(sigma4)

        img_32 = self.score_32s(img)
        sigma1_32, sigma2_32, sigma3_32, sigma4_32 = self.UM_32(img_32, sigma1, sigma2, sigma3, sigma4)
        # Upsampling
        img_16 = self.upsample_features(img_16, img_32)
        img_8 = self.upsample_features(img_8, img_16)

        sigma1_8, sigma2_8, sigma3_8, sigma4_8 = self.UM_8(img_8, sigma1, sigma2, sigma3, sigma4)

        img_upsampled = F.interpolate(img_8, size=(224, 224), mode="bilinear", align_corners=True)


        sigma1_16 = self.upsample_features(sigma1_16, sigma1_32)
        sigma1_8 = self.upsample_features(sigma1_8, sigma1_16)
        sigma1_upsampled = F.interpolate(sigma1_8, size=(224, 224), mode="bilinear", align_corners=True)

        # 修复遗漏的sigma2_32, sigma3_32, sigma4_32
        sigma2_16 = self.upsample_features(sigma2_16, sigma2_32)
        sigma2_8 = self.upsample_features(sigma2_8, sigma2_16)
        sigma2_upsampled = F.interpolate(sigma2_8, size=(224, 224), mode="bilinear", align_corners=True)

        sigma3_16 = self.upsample_features(sigma3_16, sigma3_32)
        sigma3_8 = self.upsample_features(sigma3_8, sigma3_16)
        sigma3_upsampled = F.interpolate(sigma3_8, size=(224, 224), mode="bilinear", align_corners=True)

        sigma4_16 = self.upsample_features(sigma4_16, sigma4_32)
        sigma4_8 = self.upsample_features(sigma4_8, sigma4_16)
        sigma4_upsampled = F.interpolate(sigma4_8, size=(224, 224), mode="bilinear", align_corners=True)

        # Segmentation prediction
        mu = torch.sigmoid(self.mu_conv(img_upsampled)).squeeze()

        sigma1_out = torch.sigmoid(self.sigma_out_conv(sigma1_upsampled)).squeeze()
        sigma2_out = torch.sigmoid(self.sigma_out_conv(sigma2_upsampled)).squeeze()
        sigma3_out = torch.sigmoid(self.sigma_out_conv(sigma3_upsampled)).squeeze()
        sigma4_out = torch.sigmoid(self.sigma_out_conv(sigma4_upsampled)).squeeze()

        return mu, sigma1_out, sigma2_out, sigma3_out, sigma4_out
