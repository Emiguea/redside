import torch
import torch.nn as nn
import torch.nn.functional as F
from ultralytics.nn.modules import Conv, C2f, SPPF, Concat, Detect


class BilinearUpsample(nn.Module):
    """双线性插值上采样模块"""
    
    def __init__(self, scale_factor=2):
        super().__init__()
        self.scale_factor = scale_factor
    
    def forward(self, x):
        return F.interpolate(x, scale_factor=self.scale_factor, mode='bilinear', align_corners=False)


class SingleChannelAdapter(nn.Module):
    """单通道输入适配器 - 将单通道转换为三通道以适配预训练模型"""
    
    def __init__(self):
        super().__init__()
        # 1x1卷积将单通道转换为三通道，保持空间尺寸不变
        self.conv = nn.Conv2d(1, 3, kernel_size=1, stride=1, padding=0, bias=False)
        # 初始化权重，使得转换尽可能保留原始信息
        nn.init.constant_(self.conv.weight, 1.0 / 3.0)
    
    def forward(self, x):
        # x 形状: [B, 1, H, W]
        return self.conv(x)  # 输出形状: [B, 3, H, W]


class PreprocessPipeline(nn.Module):
    """预处理管道：双线性插值上采样 + 单通道转三通道"""
    
    def __init__(self, upsample_scale=2):
        super().__init__()
        self.upsample = BilinearUpsample(scale_factor=upsample_scale)
        self.channel_adapter = SingleChannelAdapter()
    
    def forward(self, x):
        # x 形状: [B, 1, H, W]
        x = self.upsample(x)  # 上采样
        x = self.channel_adapter(x)  # 转换为三通道
        return x


def build_small_target_model(cfg_path, nc=1, device='cpu'):
    """
    构建小目标检测模型
    包含：
    1. 预处理管道（双线性插值上采样 + 单通道转三通道）
    2. 基于YOLOv8-nano的检测模型
    3. 小目标优化的anchor配置
    
    Args:
        cfg_path: 模型配置文件路径
        nc: 类别数量
        device: 运行设备
    
    Returns:
        构建好的模型
    """
    from ultralytics.nn.tasks import parse_model
    import yaml
    
    # 加载模型配置
    with open(cfg_path, 'r') as f:
        cfg = yaml.safe_load(f)
    
    # 构建预处理管道
    preprocess = PreprocessPipeline(upsample_scale=2)
    
    # 构建YOLOv8模型
    model, saved = parse_model(cfg, ch=3, verbose=False)
    
    # 组合模型
    class SmallTargetModel(nn.Module):
        def __init__(self, preprocess, backbone_head):
            super().__init__()
            self.preprocess = preprocess
            self.model = backbone_head
        
        def forward(self, x, augment=False, profile=False, visualize=False):
            x = self.preprocess(x)
            return self.model(x, augment=augment, profile=profile, visualize=visualize)
    
    # 创建完整模型
    full_model = SmallTargetModel(preprocess, model)
    
    return full_model


def freeze_backbone_layers(model, num_layers=20):
    """
    冻结骨干网络的前N层
    
    Args:
        model: 完整模型
        num_layers: 要冻结的层数
    """
    # 获取骨干网络部分（model.model是YOLOv8的主模型）
    # 注意：这里假设模型结构是标准的YOLOv8结构
    # 骨干网络通常是前10层左右，但我们冻结更多层以保留预训练特征
    
    frozen_count = 0
    for name, param in model.named_parameters():
        # 冻结预处理管道和骨干网络的层
        if 'preprocess' in name or ('model' in name and frozen_count < num_layers):
            param.requires_grad = False
            frozen_count += 1
        else:
            param.requires_grad = True
    
    print(f"已冻结 {frozen_count} 层参数")
    return model
