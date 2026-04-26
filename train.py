import os
import sys
import torch
import argparse
import yaml
from pathlib import Path

# 添加当前目录到Python路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from ultralytics import YOLO
from custom_model import build_small_target_model, freeze_backbone_layers


def load_config(config_path):
    """加载配置文件"""
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    return config


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='红外小目标检测训练脚本')
    parser.add_argument('--config', type=str, default='train_config.yaml',
                        help='训练配置文件路径')
    parser.add_argument('--data_config', type=str, default='data.yaml',
                        help='数据配置文件路径')
    parser.add_argument('--model_config', type=str, default='yolov8n_small_target.yaml',
                        help='模型配置文件路径')
    parser.add_argument('--imgsz', type=int, default=None,
                        help='输入图像尺寸（640或1280）')
    parser.add_argument('--epochs', type=int, default=None,
                        help='训练轮数')
    parser.add_argument('--batch', type=int, default=None,
                        help='批次大小')
    parser.add_argument('--device', type=str, default='',
                        help='训练设备（''表示自动，'cpu'表示CPU，'0'表示GPU 0）')
    parser.add_argument('--freeze', type=int, default=20,
                        help='冻结前N层骨干网络')
    parser.add_argument('--use_custom_model', action='store_true',
                        help='使用自定义模型（包含单通道适配和上采样）')
    return parser.parse_args()


def train():
    """主训练函数"""
    args = parse_args()
    
    # 加载配置文件
    config = load_config(args.config)
    
    # 覆盖配置中的参数
    if args.imgsz is not None:
        config['imgsz'] = args.imgsz
    if args.epochs is not None:
        config['epochs'] = args.epochs
    if args.batch is not None:
        config['batch'] = args.batch
    if args.device:
        config['device'] = args.device
    
    # 打印配置信息
    print("=" * 50)
    print("红外小目标检测训练配置")
    print("=" * 50)
    print(f"图像尺寸: {config['imgsz']}")
    print(f"训练轮数: {config['epochs']}")
    print(f"批次大小: {config['batch']}")
    print(f"优化器: {config.get('optimizer', 'SGD')}")
    print(f"学习率调度器: {'余弦退火' if config.get('cos_lr', True) else '默认'}")
    print(f"冻结层数: {args.freeze}")
    print(f"使用自定义模型: {args.use_custom_model}")
    print("=" * 50)
    
    # 检查是否使用自定义模型
    if args.use_custom_model:
        # 使用自定义模型（包含单通道适配和双线性插值上采样）
        print("\n构建自定义模型...")
        model = build_small_target_model(
            cfg_path=args.model_config,
            nc=1,  # 单类别
            device=config.get('device', 'cpu')
        )
        
        # 冻结骨干网络层
        if args.freeze > 0:
            model = freeze_backbone_layers(model, num_layers=args.freeze)
        
        # 加载预训练权重（如果需要）
        if config.get('pretrained', True):
            print("\n加载COCO预训练权重...")
            # 注意：这里需要处理预训练权重的加载
            # 由于自定义模型结构与标准YOLOv8不同，需要选择性加载权重
            try:
                pretrained = YOLO('yolov8n.pt')
                pretrained_dict = pretrained.model.state_dict()
                model_dict = model.state_dict()
                
                # 只加载匹配的权重
                matched_dict = {k: v for k, v in pretrained_dict.items() 
                              if k in model_dict and model_dict[k].shape == v.shape}
                model_dict.update(matched_dict)
                model.load_state_dict(model_dict)
                print(f"成功加载 {len(matched_dict)} 个预训练权重参数")
            except Exception as e:
                print(f"加载预训练权重时出错: {e}")
                print("将从头开始训练...")
        
        # 这里需要注意：自定义模型需要特殊处理才能与YOLO训练器兼容
        # 对于简化版本，我们使用标准YOLOv8模型，但在数据加载时进行预处理
        print("\n注意：自定义模型与YOLO训练器的兼容性需要进一步测试")
        print("建议使用标准YOLOv8模型结合数据预处理管道")
        
    else:
        # 使用标准YOLOv8模型
        print("\n加载标准YOLOv8-nano模型...")
        
        # 初始化模型
        if config.get('pretrained', True):
            model = YOLO('yolov8n.pt')  # 加载预训练模型
            print("已加载COCO预训练权重")
        else:
            model = YOLO('yolov8n.yaml')  # 从头开始构建
        
        # 冻结骨干网络层
        if args.freeze > 0:
            print(f"\n冻结前 {args.freeze} 层骨干网络...")
            # 方法1: 使用YOLO的freeze参数
            # 方法2: 手动冻结层
            frozen_count = 0
            for name, param in model.model.named_parameters():
                # 冻结前N层（骨干网络部分）
                if frozen_count < args.freeze:
                    param.requires_grad = False
                    frozen_count += 1
                else:
                    param.requires_grad = True
            print(f"已冻结 {frozen_count} 层参数")
    
    # 准备训练参数
    train_args = {
        'data': args.data_config,
        'epochs': config['epochs'],
        'imgsz': config['imgsz'],
        'batch': config['batch'],
        'device': config.get('device', ''),
        'workers': config.get('workers', 8),
        'optimizer': config.get('optimizer', 'SGD'),
        'lr0': config.get('lr0', 0.01),
        'lrf': config.get('lrf', 0.01),
        'momentum': config.get('momentum', 0.937),
        'weight_decay': config.get('weight_decay', 0.0005),
        'warmup_epochs': config.get('warmup_epochs', 3.0),
        'cos_lr': config.get('cos_lr', True),
        'box': config.get('box', 7.5),
        'cls': config.get('cls', 0.5),
        'dfl': config.get('dfl', 1.5),
        'patience': config.get('patience', 50),
        'save': config.get('save', True),
        'save_period': config.get('save_period', -1),
        'cache': config.get('cache', False),
        'project': config.get('project', 'runs/train'),
        'name': config.get('name', 'exp'),
        'exist_ok': config.get('exist_ok', False),
        'pretrained': config.get('pretrained', True),
        'verbose': config.get('verbose', True),
        'seed': config.get('seed', 0),
        'deterministic': config.get('deterministic', True),
        'single_cls': config.get('single_cls', True),
        'rect': config.get('rect', False),
        'close_mosaic': config.get('close_mosaic', 10),
        'resume': config.get('resume', False),
        'amp': config.get('amp', True),
        'fraction': config.get('fraction', 1.0),
        'profile': config.get('profile', False),
        'freeze': args.freeze,  # YOLO的freeze参数
        'multi_scale': config.get('multi_scale', False),
        'val': config.get('val', True),
        'split': config.get('split', 'val'),
        'save_json': config.get('save_json', False),
        'save_hybrid': config.get('save_hybrid', False),
        'conf': config.get('conf', 0.001),
        'iou': config.get('iou', 0.6),
        'max_det': config.get('max_det', 300),
        'half': config.get('half', False),
        'dnn': config.get('dnn', False),
        'plots': config.get('plots', True),
    }
    
    # 开始训练
    print("\n" + "=" * 50)
    print("开始训练...")
    print("=" * 50 + "\n")
    
    try:
        results = model.train(**train_args)
        print("\n训练完成！")
        print(f"训练结果保存在: {results.save_dir}")
        
        # 打印一些关键指标
        if hasattr(results, 'box'):
            print(f"边界框mAP50: {results.box.map50:.4f}")
            print(f"边界框mAP50-95: {results.box.map:.4f}")
        
    except Exception as e:
        print(f"\n训练过程中出错: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
    
    return results


if __name__ == '__main__':
    train()
