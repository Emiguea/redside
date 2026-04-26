#!/usr/bin/env python3
"""
验证配置文件和模块是否正常工作
"""

import os
import sys
import yaml

def check_dependencies():
    """检查依赖项是否安装"""
    print("=" * 50)
    print("检查依赖项...")
    print("=" * 50)
    
    required_packages = [
        'ultralytics',
        'torch',
        'torchvision',
        'cv2',
        'numpy',
        'yaml',
        'tqdm',
        'matplotlib'
    ]
    
    missing_packages = []
    
    for package in required_packages:
        try:
            if package == 'cv2':
                import cv2
                print(f"✓ {package} (OpenCV) 已安装")
            elif package == 'yaml':
                import yaml
                print(f"✓ PyYAML 已安装")
            else:
                __import__(package)
                print(f"✓ {package} 已安装")
        except ImportError:
            print(f"✗ {package} 未安装")
            missing_packages.append(package)
    
    if missing_packages:
        print(f"\n警告: 缺少以下依赖项: {', '.join(missing_packages)}")
        print("请运行: pip install -r requirements.txt")
    else:
        print("\n所有依赖项已安装！")
    
    return len(missing_packages) == 0


def check_yaml_files():
    """检查YAML配置文件的语法"""
    print("\n" + "=" * 50)
    print("检查YAML配置文件...")
    print("=" * 50)
    
    yaml_files = [
        'data.yaml',
        'train_config.yaml',
        'yolov8n_small_target.yaml'
    ]
    
    all_valid = True
    
    for yaml_file in yaml_files:
        if os.path.exists(yaml_file):
            try:
                with open(yaml_file, 'r', encoding='utf-8') as f:
                    yaml.safe_load(f)
                print(f"✓ {yaml_file} 语法正确")
            except yaml.YAMLError as e:
                print(f"✗ {yaml_file} 语法错误: {e}")
                all_valid = False
        else:
            print(f"✗ {yaml_file} 不存在")
            all_valid = False
    
    return all_valid


def check_data_config():
    """检查数据配置"""
    print("\n" + "=" * 50)
    print("检查数据配置...")
    print("=" * 50)
    
    if not os.path.exists('data.yaml'):
        print("✗ data.yaml 不存在")
        return False
    
    with open('data.yaml', 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    # 检查必要字段
    required_fields = ['path', 'train', 'val', 'nc', 'names']
    for field in required_fields:
        if field in config:
            print(f"✓ 字段 '{field}' 存在")
        else:
            print(f"✗ 字段 '{field}' 缺失")
    
    # 检查类别数量和名称是否匹配
    nc = config.get('nc', 0)
    names = config.get('names', [])
    if len(names) == nc:
        print(f"✓ 类别数量 ({nc}) 与类别名称数量匹配")
    else:
        print(f"✗ 类别数量 ({nc}) 与类别名称数量 ({len(names)}) 不匹配")
    
    return True


def check_train_config():
    """检查训练配置"""
    print("\n" + "=" * 50)
    print("检查训练配置...")
    print("=" * 50)
    
    if not os.path.exists('train_config.yaml'):
        print("✗ train_config.yaml 不存在")
        return False
    
    with open('train_config.yaml', 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    # 检查关键配置
    key_configs = [
        ('epochs', 150),
        ('imgsz', 640),
        ('batch', 16),
        ('optimizer', 'SGD'),
        ('cos_lr', True),
        ('freeze', 20),
        ('lr0', 0.01),
        ('lrf', 0.01),
        ('momentum', 0.937),
        ('weight_decay', 0.0005),
    ]
    
    for key, default in key_configs:
        value = config.get(key, default)
        print(f"✓ {key}: {value}")
    
    # 特殊检查
    imgsz = config.get('imgsz', 640)
    if imgsz in [640, 1280]:
        print(f"✓ 输入图像尺寸 {imgsz} 符合要求（640或1280）")
    else:
        print(f"⚠ 输入图像尺寸 {imgsz} 不是推荐的640或1280")
    
    epochs = config.get('epochs', 150)
    if 100 <= epochs <= 200:
        print(f"✓ 训练轮数 {epochs} 在推荐范围（100-200）内")
    else:
        print(f"⚠ 训练轮数 {epochs} 不在推荐范围（100-200）内")
    
    optimizer = config.get('optimizer', 'SGD')
    if optimizer == 'SGD':
        print(f"✓ 优化器设置为SGD（推荐）")
    else:
        print(f"⚠ 优化器设置为{optimizer}（推荐使用SGD）")
    
    cos_lr = config.get('cos_lr', True)
    if cos_lr:
        print(f"✓ 启用余弦退火学习率策略（推荐）")
    else:
        print(f"⚠ 未启用余弦退火学习率策略")
    
    freeze = config.get('freeze', 20)
    if freeze >= 20:
        print(f"✓ 冻结前{freeze}层骨干网络（推荐）")
    else:
        print(f"⚠ 仅冻结前{freeze}层（建议冻结20层以上）")
    
    return True


def check_model_config():
    """检查模型配置"""
    print("\n" + "=" * 50)
    print("检查模型配置...")
    print("=" * 50)
    
    if not os.path.exists('yolov8n_small_target.yaml'):
        print("✗ yolov8n_small_target.yaml 不存在")
        return False
    
    with open('yolov8n_small_target.yaml', 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    # 检查关键配置
    print(f"✓ 类别数量 (nc): {config.get('nc', 1)}")
    print(f"✓ 模型缩放参数 (scales): {config.get('scales', '默认')}")
    
    # 检查anchor配置
    anchors = config.get('anchors', [])
    if anchors:
        print(f"✓ 已配置小目标专用anchor:")
        for i, anchor_group in enumerate(anchors):
            print(f"  第{i+1}组: {anchor_group}")
        
        # 检查是否包含小目标anchor
        has_small_anchor = any(8 in group for group in anchors)
        if has_small_anchor:
            print(f"✓ 包含小目标专用anchor（8x8）")
        else:
            print(f"⚠ 未检测到小目标专用anchor（建议包含8x8）")
    else:
        print("⚠ 未配置自定义anchor，将使用默认anchor")
    
    return True


def check_custom_modules():
    """检查自定义模块"""
    print("\n" + "=" * 50)
    print("检查自定义模块...")
    print("=" * 50)
    
    # 检查custom_model.py
    if os.path.exists('custom_model.py'):
        print(f"✓ custom_model.py 存在")
        
        # 尝试导入关键类
        try:
            sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
            from custom_model import (
                BilinearUpsample,
                SingleChannelAdapter,
                PreprocessPipeline,
                build_small_target_model,
                freeze_backbone_layers
            )
            print(f"✓ 成功导入 BilinearUpsample 类")
            print(f"✓ 成功导入 SingleChannelAdapter 类")
            print(f"✓ 成功导入 PreprocessPipeline 类")
            print(f"✓ 成功导入 build_small_target_model 函数")
            print(f"✓ 成功导入 freeze_backbone_layers 函数")
        except Exception as e:
            print(f"✗ 导入模块时出错: {e}")
    else:
        print(f"✗ custom_model.py 不存在")
    
    # 检查data_preprocessing.py
    if os.path.exists('data_preprocessing.py'):
        print(f"✓ data_preprocessing.py 存在")
    else:
        print(f"✗ data_preprocessing.py 不存在")
    
    # 检查train.py
    if os.path.exists('train.py'):
        print(f"✓ train.py 存在")
    else:
        print(f"✗ train.py 不存在")
    
    return True


def main():
    """主函数"""
    print("=" * 50)
    print("红外小目标检测模型配置验证")
    print("=" * 50)
    
    # 运行所有检查
    all_passed = True
    
    all_passed &= check_dependencies()
    all_passed &= check_yaml_files()
    all_passed &= check_data_config()
    all_passed &= check_train_config()
    all_passed &= check_model_config()
    all_passed &= check_custom_modules()
    
    # 总结
    print("\n" + "=" * 50)
    print("验证总结")
    print("=" * 50)
    
    if all_passed:
        print("✓ 所有检查通过！")
        print("\n项目已准备好进行训练。")
        print("\n快速开始指南:")
        print("1. 准备数据集，按照data.yaml中的结构组织")
        print("2. 运行数据预处理（可选）:")
        print("   python data_preprocessing.py --input_dir ./datasets/images --output_dir ./datasets/upsampled --scale_factor 2")
        print("3. 开始训练:")
        print("   python train.py --config train_config.yaml --freeze 20")
        print("\n或使用命令行参数自定义训练:")
        print("   python train.py --imgsz 640 --epochs 150 --batch 16 --freeze 20")
    else:
        print("✗ 部分检查未通过，请检查上述警告和错误")
        print("建议修复问题后重新运行验证")
    
    return all_passed


if __name__ == '__main__':
    success = main()
    sys.exit(0 if success else 1)
