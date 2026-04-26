import os
import cv2
import numpy as np
from pathlib import Path
import argparse
from tqdm import tqdm


def bilinear_upsample(image, scale_factor=2):
    """
    对图像进行双线性插值上采样
    
    Args:
        image: 输入图像（numpy数组）
        scale_factor: 上采样倍数
    
    Returns:
        上采样后的图像
    """
    if image is None:
        raise ValueError("输入图像为空")
    
    h, w = image.shape[:2]
    new_h, new_w = int(h * scale_factor), int(w * scale_factor)
    
    upsampled = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    
    return upsampled


def equalize_histogram(image):
    """
    全局直方图均衡化 - 增强红外图像对比度
    
    Args:
        image: 输入灰度图像（单通道）
    
    Returns:
        对比度增强后的图像
    """
    if len(image.shape) == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    enhanced = cv2.equalizeHist(image)
    
    return enhanced


def apply_clahe(image, clip_limit=2.0, tile_grid_size=(8, 8)):
    """
    自适应直方图均衡化（CLAHE）- 增强红外图像对比度，避免过度增强噪声
    
    Args:
        image: 输入灰度图像（单通道）
        clip_limit: 对比度限制阈值，超过此值的对比度会被裁剪
        tile_grid_size: 网格大小，图像被分成多少个小块进行均衡化
    
    Returns:
        对比度增强后的图像
    """
    if len(image.shape) == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    enhanced = clahe.apply(image)
    
    return enhanced


def enhance_contrast(image, method='clahe', clip_limit=2.0, tile_grid_size=(8, 8)):
    """
    增强图像对比度
    
    Args:
        image: 输入图像
        method: 增强方法，可选 'clahe' 或 'equalize'
        clip_limit: CLAHE的对比度限制阈值（仅适用于CLAHE方法）
        tile_grid_size: CLAHE的网格大小（仅适用于CLAHE方法）
    
    Returns:
        对比度增强后的图像
    """
    if method == 'equalize':
        return equalize_histogram(image)
    elif method == 'clahe':
        return apply_clahe(image, clip_limit=clip_limit, tile_grid_size=tile_grid_size)
    else:
        raise ValueError(f"未知的对比度增强方法: {method}，可选 'clahe' 或 'equalize'")


def process_single_channel_image(image_path, output_path, scale_factor=2, 
                                  convert_to_3channel=False, 
                                  enhance_method=None,
                                  clahe_clip_limit=2.0,
                                  clahe_tile_grid_size=8):
    """
    处理单通道红外图像
    
    Args:
        image_path: 输入图像路径
        output_path: 输出图像路径
        scale_factor: 上采样倍数
        convert_to_3channel: 是否转换为三通道
        enhance_method: 对比度增强方法，可选 'clahe', 'equalize' 或 None（不增强）
        clahe_clip_limit: CLAHE的对比度限制阈值
        clahe_tile_grid_size: CLAHE的网格大小
    """
    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    
    if image is None:
        print(f"警告: 无法读取图像 {image_path}")
        return False
    
    image = bilinear_upsample(image, scale_factor)
    
    if enhance_method:
        image = enhance_contrast(
            image, 
            method=enhance_method,
            clip_limit=clahe_clip_limit,
            tile_grid_size=(clahe_tile_grid_size, clahe_tile_grid_size)
        )
    
    if convert_to_3channel:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    cv2.imwrite(str(output_path), image)
    
    return True


def process_dataset(input_dir, output_dir, scale_factor=2, 
                    convert_to_3channel=False, 
                    enhance_method=None,
                    clahe_clip_limit=2.0,
                    clahe_tile_grid_size=8,
                    image_extensions=['.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff']):
    """
    处理整个数据集
    
    Args:
        input_dir: 输入目录
        output_dir: 输出目录
        scale_factor: 上采样倍数
        convert_to_3channel: 是否转换为三通道
        enhance_method: 对比度增强方法，可选 'clahe', 'equalize' 或 None（不增强）
        clahe_clip_limit: CLAHE的对比度限制阈值
        clahe_tile_grid_size: CLAHE的网格大小
        image_extensions: 图像扩展名列表
    """
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    
    if not input_dir.exists():
        raise ValueError(f"输入目录不存在: {input_dir}")
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    total_images = 0
    processed_images = 0
    failed_images = 0
    
    image_files = []
    for ext in image_extensions:
        image_files.extend(list(input_dir.rglob(f"*{ext}")))
        image_files.extend(list(input_dir.rglob(f"*{ext.upper()}")))
    
    image_files = list(set(image_files))
    total_images = len(image_files)
    
    print(f"找到 {total_images} 张图像")
    print(f"上采样倍数: {scale_factor}")
    print(f"转换为三通道: {convert_to_3channel}")
    
    if enhance_method:
        print(f"对比度增强方法: {enhance_method}")
        if enhance_method == 'clahe':
            print(f"CLAHE参数: clip_limit={clahe_clip_limit}, tile_grid_size={clahe_tile_grid_size}")
    else:
        print("对比度增强: 禁用")
    
    print("开始处理...")
    
    for image_path in tqdm(image_files, desc="处理图像"):
        rel_path = image_path.relative_to(input_dir)
        output_path = output_dir / rel_path
        
        success = process_single_channel_image(
            image_path=image_path,
            output_path=output_path,
            scale_factor=scale_factor,
            convert_to_3channel=convert_to_3channel,
            enhance_method=enhance_method,
            clahe_clip_limit=clahe_clip_limit,
            clahe_tile_grid_size=clahe_tile_grid_size
        )
        
        if success:
            processed_images += 1
        else:
            failed_images += 1
    
    print("\n" + "=" * 50)
    print("处理完成！")
    print("=" * 50)
    print(f"总图像数: {total_images}")
    print(f"成功处理: {processed_images}")
    print(f"处理失败: {failed_images}")
    print(f"输出目录: {output_dir}")


def create_label_mapping(label_dir, output_dir):
    """
    创建标签映射（复制标签文件到输出目录）
    
    Args:
        label_dir: 标签目录
        output_dir: 输出目录
    """
    label_dir = Path(label_dir)
    output_dir = Path(output_dir)
    
    if not label_dir.exists():
        print(f"警告: 标签目录不存在: {label_dir}")
        return
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    label_files = list(label_dir.rglob("*.txt"))
    print(f"找到 {len(label_files)} 个标签文件")
    
    for label_file in tqdm(label_files, desc="复制标签"):
        rel_path = label_file.relative_to(label_dir)
        output_path = output_dir / rel_path
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(label_file, 'r') as f:
            content = f.read()
        
        with open(output_path, 'w') as f:
            f.write(content)


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(
        description='红外小目标检测数据预处理脚本',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='''
示例:
  # 基础处理：双线性插值上采样2倍
  python data_preprocessing.py --input_dir ./datasets/images --output_dir ./datasets/processed
  
  # 使用CLAHE增强对比度（推荐用于红外图像）
  python data_preprocessing.py --input_dir ./datasets/images --output_dir ./datasets/processed --enhance clahe
  
  # 使用CLAHE并自定义参数
  python data_preprocessing.py --input_dir ./datasets/images --output_dir ./datasets/processed --enhance clahe --clahe_clip_limit 3.0 --clahe_tile_grid_size 16
  
  # 使用全局直方图均衡化
  python data_preprocessing.py --input_dir ./datasets/images --output_dir ./datasets/processed --enhance equalize
  
  # 完整处理：上采样 + CLAHE增强 + 转换为三通道
  python data_preprocessing.py --input_dir ./datasets/images --output_dir ./datasets/processed --scale_factor 2 --enhance clahe --convert_to_3channel
        '''
    )
    
    parser.add_argument('--input_dir', type=str, required=True,
                        help='输入数据集目录')
    parser.add_argument('--output_dir', type=str, required=True,
                        help='输出数据集目录')
    parser.add_argument('--scale_factor', type=float, default=2.0,
                        help='上采样倍数（默认2.0）')
    parser.add_argument('--convert_to_3channel', action='store_true',
                        help='转换为三通道图像（适用于需要三通道输入的模型）')
    
    enhance_group = parser.add_mutually_exclusive_group()
    enhance_group.add_argument('--enhance', type=str, choices=['clahe', 'equalize'],
                               help='对比度增强方法：clahe（自适应直方图均衡化，推荐）或 equalize（全局直方图均衡化）')
    enhance_group.add_argument('--no_enhance', action='store_true',
                               help='禁用对比度增强')
    
    parser.add_argument('--clahe_clip_limit', type=float, default=2.0,
                        help='CLAHE的对比度限制阈值（默认2.0），值越大对比度越强')
    parser.add_argument('--clahe_tile_grid_size', type=int, default=8,
                        help='CLAHE的网格大小（默认8），值越小局部增强效果越强')
    
    parser.add_argument('--label_dir', type=str, default=None,
                        help='标签文件目录（如果与图像目录不同）')
    parser.add_argument('--label_output_dir', type=str, default=None,
                        help='标签文件输出目录')
    
    return parser.parse_args()


def main():
    """主函数"""
    args = parse_args()
    
    print("=" * 50)
    print("红外小目标检测数据预处理")
    print("=" * 50)
    
    enhance_method = None
    if args.enhance:
        enhance_method = args.enhance
    elif not args.no_enhance:
        print("\n提示: 红外图像通常对比度较低，建议使用对比度增强")
        print("使用 --enhance clahe 启用自适应直方图均衡化（推荐）")
        print("使用 --enhance equalize 启用全局直方图均衡化")
        print("使用 --no_enhance 禁用对比度增强\n")
    
    process_dataset(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        scale_factor=args.scale_factor,
        convert_to_3channel=args.convert_to_3channel,
        enhance_method=enhance_method,
        clahe_clip_limit=args.clahe_clip_limit,
        clahe_tile_grid_size=args.clahe_tile_grid_size
    )
    
    if args.label_dir:
        label_output_dir = args.label_output_dir or args.output_dir
        print("\n处理标签文件...")
        create_label_mapping(args.label_dir, label_output_dir)
    
    print("\n预处理完成！")


if __name__ == '__main__':
    main()
