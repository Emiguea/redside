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
    
    # 获取图像尺寸
    h, w = image.shape[:2]
    new_h, new_w = int(h * scale_factor), int(w * scale_factor)
    
    # 双线性插值上采样
    upsampled = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    
    return upsampled


def process_single_channel_image(image_path, output_path, scale_factor=2, 
                                  convert_to_3channel=False, normalize=False):
    """
    处理单通道红外图像
    
    Args:
        image_path: 输入图像路径
        output_path: 输出图像路径
        scale_factor: 上采样倍数
        convert_to_3channel: 是否转换为三通道
        normalize: 是否进行归一化
    """
    # 读取图像（以灰度模式读取，确保是单通道）
    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    
    if image is None:
        print(f"警告: 无法读取图像 {image_path}")
        return False
    
    # 双线性插值上采样
    image = bilinear_upsample(image, scale_factor)
    
    # 转换为三通道（如果需要）
    if convert_to_3channel:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    
    # 归一化（如果需要）
    if normalize:
        image = image.astype(np.float32) / 255.0
        image = (image * 255).astype(np.uint8)
    
    # 确保输出目录存在
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # 保存图像
    cv2.imwrite(str(output_path), image)
    
    return True


def process_dataset(input_dir, output_dir, scale_factor=2, 
                    convert_to_3channel=False, normalize=False,
                    image_extensions=['.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff']):
    """
    处理整个数据集
    
    Args:
        input_dir: 输入目录
        output_dir: 输出目录
        scale_factor: 上采样倍数
        convert_to_3channel: 是否转换为三通道
        normalize: 是否进行归一化
        image_extensions: 图像扩展名列表
    """
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    
    if not input_dir.exists():
        raise ValueError(f"输入目录不存在: {input_dir}")
    
    # 创建输出目录
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 统计信息
    total_images = 0
    processed_images = 0
    failed_images = 0
    
    # 获取所有图像文件
    image_files = []
    for ext in image_extensions:
        image_files.extend(list(input_dir.rglob(f"*{ext}")))
        image_files.extend(list(input_dir.rglob(f"*{ext.upper()}")))
    
    # 去重
    image_files = list(set(image_files))
    total_images = len(image_files)
    
    print(f"找到 {total_images} 张图像")
    print(f"上采样倍数: {scale_factor}")
    print(f"转换为三通道: {convert_to_3channel}")
    print(f"归一化: {normalize}")
    print("开始处理...")
    
    # 处理图像
    for image_path in tqdm(image_files, desc="处理图像"):
        # 计算相对路径
        rel_path = image_path.relative_to(input_dir)
        output_path = output_dir / rel_path
        
        # 处理图像
        success = process_single_channel_image(
            image_path=image_path,
            output_path=output_path,
            scale_factor=scale_factor,
            convert_to_3channel=convert_to_3channel,
            normalize=normalize
        )
        
        if success:
            processed_images += 1
        else:
            failed_images += 1
    
    # 打印统计信息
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
    
    # 创建输出目录
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 复制标签文件
    label_files = list(label_dir.rglob("*.txt"))
    print(f"找到 {len(label_files)} 个标签文件")
    
    for label_file in tqdm(label_files, desc="复制标签"):
        rel_path = label_file.relative_to(label_dir)
        output_path = output_dir / rel_path
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # 读取标签内容
        with open(label_file, 'r') as f:
            content = f.read()
        
        # 写入输出文件
        with open(output_path, 'w') as f:
            f.write(content)


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='红外小目标检测数据预处理脚本')
    
    # 主要参数
    parser.add_argument('--input_dir', type=str, required=True,
                        help='输入数据集目录')
    parser.add_argument('--output_dir', type=str, required=True,
                        help='输出数据集目录')
    parser.add_argument('--scale_factor', type=float, default=2.0,
                        help='上采样倍数（默认2.0）')
    parser.add_argument('--convert_to_3channel', action='store_true',
                        help='转换为三通道图像')
    parser.add_argument('--normalize', action='store_true',
                        help='对图像进行归一化')
    
    # 标签处理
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
    
    # 处理图像
    process_dataset(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        scale_factor=args.scale_factor,
        convert_to_3channel=args.convert_to_3channel,
        normalize=args.normalize
    )
    
    # 处理标签（如果需要）
    if args.label_dir:
        label_output_dir = args.label_output_dir or args.output_dir
        print("\n处理标签文件...")
        create_label_mapping(args.label_dir, label_output_dir)
    
    print("\n预处理完成！")


if __name__ == '__main__':
    main()
