"""
噪声过滤模块
提供多种去噪算法
"""

import cv2
import numpy as np


class NoiseFilter:
    """噪声过滤类"""

    @staticmethod
    def apply_median_blur(image, kernel_size=5):
        """
        中值滤波 - 对椒盐噪声特别有效

        参数:
            image: 输入图像
            kernel_size: 滤波器大小（奇数）

        返回:
            处理后的图像
        """
        try:
            if image is None:
                raise ValueError("输入图像为空")

            # 确保核大小为奇数
            if kernel_size % 2 == 0:
                kernel_size += 1

            return cv2.medianBlur(image, kernel_size)

        except Exception as e:
            print(f"中值滤波失败: {e}")
            return image

    @staticmethod
    def apply_gaussian_blur(image, kernel_size=5, sigma=0):
        """
        高斯滤波 - 对高斯噪声有效

        参数:
            image: 输入图像
            kernel_size: 滤波器大小（奇数）
            sigma: 标准差（0表示自动计算）

        返回:
            处理后的图像
        """
        try:
            if image is None:
                raise ValueError("输入图像为空")

            # 确保核大小为奇数
            if kernel_size % 2 == 0:
                kernel_size += 1

            return cv2.GaussianBlur(image, (kernel_size, kernel_size), sigma)

        except Exception as e:
            print(f"高斯滤波失败: {e}")
            return image

    @staticmethod
    def apply_bilateral_filter(image, d=9, sigma_color=75, sigma_space=75):
        """
        双边滤波 - 在去噪的同时保持边缘

        参数:
            image: 输入图像
            d: 每个像素邻域的直径
            sigma_color: 颜色空间的标准差
            sigma_space: 坐标空间的标准差

        返回:
            处理后的图像
        """
        try:
            if image is None:
                raise ValueError("输入图像为空")

            return cv2.bilateralFilter(image, d, sigma_color, sigma_space)

        except Exception as e:
            print(f"双边滤波失败: {e}")
            return image

    @staticmethod
    def apply_nl_means(image, h=10, template_window_size=7, search_window_size=21):
        """
        非局部均值去噪（Non-Local Means）
        参考论文：Buades, Coll, Morel "A non-local algorithm for image denoising"

        参数:
            image: 输入图像
            h: 滤波器强度参数
            template_window_size: 模板窗口大小
            search_window_size: 搜索窗口大小

        返回:
            处理后的图像
        """
        try:
            if image is None:
                raise ValueError("输入图像为空")

            return cv2.fastNlMeansDenoising(
                image,
                h=h,
                templateWindowSize=template_window_size,
                searchWindowSize=search_window_size
            )

        except Exception as e:
            print(f"非局部均值去噪失败: {e}")
            return image

    @staticmethod
    def apply_nl_means_colored(image, h=10, h_color=10,
                               template_window_size=7, search_window_size=21):
        """
        非局部均值去噪（彩色版本）

        参数:
            image: 输入图像（彩色）
            h: 亮度分量滤波器强度
            h_color: 颜色分量滤波器强度
            template_window_size: 模板窗口大小
            search_window_size: 搜索窗口大小

        返回:
            处理后的图像
        """
        try:
            if image is None:
                raise ValueError("输入图像为空")

            if len(image.shape) != 3:
                return NoiseFilter.apply_nl_means(image, h, template_window_size, search_window_size)

            return cv2.fastNlMeansDenoisingColored(
                image,
                h=h,
                hColor=h_color,
                templateWindowSize=template_window_size,
                searchWindowSize=search_window_size
            )

        except Exception as e:
            print(f"彩色非局部均值去噪失败: {e}")
            return image

    @staticmethod
    def detect_noise_type(image):
        """
        检测噪声类型（简化版本）

        参数:
            image: 输入图像

        返回:
            噪声类型字符串
        """
        try:
            if image is None or len(image.shape) != 2:
                return "unknown"

            # 计算图像的统计特性
            mean_val = np.mean(image)
            std_val = np.std(image)

            # 简单的噪声类型判断（实际应用中需要更复杂的算法）
            if std_val < 10:
                return "low_noise"
            elif std_val < 30:
                return "gaussian_noise"
            else:
                return "salt_pepper_noise"

        except Exception as e:
            print(f"噪声类型检测失败: {e}")
            return "unknown"