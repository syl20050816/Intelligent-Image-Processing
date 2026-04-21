"""
光照补偿模块
提供多种光照补偿算法
"""

import cv2
import numpy as np


class LightingCompensation:
    """光照补偿类"""

    @staticmethod
    def apply_clahe(image, clip_limit=2.0, grid_size=(8, 8)):
        """
        CLAHE（限制对比度自适应直方图均衡化）

        参数:
            image: 输入图像
            clip_limit: 对比度限制（默认2.0）
            grid_size: 网格大小（默认8x8）

        返回:
            处理后的图像
        """
        try:
            if image is None:
                raise ValueError("输入图像为空")

            if len(image.shape) == 3:
                # 彩色图像
                lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
                l, a, b = cv2.split(lab)

                clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=grid_size)
                cl = clahe.apply(l)

                limg = cv2.merge((cl, a, b))
                result = cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)
            else:
                # 灰度图像
                clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=grid_size)
                result = clahe.apply(image)

            return result

        except Exception as e:
            print(f"CLAHE光照补偿失败: {e}")
            return image

    @staticmethod
    def apply_gamma_correction(image, gamma=1.5):
        """
        伽马校正

        参数:
            image: 输入图像
            gamma: 伽马值（>1变暗，<1变亮）

        返回:
            处理后的图像
        """
        try:
            if image is None:
                raise ValueError("输入图像为空")

            # 归一化到[0,1]
            normalized = image.astype(np.float32) / 255.0

            # 伽马校正
            corrected = np.power(normalized, gamma)

            # 还原到[0,255]
            result = np.uint8(corrected * 255)

            return result

        except Exception as e:
            print(f"伽马校正失败: {e}")
            return image

    @staticmethod
    def apply_histogram_equalization(image):
        """
        直方图均衡化

        参数:
            image: 输入图像

        返回:
            处理后的图像
        """
        try:
            if image is None:
                raise ValueError("输入图像为空")

            if len(image.shape) == 3:
                # 彩色图像 - 对每个通道分别均衡化
                channels = cv2.split(image)
                eq_channels = []

                for ch in channels:
                    eq = cv2.equalizeHist(ch)
                    eq_channels.append(eq)

                result = cv2.merge(eq_channels)
            else:
                # 灰度图像
                result = cv2.equalizeHist(image)

            return result

        except Exception as e:
            print(f"直方图均衡化失败: {e}")
            return image

    @staticmethod
    def apply_retinex(image, sigma_list=[15, 80, 250]):
        """
        多尺度Retinex算法（MSR）
        参考论文：Jobson et al. "A multiscale retinex for bridging the gap
                 between color images and the human observation of scenes"

        参数:
            image: 输入图像
            sigma_list: 高斯模糊的尺度列表

        返回:
            处理后的图像
        """
        try:
            if image is None:
                raise ValueError("输入图像为空")

            image = image.astype(np.float32) + 1.0  # 避免log(0)
            retinex = np.zeros_like(image)

            for sigma in sigma_list:
                # 高斯模糊
                blurred = cv2.GaussianBlur(image, (0, 0), sigma)
                blurred = np.where(blurred == 0, 0.001, blurred)

                # Retinex计算
                retinex += np.log(image) - np.log(blurred)

            # 平均
            retinex = retinex / len(sigma_list)

            # 归一化到[0,255]
            result = cv2.normalize(retinex, None, 0, 255, cv2.NORM_MINMAX)
            result = np.uint8(result)

            return result

        except Exception as e:
            print(f"Retinex算法失败: {e}")
            return image.astype(np.uint8) if image is not None else None