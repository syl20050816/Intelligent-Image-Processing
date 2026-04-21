"""
图像拼接算法模块
基于OpenCV的特征匹配和拼接算法 - 改进版（自动选择模式）
"""

import cv2
import numpy as np
import time


class ImageStitcher:
    """图像拼接器 - 改进版：自动识别布局并选择最佳拼接方式"""

    def __init__(self):
        # 使用ORB特征检测器
        self.orb = cv2.ORB_create(nfeatures=3000, scaleFactor=1.2, nlevels=8)

        # 使用BFMatcher
        self.bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)

        # 关键参数
        self.min_matches = 10
        self.ransac_thresh = 3.0
        self.knn_ratio = 0.75
        self.homography_threshold = 5.0

    def stitch_images(self, images, mode='auto'):
        """
        拼接多张图像 - 支持自动模式

        参数:
            images: 图像列表（预处理后的）
            mode: 拼接模式 'auto'（自动）, 'panorama'（全景）或 'grid'（网格）

        返回:
            拼接结果图像
        """
        if not images or len(images) < 2:
            raise ValueError("至少需要2张图像进行拼接")

        valid_images = [img for img in images if img is not None]
        if len(valid_images) < 2:
            raise ValueError("有效的图像数量不足")

        print(f"开始拼接 {len(valid_images)} 张图像...")
        print(f"拼接模式: {mode}")

        if mode == 'auto':
            # 自动分析图片布局，选择最佳拼接方式
            return self.auto_select_and_stitch(valid_images)
        elif mode == 'panorama':
            return self.stitch_panorama(valid_images)
        else:
            return self.stitch_grid(valid_images)

    def auto_select_and_stitch(self, images):
        """
        自动分析图片布局并选择最佳拼接方式

        分析策略：
        1. 计算图片之间的特征匹配情况
        2. 如果大部分图片之间有足够匹配，使用全景拼接
        3. 否则使用网格拼接
        """
        if len(images) == 2:
            # 两张图：尝试全景拼接，失败则用网格
            try:
                result = self.stitch_two_images(images[0], images[1])
                if result is not None:
                    return result
            except:
                pass
            return self.stitch_grid(images)

        # 多张图：分析布局
        # 计算相邻图片之间的匹配度
        match_scores = []
        for i in range(len(images) - 1):
            score = self.estimate_overlap(images[i], images[i + 1])
            match_scores.append(score)

        avg_score = np.mean(match_scores) if match_scores else 0
        print(f"平均匹配度: {avg_score:.2f}")

        if avg_score > 0.15:
            # 有足够的重叠，尝试全景拼接
            print("检测到足够重叠，尝试全景拼接...")
            try:
                result = self.stitch_panorama(images)
                if result is not None and result.shape[0] > 0 and result.shape[1] > 0:
                    return result
            except Exception as e:
                print(f"全景拼接失败: {e}")

        # 否则使用网格拼接
        print("使用网格拼接...")
        return self.stitch_grid(images)

    def stitch_panorama(self, images):
        """
        全景拼接（用于有重叠区域的图像）- 改进版
        """
        try:
            if len(images) < 2:
                return images[0] if images else None

            # 尝试从第一张开始顺序拼接
            result = images[0].copy()

            for i in range(1, len(images)):
                print(f"拼接第 {i + 1}/{len(images)} 张图像...")

                try:
                    # 尝试拼接
                    new_result = self.stitch_two_images(result, images[i])

                    # 检查结果是否合理
                    if new_result is not None and new_result.shape[0] > 0 and new_result.shape[1] > 0:
                        result = new_result
                        print(f"第 {i + 1} 张拼接成功，结果尺寸: {result.shape}")
                    else:
                        print(f"第 {i + 1} 张拼接结果无效，跳过")

                except Exception as e:
                    print(f"第 {i + 1} 张拼接失败: {e}")
                    # 跳过这张图，继续尝试下一张

            if result is not None:
                # 裁剪黑边
                result = self.crop_black_borders(result)

            return result

        except Exception as e:
            print(f"全景拼接失败: {e}")
            return images[0] if images else None

    def stitch_two_images(self, img1, img2, direction='right'):
        """
        拼接两张图像（鲁棒版）
        """
        try:
            # 1. 提取特征点
            kp1, des1 = self.orb.detectAndCompute(img1, None)
            kp2, des2 = self.orb.detectAndCompute(img2, None)

            if des1 is None or des2 is None or len(kp1) < 10 or len(kp2) < 10:
                print("特征点不足，使用简单拼接")
                return self.simple_stitch(img1, img2, direction)

            # 2. KNN特征匹配
            raw_matches = self.bf.knnMatch(des1, des2, k=2)

            # 3. 应用Lowe's Ratio Test筛选优质匹配点
            good_matches = []
            for m, n in raw_matches:
                if m.distance < self.knn_ratio * n.distance:
                    good_matches.append(m)

            if len(good_matches) < self.min_matches:
                print(f"优质匹配点不足 ({len(good_matches)} < {self.min_matches})，使用简单拼接")
                return self.simple_stitch(img1, img2, direction)

            # 4. 提取匹配点坐标
            src_pts = np.float32([kp1[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
            dst_pts = np.float32([kp2[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)

            # 5. 使用RANSAC算法计算单应性矩阵
            H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC,
                                         ransacReprojThreshold=self.ransac_thresh,
                                         maxIters=2000,
                                         confidence=0.995)

            if H is None:
                print("无法计算单应性矩阵，使用简单拼接")
                return self.simple_stitch(img1, img2, direction)

            # 6. 获取图像尺寸
            h1, w1 = img1.shape[:2]
            h2, w2 = img2.shape[:2]

            # 7. 计算变换后的角点
            corners1 = np.float32([[0, 0], [0, h1], [w1, h1], [w1, 0]]).reshape(-1, 1, 2)
            warped_corners = cv2.perspectiveTransform(corners1, H)

            # 8. 计算拼接画布尺寸
            corners2 = np.float32([[0, 0], [0, h2], [w2, h2], [w2, 0]]).reshape(-1, 1, 2)
            all_corners = np.concatenate((warped_corners, corners2), axis=0)

            [x_min, y_min] = np.int32(all_corners.min(axis=0).ravel() - 10)
            [x_max, y_max] = np.int32(all_corners.max(axis=0).ravel() + 10)

            # 确保边界合理
            x_min = min(0, x_min)
            y_min = min(0, y_min)
            x_max = max(w2, x_max)
            y_max = max(h2, y_max)

            # 9. 计算平移矩阵
            tx, ty = -x_min, -y_min
            translation = np.array([[1, 0, tx],
                                    [0, 1, ty],
                                    [0, 0, 1]])

            # 10. 应用变换
            result_w = x_max - x_min
            result_h = y_max - y_min

            # 变换第一张图像
            warped_img1 = cv2.warpPerspective(img1, translation.dot(H),
                                              (result_w, result_h))

            # 11. 将第二张图像叠加到结果上
            warped_img1[ty:ty + h2, tx:tx + w2] = img2

            return warped_img1

        except Exception as e:
            print(f"两张图像拼接失败: {e}")
            return self.simple_stitch(img1, img2, direction)

    def stitch_grid(self, images):
        """
        网格拼接（用于无重叠或规则排列的图像）- 改进版
        支持自动计算最佳网格布局
        """
        try:
            # 计算网格布局
            n = len(images)

            # 尝试找到最佳的行列数
            rows = int(np.sqrt(n))
            cols = int(np.ceil(n / rows))

            # 如果行列乘积明显大于图片数，调整
            while rows * cols >= n * 1.5 and rows > 1:
                rows -= 1
                cols = int(np.ceil(n / rows))

            print(f"网格布局: {rows} 行 × {cols} 列")

            # 获取图像尺寸（使用第一张有效图像的尺寸）
            sample_img = None
            for img in images:
                if img is not None:
                    sample_img = img
                    break

            if sample_img is None:
                raise ValueError("没有有效图像")

            h, w = sample_img.shape[:2]

            # 创建空白画布
            result_h = rows * h
            result_w = cols * w
            result = np.zeros((result_h, result_w, 3), dtype=np.uint8)

            # 排列图像到网格
            img_count = 0
            for i, img in enumerate(images):
                if img is None:
                    continue

                row = img_count // cols
                col = img_count % cols

                # 调整图像尺寸（如果不同）
                img_resized = cv2.resize(img, (w, h))

                # 放置到对应位置
                y_start = row * h
                y_end = y_start + h
                x_start = col * w
                x_end = x_start + w

                result[y_start:y_end, x_start:x_end] = img_resized
                img_count += 1

            return result

        except Exception as e:
            print(f"网格拼接失败: {e}")
            raise

    def simple_stitch(self, img1, img2, direction='right'):
        """
        简单拼接（当特征匹配失败时使用）
        """
        h1, w1 = img1.shape[:2]
        h2, w2 = img2.shape[:2]

        if direction in ['right', 'left']:
            # 水平拼接
            result = np.zeros((max(h1, h2), w1 + w2, 3), dtype=np.uint8)
            if direction == 'right':
                result[0:h1, 0:w1] = img1
                result[0:h2, w1:w1 + w2] = img2
            else:
                result[0:h2, 0:w2] = img2
                result[0:h1, w2:w2 + w1] = img1
        else:
            # 垂直拼接
            result = np.zeros((h1 + h2, max(w1, w2), 3), dtype=np.uint8)
            if direction == 'bottom':
                result[0:h1, 0:w1] = img1
                result[h1:h1 + h2, 0:w2] = img2
            else:
                result[0:h2, 0:w2] = img2
                result[h2:h2 + h1, 0:w1] = img1

        return result

    def crop_black_borders(self, image, threshold=10):
        """
        裁剪图像的黑边
        """
        if image is None:
            return None

        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()

        _, thresh = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)
        coords = cv2.findNonZero(thresh)

        if coords is None:
            return image

        x, y, w, h = cv2.boundingRect(coords)
        cropped = image[y:y + h, x:x + w]

        return cropped

    def enhance_stitching_result(self, image):
        """
        增强拼接结果
        """
        try:
            if image is None:
                return None

            enhanced = image.copy()

            # 轻度锐化
            kernel = np.array([[0, -0.5, 0],
                               [-0.5, 3, -0.5],
                               [0, -0.5, 0]])
            enhanced = cv2.filter2D(enhanced, -1, kernel)

            # 轻度对比度增强
            enhanced = cv2.convertScaleAbs(enhanced, alpha=1.1, beta=5)

            return enhanced

        except Exception as e:
            print(f"图像增强失败: {e}")
            return image

    def auto_stitch(self, images):
        """
        自动拼接（智能选择模式）- 简化版
        """
        if len(images) < 2:
            raise ValueError("至少需要2张图像")

        return self.auto_select_and_stitch(images), 'auto'

    def estimate_overlap(self, img1, img2):
        """
        估计两张图像的重叠程度
        """
        try:
            kp1, des1 = self.orb.detectAndCompute(img1, None)
            kp2, des2 = self.orb.detectAndCompute(img2, None)

            if des1 is None or des2 is None:
                return 0.0

            raw_matches = self.bf.knnMatch(des1, des2, k=2)

            good_matches = []
            for m, n in raw_matches:
                if m.distance < 0.75 * n.distance:
                    good_matches.append(m)

            total_features = min(len(kp1), len(kp2))
            if total_features == 0:
                return 0.0

            overlap_score = len(good_matches) / total_features
            return min(overlap_score, 1.0)

        except Exception as e:
            print(f"重叠度估计失败: {e}")
            return 0.0


def test_stitching():
    """测试函数"""
    print("测试图像拼接功能...")

    # 创建测试图像
    img1 = np.zeros((300, 400, 3), dtype=np.uint8)
    img1[50:250, 50:350] = [255, 0, 0]

    img2 = np.zeros((300, 400, 3), dtype=np.uint8)
    img2[50:250, 50:350] = [0, 255, 0]

    stitcher = ImageStitcher()

    # 测试自动模式
    print("测试自动模式...")
    result = stitcher.stitch_images([img1, img2], mode='auto')

    if result is not None:
        print(f"自动模式拼接成功，结果尺寸: {result.shape}")
    else:
        print("自动模式拼接失败")

    print("测试完成！")


if __name__ == "__main__":
    test_stitching()