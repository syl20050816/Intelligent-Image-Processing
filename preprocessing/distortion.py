"""
畸变矫正模块
提供多种图像矫正算法 - 改进版
"""

import cv2
import numpy as np


class DistortionCorrection:
    """畸变矫正类 - 改进版"""

    @staticmethod
    def auto_rotate(image, canny_threshold1=50, canny_threshold2=150, hough_threshold=100):
        """
        自动旋转矫正（基于霍夫直线检测）- 改进版

        改进点：
        1. 增加边缘增强预处理
        2. 调整霍夫变换参数，提高检测灵敏度
        3. 增加特征点匹配作为备选方案

        参数:
            image: 输入图像
            canny_threshold1: Canny边缘检测低阈值
            canny_threshold2: Canny边缘检测高阈值
            hough_threshold: 霍夫变换阈值

        返回:
            矫正后的图像
        """
        try:
            if image is None:
                raise ValueError("输入图像为空")

            # 转换为灰度图
            if len(image.shape) == 3:
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            else:
                gray = image.copy()

            # ========== 改进1：边缘增强预处理 ==========
            # 使用高斯滤波去噪
            blurred = cv2.GaussianBlur(gray, (3, 3), 0)

            # 使用自适应直方图均衡化增强对比度
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            enhanced = clahe.apply(blurred)

            # 边缘检测
            edges = cv2.Canny(enhanced, canny_threshold1, canny_threshold2)

            # 形态学操作连接断开的边缘
            kernel = np.ones((2, 2), np.uint8)
            edges = cv2.dilate(edges, kernel, iterations=1)

            # ========== 改进2：调整霍夫变换参数 ==========
            # 使用概率霍夫变换，更容易检测到短线段
            lines = cv2.HoughLinesP(
                edges,
                rho=1,
                theta=np.pi / 180,
                threshold=hough_threshold // 2,  # 降低阈值
                minLineLength=30,  # 最小线段长度
                maxLineGap=10  # 线段间隙
            )

            # 如果概率霍夫变换没检测到，尝试标准霍夫变换
            if lines is None or len(lines) == 0:
                lines_std = cv2.HoughLines(edges, 1, np.pi / 180, hough_threshold)
                if lines_std is not None and len(lines_std) > 0:
                    # 从标准霍夫结果中提取角度
                    angles = []
                    for line in lines_std[:20]:
                        rho, theta = line[0]
                        angle = theta * 180 / np.pi
                        if 5 < angle < 175:  # 排除接近水平和垂直的线
                            angles.append(angle)

                    if angles:
                        median_angle = np.median(angles)
                        rotation_angle = DistortionCorrection._calculate_rotation_angle(median_angle)
                        if abs(rotation_angle) > 1:
                            h, w = image.shape[:2]
                            center = (w // 2, h // 2)
                            M = cv2.getRotationMatrix2D(center, rotation_angle, 1.0)
                            return cv2.warpAffine(image, M, (w, h))

            # 处理概率霍夫变换的结果
            if lines is not None and len(lines) > 0:
                angles = []
                for line in lines:
                    x1, y1, x2, y2 = line[0]
                    # 计算线段角度（度数）
                    if x2 - x1 != 0:
                        angle = np.arctan2(y2 - y1, x2 - x1) * 180 / np.pi
                        # 只保留接近水平或垂直的线段
                        if abs(angle) < 45:  # 水平方向
                            angles.append(angle)
                        elif abs(angle) > 45 and abs(angle) < 135:  # 垂直方向
                            angles.append(angle - 90)

                if angles:
                    # 使用中位数减少异常值影响
                    median_angle = np.median(angles)
                    rotation_angle = DistortionCorrection._calculate_rotation_angle(median_angle)

                    if abs(rotation_angle) > 1:  # 角度偏差大于1度才矫正
                        h, w = image.shape[:2]
                        center = (w // 2, h // 2)
                        M = cv2.getRotationMatrix2D(center, rotation_angle, 1.0)
                        # 计算旋转后不丢失内容的画布大小
                        cos = np.abs(M[0, 0])
                        sin = np.abs(M[0, 1])
                        new_w = int((h * sin) + (w * cos))
                        new_h = int((h * cos) + (w * sin))
                        M[0, 2] += (new_w / 2) - center[0]
                        M[1, 2] += (new_h / 2) - center[1]
                        return cv2.warpAffine(image, M, (new_w, new_h))

            # ========== 改进3：基于特征点匹配的矫正（备选方案） ==========
            print("霍夫直线检测失败，尝试特征点匹配矫正...")
            rotated = DistortionCorrection._feature_based_rotate(image)
            if rotated is not None:
                return rotated

            return image

        except Exception as e:
            print(f"自动旋转矫正失败: {e}")
            return image

    @staticmethod
    def _calculate_rotation_angle(median_angle):
        """根据线段角度计算需要旋转的角度"""
        # 如果接近水平（-5°到5°），不需要旋转
        if abs(median_angle) < 5:
            return 0
        # 如果接近水平但有倾斜，返回负角度（顺时针旋转）
        elif median_angle < 45:
            return -median_angle
        # 如果接近垂直，返回调整后的角度
        else:
            return 90 - median_angle

    @staticmethod
    def _feature_based_rotate(image):
        """基于特征点匹配的旋转矫正（当霍夫直线检测失败时使用）"""
        try:
            if len(image.shape) == 3:
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            else:
                gray = image.copy()

            # 使用ORB特征检测器
            orb = cv2.ORB_create(nfeatures=500)
            keypoints = orb.detect(gray, None)

            if len(keypoints) < 10:
                return None

            # 提取关键点周围的图像块进行方向分析
            angles = []
            for kp in keypoints:
                # 获取关键点周围的梯度方向
                x, y = int(kp.pt[0]), int(kp.pt[1])
                if x < 5 or x >= gray.shape[1] - 5 or y < 5 or y >= gray.shape[0] - 5:
                    continue

                # 计算局部梯度
                roi = gray[y - 5:y + 6, x - 5:x + 6].astype(np.float32)
                if roi.shape[0] < 10 or roi.shape[1] < 10:
                    continue

                gx = cv2.Sobel(roi, cv2.CV_32F, 1, 0, ksize=3)
                gy = cv2.Sobel(roi, cv2.CV_32F, 0, 1, ksize=3)

                magnitude = np.sqrt(gx ** 2 + gy ** 2)
                orientation = np.arctan2(gy, gx) * 180 / np.pi

                # 取最大梯度方向
                max_idx = np.argmax(magnitude)
                angles.append(orientation.flatten()[max_idx])

            if angles:
                # 使用直方图统计主方向
                hist, bins = np.histogram(angles, bins=36, range=(-180, 180))
                if len(hist) > 0:
                    main_angle = bins[np.argmax(hist)]
                    # 修正角度到[-45, 45]范围
                    if main_angle > 45 and main_angle < 135:
                        main_angle = main_angle - 90
                    elif main_angle > 135 or main_angle < -135:
                        main_angle = main_angle - 180

                    if abs(main_angle) > 2:
                        h, w = image.shape[:2]
                        center = (w // 2, h // 2)
                        M = cv2.getRotationMatrix2D(center, -main_angle, 1.0)
                        # 计算旋转后不丢失内容的画布大小
                        cos = np.abs(M[0, 0])
                        sin = np.abs(M[0, 1])
                        new_w = int((h * sin) + (w * cos))
                        new_h = int((h * cos) + (w * sin))
                        M[0, 2] += (new_w / 2) - center[0]
                        M[1, 2] += (new_h / 2) - center[1]
                        return cv2.warpAffine(image, M, (new_w, new_h))

            return None

        except Exception as e:
            print(f"特征点匹配矫正失败: {e}")
            return None

    @staticmethod
    def perspective_correction(image, pts):
        """
        透视变换矫正

        参数:
            image: 输入图像
            pts: 四个角点坐标（顺时针或逆时针顺序）

        返回:
            矫正后的图像
        """
        try:
            if image is None:
                raise ValueError("输入图像为空")

            if len(pts) != 4:
                raise ValueError("需要4个角点")

            # 将点转换为numpy数组
            pts = np.array(pts, dtype=np.float32)

            # 计算宽度和高度
            width = max(
                np.linalg.norm(pts[0] - pts[1]),
                np.linalg.norm(pts[2] - pts[3])
            )
            height = max(
                np.linalg.norm(pts[1] - pts[2]),
                np.linalg.norm(pts[3] - pts[0])
            )

            # 目标点
            dst_pts = np.array([
                [0, 0],
                [width - 1, 0],
                [width - 1, height - 1],
                [0, height - 1]
            ], dtype=np.float32)

            # 计算透视变换矩阵
            M = cv2.getPerspectiveTransform(pts, dst_pts)

            # 应用透视变换
            result = cv2.warpPerspective(image, M, (int(width), int(height)))

            return result

        except Exception as e:
            print(f"透视变换矫正失败: {e}")
            return image

    @staticmethod
    def lens_distortion_correction(image, camera_matrix, dist_coeffs):
        """
        镜头畸变矫正（需要相机标定参数）
        ...（保持原有代码不变）...
        """
        try:
            if image is None:
                raise ValueError("输入图像为空")

            h, w = image.shape[:2]

            # 优化相机矩阵
            new_camera_matrix, roi = cv2.getOptimalNewCameraMatrix(
                camera_matrix, dist_coeffs, (w, h), 1, (w, h)
            )

            # 矫正畸变
            result = cv2.undistort(
                image,
                camera_matrix,
                dist_coeffs,
                None,
                new_camera_matrix
            )

            # 裁剪图像
            x, y, w, h = roi
            result = result[y:y + h, x:x + w]

            return result

        except Exception as e:
            print(f"镜头畸变矫正失败: {e}")
            return image

    @staticmethod
    def find_corners_automatically(image):
        """
        自动检测角点（用于透视变换）
        ...（保持原有代码不变）...
        """
        try:
            if image is None:
                raise ValueError("输入图像为空")

            if len(image.shape) == 3:
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            else:
                gray = image.copy()

            # 应用高斯模糊
            blurred = cv2.GaussianBlur(gray, (5, 5), 0)

            # 边缘检测
            edges = cv2.Canny(blurred, 50, 150)

            # 膨胀操作连接边缘
            kernel = np.ones((5, 5), np.uint8)
            dilated = cv2.dilate(edges, kernel, iterations=2)

            # 查找轮廓
            contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            if not contours:
                return None

            # 找到最大轮廓
            max_contour = max(contours, key=cv2.contourArea)

            # 多边形近似
            epsilon = 0.02 * cv2.arcLength(max_contour, True)
            approx = cv2.approxPolyDP(max_contour, epsilon, True)

            if len(approx) == 4:
                # 转换为列表并排序（左上、右上、右下、左下）
                pts = approx.reshape(4, 2)
                rect = np.zeros((4, 2), dtype=np.float32)

                # 计算中心点
                center = np.mean(pts, axis=0)

                # 区分四个角点
                for i, pt in enumerate(pts):
                    if pt[0] < center[0] and pt[1] < center[1]:
                        rect[0] = pt  # 左上
                    elif pt[0] > center[0] and pt[1] < center[1]:
                        rect[1] = pt  # 右上
                    elif pt[0] > center[0] and pt[1] > center[1]:
                        rect[2] = pt  # 右下
                    else:
                        rect[3] = pt  # 左下

                return rect

            return None

        except Exception as e:
            print(f"自动角点检测失败: {e}")
            return None

    @staticmethod
    def deskew_text(image):
        """
        文本图像倾斜矫正（专门用于文档图像）
        ...（保持原有代码不变）...
        """
        try:
            if image is None:
                raise ValueError("输入图像为空")

            if len(image.shape) == 3:
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            else:
                gray = image.copy()

            # 二值化
            _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

            # 计算非零像素的坐标
            coords = np.column_stack(np.where(binary > 0))

            if len(coords) < 10:  # 点数太少
                return image

            # 拟合直线
            [vx, vy, x, y] = cv2.fitLine(coords, cv2.DIST_L2, 0, 0.01, 0.01)

            # 计算角度
            angle = np.arctan2(vy, vx) * 180 / np.pi

            # 旋转图像
            h, w = image.shape[:2]
            center = (w // 2, h // 2)
            M = cv2.getRotationMatrix2D(center, angle, 1.0)

            # 计算旋转后的边界
            cos = np.abs(M[0, 0])
            sin = np.abs(M[0, 1])

            new_w = int((h * sin) + (w * cos))
            new_h = int((h * cos) + (w * sin))

            # 调整旋转矩阵
            M[0, 2] += (new_w / 2) - center[0]
            M[1, 2] += (new_h / 2) - center[1]

            # 应用旋转
            result = cv2.warpAffine(image, M, (new_w, new_h), flags=cv2.INTER_CUBIC)

            return result

        except Exception as e:
            print(f"文本倾斜矫正失败: {e}")
            return image