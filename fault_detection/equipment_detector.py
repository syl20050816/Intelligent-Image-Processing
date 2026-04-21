"""
设备检测器
用于识别红外图像中的电气设备
"""
import os
import cv2
import numpy as np
from ultralytics import YOLO
from PIL import Image, ImageDraw, ImageFont


class EquipmentDetector:
    """设备检测器类"""

    def __init__(self):
        """初始化检测器"""
        # 模型路径（优先使用训练好的模型）
        model_path = 'models/equipment_detector/exp2/weights/best.pt'

        # 如果上面的路径不存在，尝试其他路径
        if not os.path.exists(model_path):
            # 尝试最新的 exp
            import glob
            exp_dirs = glob.glob('runs/detect/models/equipment_detector/exp*/weights/best.pt')
            if exp_dirs:
                # 使用最新的（按修改时间排序）
                latest = max(exp_dirs, key=os.path.getmtime)
                model_path = latest
                print(f'使用模型: {model_path}')
            else:
                print(f'警告：模型文件不存在，使用默认YOLO模型')
                model_path = 'yolov5nu.pt'

        print(f'加载模型: {model_path}')
        self.model = YOLO(model_path)

        # 设备类别（ID -> 英文名）
        self.class_names = {
            0: 'current_transformer',
            1: 'circuit_breaker',
            2: 'lightning_arrester',
            3: 'potential_transformer',
            4: 'bushing',
            5: 'cable_connector'
        }

        # 中文名称（用于显示）
        self.class_names_cn = {
            0: '电流互感器',
            1: '断路器',
            2: '避雷器',
            3: '电压互感器',
            4: '套管',
            5: '电缆接头'
        }

        # 加载中文字体
        self.font = self._load_chinese_font()

    def _load_chinese_font(self):
        """加载中文字体"""
        # 尝试多个可能的中文字体路径
        font_paths = [
            'C:/Windows/Fonts/simhei.ttf',  # Windows 黑体
            'C:/Windows/Fonts/msyh.ttc',  # Windows 微软雅黑
            'C:/Windows/Fonts/simsun.ttc',  # Windows 宋体
            '/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf',  # Linux
            '/System/Library/Fonts/PingFang.ttc',  # macOS
        ]

        for path in font_paths:
            if os.path.exists(path):
                try:
                    return ImageFont.truetype(path, 20)
                except:
                    continue

        # 如果没有找到，使用默认字体（可能不支持中文）
        print('警告：未找到中文字体，中文可能显示为方框')
        return ImageFont.load_default()

    def draw_chinese_text(self, image, text, position, color=(0, 255, 0)):
        """在图像上绘制中文文本"""
        # 将 OpenCV 图像转换为 PIL 图像
        image_pil = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(image_pil)

        # 绘制文字
        draw.text(position, text, font=self.font, fill=color)

        # 转换回 OpenCV 图像
        return cv2.cvtColor(np.array(image_pil), cv2.COLOR_RGB2BGR)

    def detect(self, image, conf_threshold=0.3):
        """
        检测图像中的设备

        参数:
            image: 输入图像 (numpy array)
            conf_threshold: 置信度阈值

        返回:
            detections: 检测结果列表
            annotated_image: 标注后的图像
        """
        if image is None:
            return [], None

        # 执行检测
        results = self.model(image, conf=conf_threshold)

        detections = []
        annotated_image = image.copy()

        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue

            # 收集所有检测框
            all_boxes = []
            for box in boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = float(box.conf[0])
                cls = int(box.cls[0])
                all_boxes.append({
                    'bbox': [x1, y1, x2, y2],
                    'confidence': conf,
                    'class': cls,
                    'area': (x2 - x1) * (y2 - y1)
                })

            # 过滤被包含的小框
            all_boxes.sort(key=lambda x: x['area'], reverse=True)

            filtered_boxes = []
            for i, box_a in enumerate(all_boxes):
                keep = True
                x1_a, y1_a, x2_a, y2_a = box_a['bbox']

                for j, box_b in enumerate(all_boxes):
                    if i == j:
                        continue
                    if box_b['area'] <= box_a['area']:
                        continue

                    x1_b, y1_b, x2_b, y2_b = box_b['bbox']

                    if (x1_a >= x1_b and y1_a >= y1_b and
                            x2_a <= x2_b and y2_a <= y2_b):
                        keep = False
                        break

                if keep:
                    filtered_boxes.append(box_a)

            # 使用过滤后的框
            for box in filtered_boxes:
                x1, y1, x2, y2 = box['bbox']
                conf = box['confidence']
                cls = box['class']

                class_name = self.class_names.get(cls, f'class_{cls}')
                class_name_cn = self.class_names_cn.get(cls, class_name)

                detections.append({
                    'class': class_name,
                    'class_cn': class_name_cn,
                    'confidence': conf,
                    'bbox': [x1, y1, x2, y2]
                })

                # 绘制框（使用 OpenCV）
                cv2.rectangle(annotated_image, (x1, y1), (x2, y2), (0, 255, 0), 2)

                # 绘制中文标签（使用 PIL）
                label = f"{class_name_cn}: {conf:.2f}"
                annotated_image = self.draw_chinese_text(
                    annotated_image,
                    label,
                    (x1, y1 - 25),
                    (0, 255, 0)
                )

        return detections, annotated_image

    def get_detection_summary(self, detections):
        """获取检测结果摘要"""
        if not detections:
            return "未检测到设备"

        # 统计各类设备数量
        counts = {}
        for d in detections:
            name = d['class_cn']
            counts[name] = counts.get(name, 0) + 1

        summary = "检测到的设备:\n"
        for name, count in counts.items():
            summary += f"  • {name}: {count}个\n"

        # 添加平均置信度
        avg_conf = sum(d['confidence'] for d in detections) / len(detections)
        summary += f"\n平均置信度: {avg_conf:.1%}"

        return summary


# 简单测试
if __name__ == '__main__':
    detector = EquipmentDetector()
    print("设备检测器初始化成功")
    print(f"支持检测的类别: {list(detector.class_names_cn.values())}")

    # 测试一张图片
    test_img = 'data/equipment_dataset/images/train'
    if os.path.exists(test_img):
        import glob

        imgs = glob.glob(f'{test_img}/*.jpg')
        if imgs:
            img = cv2.imread(imgs[0])
            if img is not None:
                detections, annotated = detector.detect(img)
                print(f"\n测试图片: {os.path.basename(imgs[0])}")
                print(detector.get_detection_summary(detections))