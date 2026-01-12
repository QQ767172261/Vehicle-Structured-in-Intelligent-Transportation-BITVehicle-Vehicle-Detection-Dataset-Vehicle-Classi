BIT-Vehicle车辆检测数据集  
BIT-Vehicle数据集是国内车辆检测数据集，包含9850个车辆图像。 数据集中的所有车辆分为6类：公共汽车(Bus)、微型客车(Microbus)、小型货车(Minivan)、轿车(Sedan)、SUV(SUV) 和卡车(Truck)。 每种车型的车辆数量分别为558辆、883辆、476辆、5922辆、1392辆和822辆。 原始标注文档是Matlab数据格式保存（VehicleInfo.mat），现已经将标注格式转换其VOC数据格式了，可以直接用于深度学习目标检测模型训练。

BITVehicle车辆检测数据集
数据集来自于北京理工大学开源的车型分类检测数据集BIT-Vehicle，在固定视角和两台相机搜集的不同车辆类型的图像，可以用于分类检测任务。
图像质量很高！
BIT数据集包含9850张车辆图像，
每张图像都至少包含1个车辆车型的标注信息，图像的尺寸规格为1600*1200、1920*1080两种。
数据集中车辆的车型分为了6类，
分别是：- Bus：大巴/公交车
- Mircobus：小巴车、7座车
- Minivan：小型货车
- Sedan：轿车
- SUV
- Truck：卡车

![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/2123828756c147e0a083f3b7468c706a.png)

![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/d40851d968de45bba1b5c81fb8935176.png)

---
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/e1c98be99339495cad9f2b29a075cdb1.png)

### 📊 一、数据集总体信息

| 项目 | 描述 |
|------|------|
| **数据集名称** | BIT-Vehicle 车辆检测数据集 |
| **来源** | 北京理工大学（Beijing Institute of Technology） |
| **任务类型** | 目标检测（Object Detection） |
| **图像总数** | **9,850 张** 高质量车辆图像 |
| **原始标注格式** | MATLAB `.mat` 文件（`VehicleInfo.mat`） |
| **当前标注格式** | **PASCAL VOC XML 格式**（可直接用于主流深度学习框架） |
| **应用场景** | 智能交通系统（ITS）、车流统计、车型识别、自动驾驶感知、城市监控 |

---
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/c7eca98006a04f42a206892cef55304d.png)

### 🏷️ 二、车辆类别及数量统计

| 类别 ID | 英文类别名 | 中文类别名 | 图像中车辆实例数 |
|--------|-------------|-------------|------------------|
| 0 | Bus | 公共汽车 | 558 |
| 1 | Microbus | 微型客车 | 883 |
| 2 | Minivan | 小型货车 / 面包车 | 476 |
| 3 | Sedan | 轿车 | **5,922** |
| 4 | SUV | SUV（运动型多用途车） | 1,392 |
| 5 | Truck | 卡车 | 822 |
| **总计** | — | — | **9,850** |

> ✅ 注：每张图像可能包含多个车辆实例，但总标注框数为 **9,850 个**（即每辆车对应一个标注框）。

---

### 📁 三、推荐数据组织结构（VOC 格式）

```bash
BIT-Vehicle-VOC/
├── Annotations/          # .xml 标注文件（与图像一一对应）
├── JPEGImages/           # 原始图像（.jpg）
├── ImageSets/
│   └── Main/
│       ├── train.txt     # 训练集图像列表
│       ├── val.txt       # 验证集图像列表
│       └── test.txt      # 测试集图像列表（若已划分）
└── dataset.yaml          # （可选）用于 YOLO 等框架的配置文件
```

---

### ⚙️ 四、适用模型与框架

| 模型架构 | 支持情况 |
|----------|----------|
| Faster R-CNN | ✅ 原生支持 VOC 格式 |
| SSD / RetinaNet | ✅ 可通过转换脚本使用 |
| YOLOv5 / YOLOv8 | ✅ 需将 VOC 转为 YOLO TXT 格式（提供转换工具即可） |
| DETR / RT-DETR | ✅ 支持自定义数据加载器 |
| MMDetection | ✅ 内置 VOC 数据集支持 |

---

### 📌 五、数据特点与挑战

| 特点 | 说明 |
|------|------|
| **真实场景** | 图像采集自中国城市道路，包含复杂光照、遮挡、多角度视角 |
| **类别不平衡** | 轿车（Sedan）占比超 60%，微型客车和小型货车样本较少 |
| **标注质量高** | 边界框精准覆盖车辆主体，适用于细粒度车型识别 |
| **单目标为主** | 多数图像含1~2辆车，适合入门级检测任务训练 |

---

该数据集是**国内首个公开的细粒度车辆检测数据集之一**，广泛用于学术研究与工业落地，特别适合：
- 车型分类 + 定位联合任务  
- 少样本学习（针对 Microbus / Minivan）  
- 智慧交通中的车辆结构化分析  

以下是基于 **BIT-Vehicle 车辆检测数据集（VOC 格式，6类）** 的完整 **YOLOv8 训练方案**，包含：

- ✅ VOC → YOLO 格式自动转换脚本  
- ✅ 数据集划分（train/val）  
- ✅ YOLOv8 详细训练代码  
- ✅ 推理与评估示例  

---

## 📁 一、项目结构建议

```bash
bit_vehicle_yolo/
├── voc_to_yolo.py              # VOC 转 YOLO 脚本
├── split_dataset.py            # 划分 train/val
├── dataset.yaml                # YOLO 数据配置
├── train.py                    # 主训练脚本
├── predict_demo.py             # 推理演示
└── data/
    ├── JPEGImages/             # 原始图像（.jpg）
    ├── Annotations/            # VOC .xml 标注
    └── ImageSets/Main/         # train.txt, val.txt（可选）
```

> 💡 假设你已将原始 BIT-Vehicle 数据整理为标准 VOC 结构。

---

## 🔁 二、VOC 转 YOLO 格式脚本 `voc_to_yolo.py`

```python
# voc_to_yolo.py
import os
import xml.etree.ElementTree as ET
from PIL import Image

# 类别映射（必须与 dataset.yaml 一致）
classes = ['Bus', 'Microbus', 'Minivan', 'Sedan', 'SUV', 'Truck']
class_to_id = {cls: idx for idx, cls in enumerate(classes)}

def convert_voc_to_yolo(xml_path, img_width, img_height):
    tree = ET.parse(xml_path)
    root = tree.getroot()
    yolo_lines = []
    for obj in root.findall('object'):
        cls_name = obj.find('name').text.strip()
        if cls_name not in class_to_id:
            continue
        cls_id = class_to_id[cls_name]
        bbox = obj.find('bndbox')
        xmin = int(float(bbox.find('xmin').text))
        ymin = int(float(bbox.find('ymin').text))
        xmax = int(float(bbox.find('xmax').text))
        ymax = int(float(bbox.find('ymax').text))

        # 归一化中心点和宽高
        x_center = (xmin + xmax) / 2.0 / img_width
        y_center = (ymin + ymax) / 2.0 / img_height
        width = (xmax - xmin) / float(img_width)
        height = (ymax - ymin) / float(img_height)

        # 防止越界
        x_center = max(0, min(1, x_center))
        y_center = max(0, min(1, y_center))
        width = max(0, min(1, width))
        height = max(0, min(1, height))

        yolo_lines.append(f"{cls_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}")
    return yolo_lines

def batch_convert(voc_dir, img_dir, output_label_dir):
    os.makedirs(output_label_dir, exist_ok=True)
    for xml_file in os.listdir(voc_dir):
        if not xml_file.endswith('.xml'):
            continue
        xml_path = os.path.join(voc_dir, xml_file)
        img_name = xml_file.replace('.xml', '.jpg')
        img_path = os.path.join(img_dir, img_name)
        
        if not os.path.exists(img_path):
            print(f"⚠️ 图像不存在: {img_path}")
            continue
            
        with Image.open(img_path) as img:
            w, h = img.size
        yolo_anns = convert_voc_to_yolo(xml_path, w, h)
        txt_path = os.path.join(output_label_dir, xml_file.replace('.xml', '.txt'))
        with open(txt_path, 'w') as f:
            f.write('\n'.join(yolo_anns))

if __name__ == '__main__':
    voc_dir = 'data/Annotations'
    img_dir = 'data/JPEGImages'
    label_dir = 'data/labels'
    batch_convert(voc_dir, img_dir, label_dir)
    print("✅ VOC 转 YOLO 完成！")
```

运行：
```bash
python voc_to_yolo.py
```

---

## ✂️ 三、数据集划分脚本 `split_dataset.py`

```python
# split_dataset.py
import os
import random
import shutil

def split_train_val(image_dir, label_dir, train_ratio=0.8):
    all_files = [f.replace('.jpg', '') for f in os.listdir(image_dir) if f.endswith('.jpg')]
    random.shuffle(all_files)
    
    n = len(all_files)
    n_train = int(n * train_ratio)
    
    train_files = all_files[:n_train]
    val_files = all_files[n_train:]
    
    # 创建目录
    os.makedirs('data/images/train', exist_ok=True)
    os.makedirs('data/images/val', exist_ok=True)
    os.makedirs('data/labels/train', exist_ok=True)
    os.makedirs('data/labels/val', exist_ok=True)
    
    # 移动文件
    for f in train_files:
        shutil.copy(os.path.join(image_dir, f + '.jpg'), 'data/images/train/')
        shutil.copy(os.path.join(label_dir, f + '.txt'), 'data/labels/train/')
    
    for f in val_files:
        shutil.copy(os.path.join(image_dir, f + '.jpg'), 'data/images/val/')
        shutil.copy(os.path.join(label_dir, f + '.txt'), 'data/labels/val/')
    
    print(f"✅ 划分完成：训练集 {len(train_files)} 张，验证集 {len(val_files)} 张")

if __name__ == '__main__':
    split_train_val('data/JPEGImages', 'data/labels', train_ratio=0.8)
```

---

## 📄 四、YOLO 数据配置 `dataset.yaml`

```yaml
# dataset.yaml
path: ./data
train: images/train
val: images/val

nc: 6
names: ['Bus', 'Microbus', 'Minivan', 'Sedan', 'SUV', 'Truck']
```

---

## 🚀 五、完整训练代码 `train.py`

```python
# train.py
from ultralytics import YOLO
import torch

def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"🚀 使用设备: {device}")

    # 选择模型（推荐 yolov8m 平衡精度与速度）
    model = YOLO("yolov8m.pt")  # 可替换为 yolov8s / yolov8l

    # 开始训练
    results = model.train(
        data='dataset.yaml',
        epochs=100,
        imgsz=640,                  # BIT-Vehicle 图像多为中等目标，640 足够
        batch=32,                   # 根据 GPU 显存调整（32G 可设 64）
        name='bit_vehicle_detection',
        device=device,
        patience=25,                # 早停机制
        save=True,
        plots=True,
        exist_ok=False,
        workers=8,

        # 数据增强（应对城市道路复杂场景）
        augment=True,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.5,
        degrees=10.0,               # ±10° 旋转（模拟不同拍摄角度）
        translate=0.1,
        scale=0.4,
        flipud=0.0,                 # 不上下翻转（车辆方向敏感）
        fliplr=0.5,                 # 左右翻转安全
        mosaic=1.0,                 # Mosaic 增强（提升小车检出率）
        mixup=0.1,
        copy_paste=0.2              # 对少数类（如 Minivan）有效
    )

    # 验证集评估
    metrics = model.val(data='dataset.yaml', split='val')
    print("\n✅ BIT-Vehicle 验证集结果:")
    print(f"  mAP@0.5:         {metrics.box.map50:.5f}")
    print(f"  mAP@0.5:0.95:    {metrics.box.map:.5f}")
    print(f"  Precision:       {metrics.box.mp:.5f}")
    print(f"  Recall:          {metrics.box.mr:.5f}")

if __name__ == '__main__':
    main()
```

运行：
```bash
python train.py
```

---

## 🔍 六、推理演示 `predict_demo.py`

```python
# predict_demo.py
from ultralytics import YOLO

model = YOLO('runs/detect/bit_vehicle_detection/weights/best.pt')

results = model.predict(
    source='vehicle_sample.jpg',
    conf=0.3,           # 车辆通常较清晰，可适当提高阈值
    iou=0.45,
    save=True,
    show=True,
    line_width=2,
    font_size=12
)

class_names = ['Bus', 'Microbus', 'Minivan', 'Sedan', 'SUV', 'Truck']

for result in results:
    boxes = result.boxes
    print(f"检测到 {len(boxes)} 辆车")
    for box in boxes:
        cls_id = int(box.cls.item())
        conf = float(box.conf.item())
        print(f"  → {class_names[cls_id]} (置信度: {conf:.3f})")
```

---

## 📤 七、模型导出（用于部署）

```python
# export_model.py
from ultralytics import YOLO

model = YOLO('runs/detect/bit_vehicle_detection/weights/best.pt')

# ONNX（通用）
model.export(format='onnx', imgsz=640, simplify=True)

# TensorRT（NVIDIA Jetson / GPU）
model.export(format='engine', imgsz=640, half=True, device=0)

# OpenVINO（Intel CPU）
model.export(format='openvino', imgsz=640)
```

---

## ⚙️ 八、训练优化建议

| 挑战 | 解决方案 |
|------|----------|
| **类别不平衡（Sedan 占 60%）** | 启用 `copy_paste=0.2` 增强少数类；或对 Microbus/Minivan 过采样 |
| **小目标车辆（远距离）** | 使用 `mosaic=1.0` + `imgsz=1024`（若显存允许） |
| **遮挡与密集车流** | 增加 `scale` 和 `translate` 增强，提升模型鲁棒性 |
| **部署到交通摄像头** | 使用 `yolov8s` + TensorRT，在 Jetson Orin 上可达 80+ FPS |

---


