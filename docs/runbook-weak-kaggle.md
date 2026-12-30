# D 弱监督管线 Kaggle 运行手册（CLIP 基准 → Grad-CAM 伪标注 → YOLOv5n）

> Owner：D 李腾。本地无显卡，以下两步**必须在 Kaggle Notebook（GPU）**完成。
> 两个 notebook 已在 `notebooks/` 就绪，本手册照做即可，产出两个待回填数字：**CLIP 零样本精度** 与 **YOLOv5n 弱监督 mAP**。

---

## 0. 准备（一次性）

1. **手机验证**（否则开不了 GPU/联网）：https://www.kaggle.com/settings → Phone Verification。
2. 新建 Notebook 后，右侧面板：
   - **Settings → Accelerator = GPU T4 x1**（P100 也行，notebook 内置 torch 垫片自动处理）；
   - **Settings → Internet = ON**（要 pip 装 open_clip、下 CLIP/ResNet/yolov5n.pt 权重）。
3. **挂载 NEU-DET 数据集**：右侧 **Add Input → Datasets** 搜 `NEU-DET`，挂载含
   `IMAGES/*.jpg` 与 `ANNOTATIONS/*.xml` 的镜像（项目用的是 `zy12345/neudet`；换镜像也没关系，
   notebook 里 `find_neudet()` 会自动在 `/kaggle/input` 下找这两个目录）。

> notebook 已固定 `SEED=42`，train/val/test 划分与 A/B 同源，保证 mAP 可直接和 YOLOv8n 0.770 对比。

---

## 第 1 步：跑伪标注管线 `weak_pseudo_label_demo.ipynb`

**输入**：NEU-DET 数据集（Add Input）。
**做什么**：CLIP 零样本基准 → ResNet18 图级分类（只用文件名前缀当标签，零框标注）→ Grad-CAM 定位
→ 阈值+连通域出伪框 →（可选 MobileSAM，默认 `USE_SAM=False` 跳过）。

1. 把 `notebooks/weak_pseudo_label_demo.ipynb` 内容贴进 Kaggle Notebook（或 `kaggle kernels push`）。
2. **Run All**。约 10~20 分钟（GPU）。
3. **记下最后一个 cell 打印的 JSON**（`pseudo_summary.json`），要回填到报告：
   - `clip_zero_shot_val_acc` ← **CLIP 零样本精度**（弱监督下限，预期 0.1~0.4）
   - `resnet18_image_level_val_acc` ← ResNet18 图级分类精度
   - `gradcam_localization_hit_rate` ← Grad-CAM 定位 proxy 命中率
   - `pseudo_boxes_total` / `pseudo_imgs_with_box` ← 伪框数量
4. **产出文件**（在 `/kaggle/working/`，右侧 Output 可见）：
   - `pseudo_labels.zip`（内含 `labels/*.txt` 1260 张 train 图的 YOLO 伪标签 + `split_manifest.csv`）
   - `pseudo_summary.json`
   - `resnet18_neudet_cls.pt`
5. **关键**：把产物持久化，供第 2 步挂载——二选一：
   - **简单**：在第 1 个 notebook 的 Output 页点 **"New Dataset" / Save Version**，把 `/kaggle/working`
     存成一个 Kaggle Dataset（如命名 `weak-pseudo-labels-d`）；
   - 或直接在**同一个 notebook** 里接着跑第 2 步（见下）。

---

## 第 2 步：跑弱监督训练 `train_yolov5n_pseudo_neudet.ipynb`

**输入（两个都要 Add Input）**：
1. NEU-DET 数据集（同第 0 步）；
2. 第 1 步产物：`pseudo_labels.zip` 所在的 Dataset/Kernel Output
   （Add Input → 选你刚存的 `weak-pseudo-labels-d`，或 **Notebook Output** 选第 1 个 kernel）。
   notebook 里 `find_pseudo_zip()` 会自动在 `/kaggle/input` 下找 `pseudo_labels.zip`。

**做什么**：用**伪标签当 train**、test 集用**真值框**评估，训 YOLOv5n 100 epoch，导出 ONNX。

1. 贴入 `notebooks/train_yolov5n_pseudo_neudet.ipynb`，**Run All**。约 20~30 分钟（GPU T4）。
2. **记下 val 输出**：
   - 每类 `AP50 ...` 行；
   - 最后 meta JSON 里的 **`mAP50`** 与 **`mAP50_95`** ← 这是弱监督主结果；
   - `cpu_ms_per_image`、`onnx_MB`、`sha256`。
3. **产出文件**（`/kaggle/working/`）：
   - `yolov5n_neudet-weak_v1.onnx`
   - `yolov5n_neudet-weak_v1.meta.json`（已含 mAP、sha256、与 YOLOv8n 0.770 的对比说明）

> 若 `find_pseudo_zip()` 报 `未找到 pseudo_labels.zip`：说明第 1 步产物没挂上——
> 回到 Add Input，确认第 1 个 kernel 的 Output 已添加（挂载后 zip 会在 `/kaggle/input/<名字>/` 下）。

---

## 第 3 步：下载 → 校验 → 入库 → 回填

1. 从第 2 步 notebook 的 Output 下载这两个文件到本地：
   - `yolov5n_neudet-weak_v1.onnx`
   - `yolov5n_neudet-weak_v1.meta.json`
2. 放进项目 `models/`，然后**必须过 ONNX 校验**（AGENTS.md §4.2）：
   ```powershell
   cd backend
   .\.venv\Scripts\python.exe ..\scripts\validate_onnx.py ..\models\yolov5n_neudet-weak_v1.onnx --size 640
   # 校验输入输出形状 + CPU 单张耗时；通过才算入库合格
   ```
3. 回填两处（把 `_待填_` 换成真实值）：
   - **`models/README.md`** 的 `yolov5n_neudet-weak_v1.onnx` 行：Kaggle kernel 链接、sha256、
     `mAP50 x.xxx / mAP50-95 x.xxx；CPU xx ms/张`、日期；
   - **`reports/experiments/2026-09-06_d_weak-vlm-pseudo.md`** §4 表格：
     CLIP 零样本 acc、YOLOv5n 弱监督 mAP50/mAP50-95（用第 1、2 步记下的数字）。
4. 顺手把 `notebooks/README.md` 里 D 的两行状态从 🔄 改成 ✅。

---

## 常见坑（notebook 已内置处理，出问题先查这里）

| 现象 | 原因 / 处理 |
|---|---|
| 开不了 GPU / Internet 灰色 | 没做手机验证（第 0 步第 1 点） |
| `pip install` 或下权重卡住/超时 | Internet 没开 ON；CLIP/ResNet/yolov5n.pt 都要联网 |
| P100 上 torch 报错 | notebook 已自动垫片 `torch==2.5.1+cu121`，确认没手动改 |
| numpy 报错 / ultralytics 崩 | 保持 `numpy<2.1`（notebook 已指定），不要升级 |
| `未找到 NEU-DET` | Add Input 没挂数据集，或镜像目录名不含 IMAGES/ANNOTATIONS |
| `未找到 pseudo_labels.zip` | 第 1 步产物没作为第 2 步 Input 挂上 |
| mAP 很低/为 0 | 先看 `pseudo_summary.json` 的 `pseudo_imgs_with_box` 是否>0；伪框太少说明 Grad-CAM 阈值 `CAM_THR` 偏高，可降到 0.4 重跑第 1 步 |

---

## 一句话流程

挂 NEU-DET → 跑 `weak_pseudo_label_demo`（存产物为 Dataset）→ 挂 NEU-DET + 该产物 →
跑 `train_yolov5n_pseudo_neudet`（得 mAP + ONNX）→ 下载过 `validate_onnx.py` → 回填 models/README 与报告 §4。
