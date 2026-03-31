# 基于 CLIP 的细粒度犬种图文检索系统

<p align="center">
  <img src="./assets/demo_beagle.png" alt="Beagle Retrieval Demo" width="85%">
</p>

<p align="center">
  <em>输入文本 query 后，系统返回最相关的 Top-5 犬种图片及相似度分数。</em>
</p>

---

## 项目简介

本项目实现了一个基于预训练 CLIP 的细粒度犬种图文检索系统。  
用户输入英文文本查询，例如：

- `samoyed`
- `beagle`
- `golden retriever`

系统返回图库中最相关的 Top-5 图片及其相似度分数。

这个项目的重点不是从零训练一个犬种分类模型，而是搭建一个完整的多模态检索闭环，包括：

- 数据集接入与类别筛选
- 本地图像库构建
- 图片向量库预计算
- 文本到图片的相似度检索
- Top-k 结果展示
- Prompt Sensitivity Analysis
- Fine-grained Confusion Analysis

当前版本为 **dogs8**，包含以下 8 个犬种：

- Beagle
- Golden Retriever
- Labrador Retriever
- Border Collie
- German Shepherd
- Siberian Husky
- Samoyed
- Pomeranian

---

## 项目目标

- 实现细粒度犬种的 text-to-image retrieval
- 支持 Top-5 检索结果返回
- 构建离线图片向量库，避免每次对全图库重复编码
- 对不同 prompt 写法进行对比实验
- 分析细粒度类别之间的混淆现象
- 提供可展示的本地 demo

---

## 技术路线

### 离线阶段
1. 接入 Stanford Dogs 数据集
2. 筛选目标犬种并导出本地图像库
3. 使用 CLIP 提取所有图片 embedding
4. 保存图片向量库与 metadata

### 在线阶段
1. 用户输入英文 query
2. 使用 CLIP 提取文本 embedding
3. 与图片向量库做相似度计算
4. 返回 Top-k 检索结果并可视化展示

---

## 项目结构

```text
clip_dog_retrieval/
├── README.md
├── assets/
│   ├── demo_beagle.png
│   ├── demo_samoyed.png
│   └── prompt_case_labrador.png
├── data/
│   └── dogs8/
│       ├── images/
│       └── metadata.csv
├── artifacts/
│   ├── dogs8_index/
│   │   ├── image_embeddings.npy
│   │   ├── image_metadata.csv
│   │   └── label_map.json
│   ├── dogs8_eval/
│   │   ├── overall_metrics.json
│   │   ├── per_class_metrics.csv
│   │   └── topk_details.csv
│   └── dogs8_prompt_study/
│       ├── overall_prompt_metrics.json
│       ├── prompt_metrics.csv
│       ├── prompt_topk_details.csv
│       └── breed_prompt_summary.csv
├── scripts/
│   ├── check_stanford_dogs.py
│   ├── export_dogs8.py
│   └── show_labels.py
├── src/
│   ├── build_image_index.py
│   ├── query_text.py
│   ├── query_and_show.py
│   ├── evaluate_retrieval.py
│   └── prompt_study.py
└── tfds_data/