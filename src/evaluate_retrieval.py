import json
from pathlib import Path

import clip
import numpy as np
import pandas as pd
import torch


ROOT = Path(__file__).resolve().parent.parent
ARTIFACT_DIR = ROOT / "artifacts" / "dogs8_index"
OUT_DIR = ROOT / "artifacts" / "dogs8_eval"

EMB_PATH = ARTIFACT_DIR / "image_embeddings.npy"
META_PATH = ARTIFACT_DIR / "image_metadata.csv"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
TOP_K = 5
EVAL_SPLIT = "test"

# 评估时使用的标准查询词
QUERY_MAP = {
    "n02088364-beagle": "beagle",
    "n02099601-golden_retriever": "golden retriever",
    "n02099712-labrador_retriever": "labrador retriever",
    "n02106166-border_collie": "border collie",
    "n02106662-german_shepherd": "german shepherd",
    "n02110185-siberian_husky": "siberian husky",
    "n02111889-samoyed": "samoyed",
    "n02112018-pomeranian": "pomeranian",
}


def encode_text(model, text: str, device: str) -> np.ndarray:
    tokens = clip.tokenize([text]).to(device)
    with torch.no_grad():
        text_features = model.encode_text(tokens)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)
    return text_features.cpu().numpy()[0].astype(np.float32)


def safe_display_name(row: pd.Series) -> str:
    if "breed_display" in row and pd.notna(row["breed_display"]):
        return row["breed_display"]
    return row["breed_en"]


def main():
    print(f"Using device: {DEVICE}")

    if not EMB_PATH.exists():
        raise FileNotFoundError(f"找不到向量库文件: {EMB_PATH}")
    if not META_PATH.exists():
        raise FileNotFoundError(f"找不到元数据文件: {META_PATH}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. 读取数据
    image_embeddings = np.load(EMB_PATH)
    df = pd.read_csv(META_PATH).reset_index(drop=True)

    if "embedding_index" not in df.columns:
        df["embedding_index"] = np.arange(len(df))

    # 2. 只用 test 子集做评估图库
    gallery_df = df[df["split"] == EVAL_SPLIT].copy().reset_index(drop=True)
    gallery_indices = gallery_df["embedding_index"].to_numpy()
    gallery_embeddings = image_embeddings[gallery_indices]

    print(f"评估图库 split = {EVAL_SPLIT}")
    print(f"评估图片数 = {len(gallery_df)}")

    # 3. 加载 CLIP
    model, _ = clip.load("ViT-B/32", device=DEVICE)
    model.eval()

    per_class_rows = []
    detailed_rows = []

    # 4. 对每个类别做一次文本检索评估
    for breed_en, query_text in QUERY_MAP.items():
        gt_mask = (gallery_df["breed_en"] == breed_en).to_numpy()
        gt_count = int(gt_mask.sum())

        if gt_count == 0:
            print(f"[跳过] {breed_en} 在 {EVAL_SPLIT} 中没有样本")
            continue

        text_vec = encode_text(model, query_text, DEVICE)
        scores = gallery_embeddings @ text_vec

        top_indices = np.argsort(-scores)[:TOP_K]
        top_rows = gallery_df.iloc[top_indices].copy().reset_index(drop=True)

        top_pred_breeds = top_rows["breed_en"].tolist()
        top_pred_display = [
            top_rows.iloc[i]["breed_display"]
            if "breed_display" in top_rows.columns and pd.notna(top_rows.iloc[i]["breed_display"])
            else top_rows.iloc[i]["breed_en"]
            for i in range(len(top_rows))
        ]

        top1_correct = int(top_pred_breeds[0] == breed_en)
        top5_recall = int(breed_en in top_pred_breeds)
        top5_correct_count = int(sum(x == breed_en for x in top_pred_breeds))

        first_hit_rank = None
        for i, pred in enumerate(top_pred_breeds, start=1):
            if pred == breed_en:
                first_hit_rank = i
                break

        # 如果 top1 错了，记录一下最主要的混淆类
        top1_confusion = ""
        if top_pred_breeds[0] != breed_en:
            top1_confusion = top_pred_display[0]

        # 计算正确类和非正确类的平均相似度，方便后面分析
        mean_pos_score = float(scores[gt_mask].mean())
        mean_neg_score = float(scores[~gt_mask].mean())

        display_name = (
            gallery_df[gallery_df["breed_en"] == breed_en]["breed_display"].iloc[0]
            if "breed_display" in gallery_df.columns
            and pd.notna(gallery_df[gallery_df["breed_en"] == breed_en]["breed_display"].iloc[0])
            else breed_en
        )

        per_class_rows.append({
            "breed_en": breed_en,
            "breed_display": display_name,
            "query_text": query_text,
            "test_image_count": gt_count,
            "top1_accuracy": top1_correct,
            "top5_recall": top5_recall,
            "top5_correct_count": top5_correct_count,
            "first_hit_rank": first_hit_rank if first_hit_rank is not None else -1,
            "top1_confusion": top1_confusion,
            "mean_pos_score": mean_pos_score,
            "mean_neg_score": mean_neg_score,
            "score_gap": mean_pos_score - mean_neg_score,
        })

        for rank, (_, row) in enumerate(top_rows.iterrows(), start=1):
            detailed_rows.append({
                "query_breed_en": breed_en,
                "query_breed_display": display_name,
                "query_text": query_text,
                "rank": rank,
                "score": float(scores[top_indices[rank - 1]]),
                "pred_breed_en": row["breed_en"],
                "pred_breed_display": safe_display_name(row),
                "pred_split": row["split"],
                "image_path": row["image_path"],
                "is_correct": int(row["breed_en"] == breed_en),
            })

    # 5. 汇总整体指标
    per_class_df = pd.DataFrame(per_class_rows)
    detailed_df = pd.DataFrame(detailed_rows)

    overall_metrics = {
        "eval_split": EVAL_SPLIT,
        "num_classes": int(len(per_class_df)),
        "top1_accuracy": float(per_class_df["top1_accuracy"].mean()),
        "top5_recall": float(per_class_df["top5_recall"].mean()),
        "avg_top5_correct_count": float(per_class_df["top5_correct_count"].mean()),
        "avg_score_gap": float(per_class_df["score_gap"].mean()),
    }

    # 6. 保存结果
    per_class_df.to_csv(OUT_DIR / "per_class_metrics.csv", index=False, encoding="utf-8-sig")
    detailed_df.to_csv(OUT_DIR / "topk_details.csv", index=False, encoding="utf-8-sig")

    with open(OUT_DIR / "overall_metrics.json", "w", encoding="utf-8") as f:
        json.dump(overall_metrics, f, ensure_ascii=False, indent=2)

    # 7. 打印结果
    print("\n=== Overall Metrics ===")
    for k, v in overall_metrics.items():
        if isinstance(v, float):
            print(f"{k}: {v:.4f}")
        else:
            print(f"{k}: {v}")

    print("\n=== Per-Class Metrics ===")
    print(
        per_class_df[
            [
                "breed_display",
                "query_text",
                "test_image_count",
                "top1_accuracy",
                "top5_recall",
                "top5_correct_count",
                "first_hit_rank",
                "top1_confusion",
                "score_gap",
            ]
        ].to_string(index=False)
    )

    print(f"\n结果已保存到: {OUT_DIR}")


if __name__ == "__main__":
    main()