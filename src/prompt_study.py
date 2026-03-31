import json
from pathlib import Path

import clip
import numpy as np
import pandas as pd
import torch


ROOT = Path(__file__).resolve().parent.parent
ARTIFACT_DIR = ROOT / "artifacts" / "dogs8_index"
OUT_DIR = ROOT / "artifacts" / "dogs8_prompt_study"

EMB_PATH = ARTIFACT_DIR / "image_embeddings.npy"
META_PATH = ARTIFACT_DIR / "image_metadata.csv"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
TOP_K = 5
EVAL_SPLIT = "test"

PROMPT_BANK = {
    "n02088364-beagle": [
        "beagle",
        "a photo of a beagle",
        "a dog of breed beagle",
        "a cute beagle dog",
        "a small hound dog beagle",
    ],
    "n02099601-golden_retriever": [
        "golden retriever",
        "a photo of a golden retriever",
        "a dog of breed golden retriever",
        "a friendly golden retriever dog",
        "a golden long-haired retriever dog",
    ],
    "n02099712-labrador_retriever": [
        "labrador retriever",
        "a photo of a labrador retriever",
        "a dog of breed labrador retriever",
        "a friendly labrador dog",
        "a short-haired retriever dog",
    ],
    "n02106166-border_collie": [
        "border collie",
        "a photo of a border collie",
        "a dog of breed border collie",
        "a black and white border collie dog",
        "a herding dog border collie",
    ],
    "n02106662-german_shepherd": [
        "german shepherd",
        "a photo of a german shepherd",
        "a dog of breed german shepherd",
        "a police dog german shepherd",
        "a shepherd dog with upright ears",
    ],
    "n02110185-siberian_husky": [
        "siberian husky",
        "a photo of a siberian husky",
        "a dog of breed siberian husky",
        "a sled dog husky",
        "a wolf-like husky dog",
    ],
    "n02111889-samoyed": [
        "samoyed",
        "a photo of a samoyed",
        "a dog of breed samoyed",
        "a white fluffy samoyed dog",
        "a smiling white dog samoyed",
    ],
    "n02112018-pomeranian": [
        "pomeranian",
        "a photo of a pomeranian",
        "a dog of breed pomeranian",
        "a small fluffy pomeranian dog",
        "a toy dog pomeranian",
    ],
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


def get_display_name(df: pd.DataFrame, breed_en: str) -> str:
    sub = df[df["breed_en"] == breed_en]
    if len(sub) == 0:
        return breed_en
    row = sub.iloc[0]
    return safe_display_name(row)


def evaluate_one_prompt(
    breed_en: str,
    breed_display: str,
    prompt_text: str,
    model,
    gallery_df: pd.DataFrame,
    gallery_embeddings: np.ndarray,
):
    gt_mask = (gallery_df["breed_en"] == breed_en).to_numpy()
    gt_count = int(gt_mask.sum())

    if gt_count == 0:
        return None, None

    text_vec = encode_text(model, prompt_text, DEVICE)
    scores = gallery_embeddings @ text_vec

    top_indices = np.argsort(-scores)[:TOP_K]
    top_rows = gallery_df.iloc[top_indices].copy().reset_index(drop=True)

    top_pred_breeds = top_rows["breed_en"].tolist()
    top_pred_display = [safe_display_name(top_rows.iloc[i]) for i in range(len(top_rows))]

    top1_correct = int(top_pred_breeds[0] == breed_en)
    top5_recall = int(breed_en in top_pred_breeds)
    top5_correct_count = int(sum(x == breed_en for x in top_pred_breeds))

    first_hit_rank = -1
    for i, pred in enumerate(top_pred_breeds, start=1):
        if pred == breed_en:
            first_hit_rank = i
            break

    top1_confusion = ""
    if top_pred_breeds[0] != breed_en:
        top1_confusion = top_pred_display[0]

    mean_pos_score = float(scores[gt_mask].mean())
    mean_neg_score = float(scores[~gt_mask].mean())
    score_gap = mean_pos_score - mean_neg_score

    metrics_row = {
        "breed_en": breed_en,
        "breed_display": breed_display,
        "prompt_text": prompt_text,
        "test_image_count": gt_count,
        "top1_accuracy": top1_correct,
        "top5_recall": top5_recall,
        "top5_correct_count": top5_correct_count,
        "first_hit_rank": first_hit_rank,
        "top1_confusion": top1_confusion,
        "mean_pos_score": mean_pos_score,
        "mean_neg_score": mean_neg_score,
        "score_gap": score_gap,
    }

    detail_rows = []
    for rank, (_, row) in enumerate(top_rows.iterrows(), start=1):
        detail_rows.append({
            "query_breed_en": breed_en,
            "query_breed_display": breed_display,
            "prompt_text": prompt_text,
            "rank": rank,
            "score": float(scores[top_indices[rank - 1]]),
            "pred_breed_en": row["breed_en"],
            "pred_breed_display": safe_display_name(row),
            "pred_split": row["split"],
            "image_path": row["image_path"],
            "is_correct": int(row["breed_en"] == breed_en),
        })

    return metrics_row, detail_rows


def main():
    print(f"Using device: {DEVICE}")

    if not EMB_PATH.exists():
        raise FileNotFoundError(f"找不到向量库文件: {EMB_PATH}")
    if not META_PATH.exists():
        raise FileNotFoundError(f"找不到元数据文件: {META_PATH}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    image_embeddings = np.load(EMB_PATH)
    df = pd.read_csv(META_PATH).reset_index(drop=True)

    if "embedding_index" not in df.columns:
        df["embedding_index"] = np.arange(len(df))

    gallery_df = df[df["split"] == EVAL_SPLIT].copy().reset_index(drop=True)
    gallery_indices = gallery_df["embedding_index"].to_numpy()
    gallery_embeddings = image_embeddings[gallery_indices]

    print(f"评估图库 split = {EVAL_SPLIT}")
    print(f"评估图片数 = {len(gallery_df)}")

    model, _ = clip.load("ViT-B/32", device=DEVICE)
    model.eval()

    prompt_metric_rows = []
    prompt_detail_rows = []

    for breed_en, prompt_list in PROMPT_BANK.items():
        breed_display = get_display_name(gallery_df, breed_en)

        for prompt_text in prompt_list:
            metrics_row, detail_rows = evaluate_one_prompt(
                breed_en=breed_en,
                breed_display=breed_display,
                prompt_text=prompt_text,
                model=model,
                gallery_df=gallery_df,
                gallery_embeddings=gallery_embeddings,
            )

            if metrics_row is None:
                print(f"[跳过] {breed_en} 在 {EVAL_SPLIT} 中没有样本")
                continue

            prompt_metric_rows.append(metrics_row)
            prompt_detail_rows.extend(detail_rows)

    prompt_metrics_df = pd.DataFrame(prompt_metric_rows)
    prompt_details_df = pd.DataFrame(prompt_detail_rows)

    breed_summary_df = (
        prompt_metrics_df.groupby(["breed_en", "breed_display"], as_index=False)
        .agg(
            prompt_count=("prompt_text", "count"),
            avg_top1_accuracy=("top1_accuracy", "mean"),
            avg_top5_recall=("top5_recall", "mean"),
            avg_top5_correct_count=("top5_correct_count", "mean"),
            avg_first_hit_rank=("first_hit_rank", "mean"),
            avg_score_gap=("score_gap", "mean"),
            best_prompt_by_gap=("prompt_text", lambda s: s.iloc[
                prompt_metrics_df.loc[s.index, "score_gap"].astype(float).idxmax() - s.index.min()
            ] if len(s) > 0 else ""),
        )
    )

    overall_metrics = {
        "eval_split": EVAL_SPLIT,
        "num_classes": int(prompt_metrics_df["breed_en"].nunique()),
        "num_prompts": int(len(prompt_metrics_df)),
        "overall_top1_accuracy": float(prompt_metrics_df["top1_accuracy"].mean()),
        "overall_top5_recall": float(prompt_metrics_df["top5_recall"].mean()),
        "overall_avg_top5_correct_count": float(prompt_metrics_df["top5_correct_count"].mean()),
        "overall_avg_score_gap": float(prompt_metrics_df["score_gap"].mean()),
    }

    prompt_metrics_df.to_csv(OUT_DIR / "prompt_metrics.csv", index=False, encoding="utf-8-sig")
    prompt_details_df.to_csv(OUT_DIR / "prompt_topk_details.csv", index=False, encoding="utf-8-sig")
    breed_summary_df.to_csv(OUT_DIR / "breed_prompt_summary.csv", index=False, encoding="utf-8-sig")

    with open(OUT_DIR / "overall_prompt_metrics.json", "w", encoding="utf-8") as f:
        json.dump(overall_metrics, f, ensure_ascii=False, indent=2)

    print("\n=== Overall Prompt Metrics ===")
    for k, v in overall_metrics.items():
        if isinstance(v, float):
            print(f"{k}: {v:.4f}")
        else:
            print(f"{k}: {v}")

    print("\n=== Prompt Metrics ===")
    print(
        prompt_metrics_df[
            [
                "breed_display",
                "prompt_text",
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