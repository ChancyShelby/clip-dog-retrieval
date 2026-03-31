from pathlib import Path

import clip
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image


ROOT = Path(__file__).resolve().parent.parent
ARTIFACT_DIR = ROOT / "artifacts" / "dogs8_index"

EMB_PATH = ARTIFACT_DIR / "image_embeddings.npy"
META_PATH = ARTIFACT_DIR / "image_metadata.csv"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
TOP_K = 5


def retrieve_top_k(query: str, model, image_embeddings: np.ndarray, df: pd.DataFrame, top_k: int = 5):
    text_tokens = clip.tokenize([query]).to(DEVICE)

    with torch.no_grad():
        text_features = model.encode_text(text_tokens)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)

    text_features = text_features.cpu().numpy()[0]  # shape: (512,)
    scores = image_embeddings @ text_features
    top_indices = np.argsort(-scores)[:top_k]

    results = []
    for rank, idx in enumerate(top_indices, start=1):
        row = df.iloc[idx]
        results.append({
            "rank": rank,
            "score": float(scores[idx]),
            "breed_en": row["breed_en"],
            "breed_display": row["breed_display"] if "breed_display" in row and pd.notna(row["breed_display"]) else row["breed_en"],
            "split": row["split"],
            "image_path": row["image_path"],
        })
    return results


def show_results(query: str, results: list[dict]):
    fig, axes = plt.subplots(1, len(results), figsize=(4 * len(results), 5))
    if len(results) == 1:
        axes = [axes]

    for ax, item in zip(axes, results):
        image = Image.open(item["image_path"]).convert("RGB")
        ax.imshow(image)
        ax.axis("off")
        ax.set_title(
            f"#{item['rank']}\n"
            f"{item['breed_display']}\n"
            f"score={item['score']:.4f}",
            fontsize=10
        )

    fig.suptitle(f"Query: {query}", fontsize=14)
    plt.tight_layout()
    plt.show()


def print_results(query: str, results: list[dict]):
    print(f"\n查询词: {query}")
    print(f"Top-{len(results)} 结果：")
    print("-" * 80)

    for item in results:
        print(f"[{item['rank']}] score={item['score']:.4f}")
        print(f"    breed: {item['breed_display']}")
        print(f"    split: {item['split']}")
        print(f"    path : {item['image_path']}")
        print("-" * 80)


def main():
    print(f"Using device: {DEVICE}")

    if not EMB_PATH.exists():
        raise FileNotFoundError(f"找不到向量库文件: {EMB_PATH}")
    if not META_PATH.exists():
        raise FileNotFoundError(f"找不到元数据文件: {META_PATH}")

    image_embeddings = np.load(EMB_PATH)
    df = pd.read_csv(META_PATH)

    model, _ = clip.load("ViT-B/32", device=DEVICE)
    model.eval()

    while True:
        query = input("\n请输入英文犬种名（输入 quit 退出）: ").strip()
        if query.lower() == "quit":
            print("已退出。")
            break
        if not query:
            continue

        results = retrieve_top_k(
            query=query,
            model=model,
            image_embeddings=image_embeddings,
            df=df,
            top_k=TOP_K,
        )

        print_results(query, results)
        show_results(query, results)


if __name__ == "__main__":
    main()