from pathlib import Path

import clip
import numpy as np
import pandas as pd
import torch


ROOT = Path(__file__).resolve().parent.parent
ARTIFACT_DIR = ROOT / "artifacts" / "dogs8_index"

EMB_PATH = ARTIFACT_DIR / "image_embeddings.npy"
META_PATH = ARTIFACT_DIR / "image_metadata.csv"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
TOP_K = 5


def main():
    print(f"Using device: {DEVICE}")

    # 1. 读取图片向量库
    image_embeddings = np.load(EMB_PATH)
    df = pd.read_csv(META_PATH)

    # 2. 加载 CLIP
    model, _ = clip.load("ViT-B/32", device=DEVICE)
    model.eval()

    while True:
        query = input("\n请输入英文犬种名（输入 quit 退出）: ").strip()
        if query.lower() == "quit":
            break
        if not query:
            continue

        # 3. 文本编码
        text_tokens = clip.tokenize([query]).to(DEVICE)

        with torch.no_grad():
            text_features = model.encode_text(text_tokens)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)

        text_features = text_features.cpu().numpy()  # shape: (1, 512)

        # 4. 相似度计算
        scores = image_embeddings @ text_features[0]   # 因为都归一化了，所以点积就是余弦相似度
        top_indices = np.argsort(-scores)[:TOP_K]

        # 5. 打印结果
        print(f"\n查询词: {query}")
        print(f"Top-{TOP_K} 结果：")
        print("-" * 80)

        for rank, idx in enumerate(top_indices, start=1):
            row = df.iloc[idx]
            score = float(scores[idx])

            breed_display = row.get("breed_display", row["breed_en"])
            image_path = row["image_path"]

            print(f"[{rank}] score={score:.4f}")
            print(f"    breed: {breed_display}")
            print(f"    split: {row['split']}")
            print(f"    path : {image_path}")
            print("-" * 80)


if __name__ == "__main__":
    main()