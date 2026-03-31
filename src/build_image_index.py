import json
from pathlib import Path

import clip
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm


ROOT = Path(__file__).resolve().parent.parent
META_PATH = ROOT / "data" / "dogs8" / "metadata.csv"
OUT_DIR = ROOT / "artifacts" / "dogs8_index"

BATCH_SIZE = 64
NUM_WORKERS = 0
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

BREED_DISPLAY_MAP = {
    "n02088364-beagle": "Beagle",
    "n02099601-golden_retriever": "Golden Retriever",
    "n02099712-labrador_retriever": "Labrador Retriever",
    "n02106166-border_collie": "Border Collie",
    "n02106662-german_shepherd": "German Shepherd",
    "n02110185-siberian_husky": "Siberian Husky",
    "n02111889-samoyed": "Samoyed",
    "n02112018-pomeranian": "Pomeranian",
}


class DogImageDataset(Dataset):
    def __init__(self, dataframe: pd.DataFrame, preprocess):
        self.df = dataframe.reset_index(drop=True)
        self.preprocess = preprocess

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        image_path = row["image_path"]

        image = Image.open(image_path).convert("RGB")
        image_tensor = self.preprocess(image)

        return image_tensor, idx


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Using device: {DEVICE}")

    # 1) 读取 metadata
    df = pd.read_csv(META_PATH)

    # 2) 增加更适合展示的类别名
    df["breed_display"] = df["breed_en"].map(BREED_DISPLAY_MAP)

    if df["breed_display"].isnull().any():
        missing = df[df["breed_display"].isnull()]["breed_en"].unique().tolist()
        raise ValueError(f"这些类别没有映射到展示名: {missing}")

    # 3) 加载 CLIP
    model, preprocess = clip.load("ViT-B/32", device=DEVICE)
    model.eval()

    # 4) 构建数据集
    dataset = DogImageDataset(df, preprocess)
    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=(DEVICE == "cuda"),
    )

    # 5) 批量提取 image embeddings
    all_embeddings = []

    with torch.no_grad():
        for images, indices in tqdm(loader, desc="Extracting image embeddings"):
            images = images.to(DEVICE)

            image_features = model.encode_image(images)
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)

            all_embeddings.append(image_features.cpu().numpy())

    embeddings = np.vstack(all_embeddings).astype(np.float32)

    # 6) 保存结果
    np.save(OUT_DIR / "image_embeddings.npy", embeddings)

    # 保存一个和 embedding 顺序严格对应的 metadata
    df = df.reset_index(drop=True).copy()
    df["embedding_index"] = np.arange(len(df))
    df.to_csv(OUT_DIR / "image_metadata.csv", index=False, encoding="utf-8-sig")

    # 保存展示名映射
    with open(OUT_DIR / "label_map.json", "w", encoding="utf-8") as f:
        json.dump(BREED_DISPLAY_MAP, f, ensure_ascii=False, indent=2)

    print("\nDone.")
    print(f"embeddings shape: {embeddings.shape}")
    print(f"saved to: {OUT_DIR}")


if __name__ == "__main__":
    main()