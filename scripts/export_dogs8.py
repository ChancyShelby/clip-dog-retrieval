from pathlib import Path
import pandas as pd
from PIL import Image
from tqdm import tqdm
import tensorflow_datasets as tfds

TFDS_DIR = r"/tfds_data"
OUT_DIR = Path(r"/data/dogs8")
IMG_DIR = OUT_DIR / "images"

OUT_DIR.mkdir(parents=True, exist_ok=True)
IMG_DIR.mkdir(parents=True, exist_ok=True)

TARGET_BREEDS = {
    "n02099601-golden_retriever",
    "n02099712-labrador_retriever",
    "n02111889-samoyed",
    "n02110185-siberian_husky",
    "n02106166-border_collie",
    "n02106662-german_shepherd",
    "n02088364-beagle",
    "n02112018-pomeranian",
}

builder = tfds.builder("stanford_dogs", data_dir=TFDS_DIR)
label_names = builder.info.features["label"].names

def export_split(split_name, rows):
    ds = builder.as_dataset(split=split_name, shuffle_files=False)
    counter = {}

    for ex in tqdm(tfds.as_numpy(ds), desc=f"export {split_name}"):
        label_id = int(ex["label"])
        breed = label_names[label_id]

        if breed not in TARGET_BREEDS:
            continue

        counter.setdefault(breed, 0)
        counter[breed] += 1

        breed_dir = IMG_DIR / breed
        breed_dir.mkdir(parents=True, exist_ok=True)

        save_name = f"{split_name}_{counter[breed]:05d}.jpg"
        save_path = breed_dir / save_name

        Image.fromarray(ex["image"]).save(save_path)

        rows.append({
            "image_path": str(save_path),
            "breed_en": breed,
            "split": split_name,
            "orig_filename": ex["image/filename"].decode("utf-8"),
        })

def main():
    rows = []
    export_split("train", rows)
    export_split("test", rows)

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "metadata.csv", index=False, encoding="utf-8-sig")

    print("\n导出完成")
    print(f"总图片数: {len(df)}")
    print("\n各类别统计：")
    print(df.groupby(["breed_en", "split"]).size())

if __name__ == "__main__":
    main()