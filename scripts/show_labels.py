import tensorflow_datasets as tfds

TFDS_DIR = r"/tfds_data"

builder = tfds.builder("stanford_dogs", data_dir=TFDS_DIR)
label_names = builder.info.features["label"].names

print(f"总类别数: {len(label_names)}")
print("=" * 80)

for i, name in enumerate(label_names):
    print(f"{i:03d}  {name}")

print("=" * 80)

keywords = [
    "golden", "labrador", "samoyed", "husky", "shiba",
    "corgi", "border", "german", "shepherd", "beagle",
    "pomeranian", "retriever", "collie"
]

print("\n关键词筛选结果：")
for kw in keywords:
    print(f"\n--- {kw} ---")
    found = False
    for i, name in enumerate(label_names):
        if kw.lower() in name.lower():
            print(f"{i:03d}  {name}")
            found = True
    if not found:
        print("未找到")