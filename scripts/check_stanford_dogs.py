import tensorflow_datasets as tfds

TFDS_DIR = r"/tfds_data"

print("1. start")
builder = tfds.builder("stanford_dogs", data_dir=TFDS_DIR)
print("2. builder ok")

builder.download_and_prepare()
print("3. prepare done")

print(builder.info)
print("4. all done")