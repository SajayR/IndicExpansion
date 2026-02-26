from datasets import load_dataset, load_from_disk

ds = load_dataset("/data/IndicVoicesR/", "default")
ex = ds[0]
print(ex["audio"])
# -> {'path': '/some/path/to/file.flac',
#     'array': np.ndarray(...),
#     'sampling_rate': 16000}
