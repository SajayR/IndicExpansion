from safetensors.torch import load_file, save_file

state = load_file("model.safetensors", device="cpu")

clean_state = {}

for k, v in state.items():
    # we only care about EMA transformer weights
    if k.startswith("ema_model._orig_mod.transformer."):
        # strip "ema_model._orig_mod." so keys become "transformer.xxx"
        new_k = k.replace("ema_model._orig_mod.", "", 1)
        clean_state[new_k] = v
    else:
        # drop vocoder.* and anything else
        continue

save_file(clean_state, "model_cfmonly.safetensors")
print("Saved cleaned CFM weights to model_cfmonly.safetensors")
