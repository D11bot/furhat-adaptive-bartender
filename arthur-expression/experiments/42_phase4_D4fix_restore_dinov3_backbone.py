# =====================================================================================
# I use this cell before D4 when an earlier notebook cell replaced the DINOv3 backbone with a model label.
# It restores the frozen network in the existing session using the checkpoint settings from E0.
# =====================================================================================
import os
from pathlib import Path
import torch
from transformers import AutoImageProcessor, AutoModel

MODEL_DIR = globals().get("MODEL_DIR")
MODEL_ID = globals().get("MODEL_ID", "facebook/dinov3-vits16-pretrain-lvd1689m")

if "model" in globals() and not hasattr(model, "config"):
    print(f"`model` currently holds {type(model).__name__} = {model!r} -> deleting it")
    del model

if "model" not in globals():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if MODEL_DIR is not None:
        model_source, load_args = str(Path(MODEL_DIR)), {"local_files_only": True}
    else:
        token = os.environ.get("HF_TOKEN")
        if not token:
            from kaggle_secrets import UserSecretsClient
            token = UserSecretsClient().get_secret("HF_TOKEN")
        model_source, load_args = MODEL_ID, {"token": token}
    if "processor" not in globals():
        processor = AutoImageProcessor.from_pretrained(model_source, **load_args)
    model = AutoModel.from_pretrained(model_source, **load_args).to(device).eval()
    model.requires_grad_(False)
    if model.config.model_type != "dinov3_vit" or model.config.hidden_size != 384:
        raise ValueError("Expected the DINOv3 ViT-S/16 checkpoint.")

print("Backbone restored:", model.config.model_type, "| hidden", model.config.hidden_size, "| device", next(model.parameters()).device)
print("-> now run the D4 cell again.")
