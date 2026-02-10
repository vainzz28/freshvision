import torch
import timm
import base64
import cv2
import numpy as np
from PIL import Image
import io
import torch
import timm
from torchvision import transforms

# ===== PREPROCESS FOR BASE64 IMAGE =====
def preprocess_image_b64(b64_string):
    # Decode base64 → bytes
    img_bytes = base64.b64decode(b64_string.split(",")[-1])
    
    # Bytes → PIL Image
    img = Image.open(io.BytesIO(img_bytes)).convert("RGB")

    # Resize & normalize
    transform = transforms.Compose([
        transforms.Resize((224,224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406], [0.229,0.224,0.225])
    ])

    img = transform(img).unsqueeze(0)
    return img


def load_model(model_path, device):
    print("Loading model from:", model_path)

    checkpoint = torch.load(model_path, map_location=device)
    classes = checkpoint["classes"]
    num_classes = len(classes)

    print("Detected number of classes:", num_classes)

    model = timm.create_model("convnext_tiny", pretrained=False, num_classes=num_classes)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    return model, classes

