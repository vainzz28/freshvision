import os
import threading
import base64, io
from flask import Flask, request, jsonify, render_template
from PIL import Image
import torch
from torchvision import transforms
import timm
import json

APP_ROOT = os.path.dirname(os.path.abspath(__file__))
MODEL_FILENAME = "example_eights.pth"   # <-- your model filename (exact)
MODEL_PATH = os.path.join(APP_ROOT, MODEL_FILENAME)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def load_model_from_checkpoint(path, device):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model not found: {path}")
    checkpoint = torch.load(path, map_location=device)
    # If checkpoint contains saved state and class list
    if 'model_state_dict' in checkpoint and 'classes' in checkpoint:
        classes = checkpoint['classes']
        num_classes = len(classes)
        model = timm.create_model('convnext_tiny', pretrained=False, num_classes=num_classes)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.to(device)
        model.eval()
        return model, classes
    # fallback: maybe the file is a raw state_dict for a particular num_classes (e.g. 20)
    else:
        state = checkpoint if isinstance(checkpoint, dict) else None
        if state and all(k.startswith('head') or 'weight' in k or 'bias' in k for k in state.keys()):
            # Attempt to load into a 20-class convnext (best-effort)
            model = timm.create_model('convnext_tiny', pretrained=False, num_classes=20)
            model.load_state_dict(state)
            classes = []
            return model, classes
        raise RuntimeError("Checkpoint format not recognized. Expected dict with 'model_state_dict' and 'classes' keys.")

# Preprocess pipeline for ConvNeXt
preprocess = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])

# Load model (run at startup)
try:
    model, classes = load_model_from_checkpoint(MODEL_PATH, DEVICE)
    print("Model loaded. Classes:", len(classes))
except Exception as e:
    print("Model load error:", e)
    model = None
    classes = []

model_lock = threading.Lock()

app = Flask(__name__, static_folder='static', template_folder='templates')

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json(force=True)
        if not data or "image" not in data:
            return jsonify({"error":"no image"}), 400
        b64 = data["image"]
        if "," in b64:
            b64 = b64.split(",",1)[1]
        img_bytes = base64.b64decode(b64)
        pil_img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        if model is None:
            return jsonify({"error":"model not loaded"}), 500
        input_tensor = preprocess(pil_img).unsqueeze(0).to(DEVICE)
        with model_lock:
            with torch.no_grad():
                outputs = model(input_tensor)
                probs = torch.nn.functional.softmax(outputs, dim=1)
                top_prob, top_idx = torch.max(probs, dim=1)
        idx = int(top_idx.cpu().item())
        prob = float(top_prob.cpu().item())
        label = classes[idx] if len(classes)>idx else f"class_{idx}"
        en_audio = f"/static/pregenerated_audio/en/{label}.mp3"
        kn_audio = f"/static/pregenerated_audio/kn/{label}.mp3"
        return jsonify({"label":label, "probability":prob, "en_audio":en_audio, "kn_audio":kn_audio})
    except Exception as e:
        return jsonify({"error":str(e)}), 500

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
