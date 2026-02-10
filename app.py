# Original app using on-the-fly gTTS. Kept for reference.
from flask import Flask, request, jsonify, send_from_directory, render_template
import os, io, base64, time
from model_utils import load_model, preprocess_image_b64
from gtts import gTTS

app = Flask(__name__, static_folder='static', template_folder='templates')
MODEL_PATH = 'example_weights.pth'
DEVICE = 'cpu'

model, classes = load_model(MODEL_PATH, device=DEVICE)

# simple mapping from label to readable English and Kannada phrases
translations = {}
for c in classes:
    name, state = c.rsplit('_',1)
    eng = f"{name.capitalize()} — {state.capitalize()}"
    kn = f"{name.capitalize()} — {'ತಾಜಾ' if state=='fresh' else 'ಹಾಳು'}"
    translations[c] = {'en': eng, 'kn': kn}

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json
    if 'image' not in data:
        return jsonify({'error':'no image'}),400
    img_b64 = data['image']
    x = preprocess_image_b64(img_b64)
    import torch
    with torch.no_grad():
        out = model(x)
        probs = torch.softmax(out, dim=1).cpu().numpy()[0]
        idx = int(probs.argmax())
        label = classes[idx]
        conf = float(probs[idx])
    eng_text = translations[label]['en']
    kn_text = translations[label]['kn']
    combined_text = eng_text + ' . ' + kn_text
    tts = gTTS(eng_text, lang='en')
    fname = f"static/audio/tts_{int(time.time()*1000)}.mp3"
    os.makedirs('static/audio', exist_ok=True)
    tts.save(fname)
    tts_kn = gTTS(kn_text, lang='kn')
    fname_kn = fname.replace('.mp3','_kn.mp3')
    tts_kn.save(fname_kn)
    return jsonify({'label': label, 'confidence': conf, 'audio_en': '/' + fname, 'audio_kn': '/' + fname_kn})

@app.route('/static/audio/<path:filename>')
def serve_audio(filename):
    return send_from_directory('static/audio', filename)

if __name__=='__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
