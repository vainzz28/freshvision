import pyttsx3, os, json
from model_utils import load_labels
with open('kannada_names.json','r',encoding='utf-8') as f:
    knames = json.load(f)

labels = load_labels()
os.makedirs('static/pregenerated_audio/en', exist_ok=True)
os.makedirs('static/pregenerated_audio/kn', exist_ok=True)

engine = pyttsx3.init()
# you can set voice properties here if needed
for label in labels:
    name, state = label.rsplit('_',1)
    en_text = f"{name.capitalize()} — {state.capitalize()}"
    en_path = f"static/pregenerated_audio/en/{label}.mp3"
    engine.save_to_file(en_text, en_path)
engine.runAndWait()
print('Offline English generation done. Kannada generation offline not supported reliably; use generate_audio.py (gTTS) if internet available)')
