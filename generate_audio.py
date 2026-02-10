import os
import json
from gtts import gTTS

# Load labels
with open("labels.json", "r") as f:
    labels = json.load(f)

# Load Kannada name map
with open("kannada_names.json", "r", encoding="utf-8") as f:
    kannada_map = json.load(f)

# Create folders
base = "static/pregenerated_audio"
en_dir = os.path.join(base, "en")
kn_dir = os.path.join(base, "kn")

os.makedirs(en_dir, exist_ok=True)
os.makedirs(kn_dir, exist_ok=True)

def get_texts(label):
    name, freshness = label.split("_")

    # English text
    en_text = f"{freshness.capitalize()} {name.capitalize()}"

    # Kannada text
    kn_name = kannada_map.get(name, name)
    kn_state = "ತಾಜಾ ಇದೆ" if freshness == "fresh" else "ಹಾಳಾಗಿದೆ"
    kn_text = f"{kn_name} {kn_state}"

    return en_text, kn_text

print("Generating fast English + Kannada audio with gTTS...")

for label in labels:
    en_text, kn_text = get_texts(label)

    # ENGLISH AUDIO (gTTS)
    en_path = os.path.join(en_dir, f"{label}.mp3")
    tts_en = gTTS(en_text, lang="en")
    tts_en.save(en_path)

    # KANNADA AUDIO (gTTS)
    kn_path = os.path.join(kn_dir, f"{label}.mp3")
    tts_kn = gTTS(kn_text, lang="kn")
    tts_kn.save(kn_path)

    print("✔", label)

print("\n🎉 ALL AUDIO FILES GENERATED SUCCESSFULLY!")
