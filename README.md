FreshVision — Real-time Fruit & Vegetable Freshness Detector (ConvNeXt Tiny) — ALL FEATURES
==========================================================================================
This package expands the previous FreshVision project with:
- Offline TTS option (pyttsx3) + online gTTS pre-generation scripts
- Native Kannada names mapping
- Script to pre-generate MP3 audio for all labels (English + Kannada)
- Flask server variant that serves pre-generated static audio (fast/no TTS on-the-fly)
- Instructions and helper to create a Windows .exe using PyInstaller (build script included)

Important notes:
- gTTS (used for pre-generation) requires internet.
- pyttsx3 (offline) can generate English audio reliably on Windows. Kannada offline voices on Windows are typically **not** available by default. For Kannada, pre-generation with gTTS is recommended if internet is available.
- The package still requires you to train the ConvNeXt Tiny model on your dataset and place the checkpoint file in the project root as `example_weights.pth`.

Quick run (server with pre-generated audio):
1. Install packages:
   ```
   python -m venv venv
   venv\Scripts\activate
   pip install -r requirements.txt
   pip install pyttsx3
   ```
2. Generate audio (requires internet for Kannada if using gTTS):
   ```
   python generate_audio.py
   ```
   This will create `static/pregenerated_audio/en/<label>.mp3` and `static/pregenerated_audio/kn/<label>.mp3`.

3. Run the offline server:
   ```
   python app_offline.py
   ```
   Visit http://localhost:5000

Building a Windows .exe (optional)
---------------------------------
We include `build_exe.bat` which runs PyInstaller. Steps:
1. Install PyInstaller in your venv: `pip install pyinstaller`
2. Run the build script: `build_exe.bat`
3. The .exe will appear in the `dist\app_offline` folder.

Files included (high level):
- train.py (same as before)
- model_utils.py (same)
- app.py (original TTS-on-the-fly using gTTS)
- app_offline.py (serves pre-generated static audio files; supports pyttsx3 fallback)
- generate_audio.py (pre-generate audio using gTTS for Kannada and gTTS/pyttsx3 for English)
- generate_audio_offline.py (attempt offline generation using pyttsx3 only; Kannada may not be supported)
- kannada_names.json (native Kannada food names mapping)
- build_exe.bat (PyInstaller runner)
- requirements.txt, labels.json, templates/, static/, etc.

See generate_audio.py and app_offline.py for details and customization.
