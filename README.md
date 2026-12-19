# LingoLens: Live Camera Translator

LingoLens reads text through a phone camera, translates it into another language, and shows the translation drawn directly over the original text. It can also read the translation out loud.

The phone acts as the camera (via an IP camera app), and a laptop runs the AI models and a simple web interface.

Phone (IP Webcam app) ──Wi-Fi──▶ Laptop (Python) ──▶ OCR + Translation ──▶ Web UI
# Features
Phone as a camera: connect to any IP camera stream (for example the IP Webcam Android app), or use the laptop webcam for testing.
Live view: the camera feed is shown in the browser in real time.
Freeze & Translate: capture one still frame on demand and process it.
Translation overlay: the original text is replaced by the translation on the image, including correct right-to-left Arabic rendering.
Language dropdowns: choose the language of the text and the language to translate to (English, Arabic, French, Spanish, German, Italian; easy to extend).
Text-to-speech: the translation can be read aloud.
Translation history: every translation is logged in a table with time, original text, translation and OCR confidence.
Confidence filter: a slider hides low-confidence OCR results.
# How it works
Step	What happens	Tool
1. Capture	The newest frame is taken from the camera stream	OpenCV
2. Detect	Text regions are located in the image	CRAFT
3. Recognize	Each region is cropped (perspective-corrected) and read	PaddleOCR
4. Translate	Recognized text is translated, in a batch, with caching	NLLB-200 (distilled 600M)
5. Overlay	Original text is painted over and the translation is drawn on top	Pillow, arabic-reshaper, python-bidi
6. Speak	The translation is converted to audio	gTTS
7. Display	Results are shown in the web interface	Gradio
 Project structure
LingoLens/
├── app.py               # Gradio web interface
├── translator_core.py   # Detection, OCR, translation, overlay, TTS
├── camera.py            # Background thread that reads the camera stream
├── requirements.txt
└── README.md
 # Requirements
Python 3.10 to 3.12
Git (CRAFT is installed from GitHub)
An Android phone with the IP Webcam app (or any app that provides an MJPEG/RTSP stream), or just a laptop webcam
Internet connection (model downloads on first run, and gTTS for speech)
About 4 GB of free disk space for the models
 Setup
bash
# 1. Create and activate a virtual environment
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # Linux / macOS

# 2. Install PaddlePaddle (CPU)
python -m pip install --upgrade pip
python -m pip install paddlepaddle==3.2.1 -i https://www.paddlepaddle.org.cn/packages/stable/cpu/

# 3. Install the other dependencies
pip install -r requirements.txt
 Usage
On the phone, open IP Webcam and tap Start server. Make sure the phone and the laptop are on the same Wi-Fi network.
The app shows an address such as http://192.168.1.23:8080. Your stream URL is that address plus /video.
Run the app:
bash
python app.py
Open http://127.0.0.1:7860 in your browser.
Paste the stream URL and press Connect (type 0 to use the laptop webcam).
Choose the source and target languages.
Point the camera at some text and press Freeze & Translate.

The first run downloads the models (NLLB is about 2.4 GB), so startup takes a few minutes. Wait for Ready. in the terminal.

# Adding a language

Add one line to the LANGUAGES dictionary at the top of translator_core.py:

python
"Turkish": dict(nllb="tur_Latn", tts="tr", ocr="latin_PP-OCRv5_mobile_rec"),
nllb: the language code from the NLLB-200 language list
tts: the gTTS language code
ocr: the PaddleOCR recognition model used when this is the source language
rtl=True: add this for right-to-left languages
