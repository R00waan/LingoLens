# LingoLens: Live Camera Translator

LingoLens is a camera-based translation application that detects text in real-time camera feeds, recognizes it, and translates it into a selected language. The translated text is displayed directly on the captured image, replacing the original text. It also supports reading translations aloud.

The application uses a phone as a camera through an IP Webcam app, while the laptop handles text detection, recognition, translation, and the web interface. A laptop webcam can also be used for testing.

```text
Phone (IP Webcam) ──Wi-Fi──▶ Laptop (Python) ──▶ OCR + Translation ──▶ Web Interface
```

## Features

- **Camera connection:** Use an Android phone through an IP camera stream or the laptop's built-in webcam.
- **Live camera view:** Display the camera feed directly in the browser.
- **Freeze & Translate:** Capture a frame and process its text on demand.
- **Translation overlay:** Replace the detected text with its translation on the image, including support for Arabic right-to-left text.
- **Multiple languages:** Select the source and target languages (English, Arabic, French, Spanish, German, and Italian).
- **Text-to-speech:** Listen to the translated text.
- **Translation history:** Keep a record of the original text, translation, timestamp, and OCR confidence.
- **Confidence filter:** Filter out OCR results below a selected confidence level.

## How It Works

The application follows these steps:

| Step | Description | Technology |
|---|---|---|
| 1. Capture | Get the latest frame from the camera stream. | OpenCV |
| 2. Text Detection | Locate text regions in the image. | CRAFT |
| 3. Text Recognition | Crop the detected regions and recognize their content. | PaddleOCR |
| 4. Translation | Translate the recognized text into the selected language. | NLLB-200 |
| 5. Overlay | Remove the original text and draw the translation on the image. | Pillow, arabic-reshaper, python-bidi |
| 6. Speech | Convert the translated text into audio. | gTTS |
| 7. Display | Show the processed image and results in the browser. | Gradio |

## Project Structure

```text
LingoLens/
│
├── App.py               # Gradio web interface
├── Translator_core.py   # OCR, translation, overlay and TTS
├── Camera.py            # Camera stream handling
├── requirements.txt     # Project dependencies
└── README.md
```

## Requirements

- Python 3.10–3.12
- Git
- Android phone with the IP Webcam app, or a laptop webcam.
- Internet connection for downloading models and using text-to-speech.
- Approximately 4 GB of free disk space for the models.

## Setup

**1. Clone the repository and navigate to the project directory.**

```bash
git clone <[https://github.com/R00waan/LingoLens]>
cd LingoLens
```

**2. Create and activate a virtual environment.**

Windows:

```bash
python -m venv venv
venv\Scripts\activate
```

Linux / macOS:

```bash
python -m venv venv
source venv/bin/activate
```

**3. Install PaddlePaddle (CPU version).**

```bash
python -m pip install --upgrade pip

python -m pip install paddlepaddle==3.2.1 -i https://www.paddlepaddle.org.cn/packages/stable/cpu/
```

**4. Install the remaining dependencies.**

```bash
pip install -r requirements.txt
```

## Usage

1. Open the IP Webcam app on your Android phone and select **Start Server**.
2. Make sure the phone and laptop are connected to the same Wi-Fi network.
3. Copy the camera stream address displayed by the app. It usually looks like this:

   ```text
   http://192.168.1.23:8080
   ```

   Add `/video` to get the stream URL:

   ```text
   http://192.168.1.23:8080/video
   ```

4. Start the application:

   ```bash
   python app.py
   ```

5. Open the web interface in your browser:

   ```text
   http://127.0.0.1:7860
   ```

6. Enter the camera stream URL and click **Connect**. Enter `0` to use the laptop webcam instead.
7. Select the source and target languages.
8. Point the camera at the text you want to translate and click **Freeze & Translate**.

**Note:** On the first run, the required AI models are downloaded automatically. The NLLB-200 distilled 600M model requires a relatively large download (approximately 2.4 GB), so the initial startup may take a few minutes. Wait until the terminal displays `Ready.`.

## Adding a Language

Additional languages can be configured by adding an entry to the `LANGUAGES` dictionary in `translator_core.py`.

For example, to add Turkish:

```python
"Turkish": dict(
    nllb="tur_Latn",
    tts="tr",
    ocr="latin_PP-OCRv5_mobile_rec"
),
```

Each entry contains three main settings:

- **nllb:** The language code used by the NLLB-200 translation model. You can find the available codes in the [NLLB-200 language list](https://github.com/facebookresearch/flores/blob/main/flores200/README.md#languages-in-flores-200).
- **tts:** The language code used by Google Text-to-Speech.
- **ocr:** The PaddleOCR recognition model used for the selected source language.

For right-to-left languages, set `rtl=True` in the language configuration.
