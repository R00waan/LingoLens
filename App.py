"""
Run with: python app.py
Then open: http://127.0.0.1:7860
"""

import time

import cv2
import gradio as gr

from Camera import CameraStream
from Translator_core import LANGUAGES, TranslatorPipeline


# Initialize camera and translation pipeline
cam = CameraStream()
pipeline = TranslatorPipeline()

HISTORY_HEADERS = [
    "Time",
    "Direction",
    "Original",
    "Translation",
    "Confidence"
]


# =========================
# DEEP VIOLET THEME
# =========================

purple_theme = gr.themes.Soft(
    primary_hue=gr.themes.colors.violet,
    secondary_hue=gr.themes.colors.purple,
    neutral_hue=gr.themes.colors.slate
)


# =========================
# APPLICATION FUNCTIONS
# =========================

def connect(url):
    if cam.start(url):
        return "Connected. The live view should appear in a moment."

    return (
        "Could not open the stream. Check the URL, "
        "that the phone and laptop are on the same Wi-Fi, "
        "and that the camera app is running."
    )


def live_frame():
    frame = cam.read()

    if frame is None:
        return gr.update()

    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


def freeze_and_translate(src, tgt, min_conf, read_aloud, history):

    frame = cam.read()

    if frame is None:
        raise gr.Error("No camera frame yet. Press Connect first.")

    annotated, items = pipeline.process(
        frame, src, tgt, min_conf
    )

    if not items:
        gr.Info(
            "No text found. Try moving closer or lowering the confidence."
        )
        return annotated, history, history, None

    stamp = time.strftime("%H:%M:%S")

    new_rows = [
        [
            stamp,
            f"{src} → {tgt}",
            it["text"],
            it["translation"],
            f"{it['score']:.2f}"
        ]
        for it in items
    ]

    history = new_rows + history

    audio = None

    if read_aloud:
        audio = pipeline.speak(
            " . ".join(it["translation"] for it in items),
            tgt
        )

    return annotated, history, history, audio


def clear_history():
    return [], []


# =========================
# GRADIO INTERFACE
# =========================

with gr.Blocks(
    title="LingoLens - Live Camera Translator",
    theme=purple_theme
) as demo:

    gr.Markdown(
        """
        # 📷 LingoLens
        ### Live Camera Translator

        Point your phone camera at any text,
        freeze the frame, and translate it instantly.
        """
    )

    # Camera connection
    with gr.Row():

        url = gr.Textbox(
            label="Camera URL (IP Webcam app) or 0 for laptop webcam",
            value="http://192.168.1.10:8080/video",
            scale=4
        )

        connect_btn = gr.Button(
            "Connect",
            variant="primary",
            scale=1
        )

    status = gr.Markdown()

    # Translation settings
    gr.Markdown("### Translation Settings")

    with gr.Row():

        src = gr.Dropdown(
            list(LANGUAGES),
            value="English",
            label="Text in the camera is"
        )

        tgt = gr.Dropdown(
            list(LANGUAGES),
            value="Arabic",
            label="Translate to"
        )

        min_conf = gr.Slider(
            0.0,
            1.0,
            value=0.5,
            step=0.05,
            label="Min OCR confidence"
        )

        read_aloud = gr.Checkbox(
            value=True,
            label="Read translation aloud"
        )

    # Camera views
    gr.Markdown("### Live Camera & Translation")

    with gr.Row():

        live = gr.Image(
            label="Live View",
            interactive=False
        )

        result = gr.Image(
            label="Translated Frame",
            interactive=False
        )

    # Translation action
    freeze_btn = gr.Button(
        "❄ Freeze & Translate",
        variant="primary",
        size="lg"
    )

    audio = gr.Audio(
        label="Speech",
        autoplay=True,
        type="filepath"
    )

    # Translation history
    gr.Markdown("### Translation History")

    history_state = gr.State([])

    history_table = gr.Dataframe(
        headers=HISTORY_HEADERS,
        interactive=False,
        wrap=True
    )

    clear_btn = gr.Button(
        "Clear History",
        variant="secondary"
    )

    # =========================
    # EVENT HANDLERS
    # =========================

    connect_btn.click(
        connect,
        inputs=url,
        outputs=status
    )

    freeze_btn.click(
        freeze_and_translate,
        inputs=[
            src,
            tgt,
            min_conf,
            read_aloud,
            history_state
        ],
        outputs=[
            result,
            history_state,
            history_table,
            audio
        ]
    )

    clear_btn.click(
        clear_history,
        inputs=None,
        outputs=[
            history_state,
            history_table
        ]
    )

    # Refresh live camera view 5 times per second
    timer = gr.Timer(0.2)

    timer.tick(
        live_frame,
        inputs=None,
        outputs=live,
        show_progress="hidden"
    )


# =========================
# LAUNCH APPLICATION
# =========================

if __name__ == "__main__":
    demo.launch(share=True)
