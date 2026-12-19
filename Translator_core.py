"""
Core pipeline, taken from OCR_Translator.ipynb and wrapped into one class:

    frame -> CRAFT (find text) -> PaddleOCR (read text) -> NLLB (translate)
          -> overlay translated text on the frame -> optional TTS (gTTS)
"""
import os
import tempfile
import threading
import uuid
from functools import lru_cache

import arabic_reshaper
import cv2
import numpy as np
from bidi.algorithm import get_display
from PIL import Image, ImageDraw, ImageFont

# ---------------------------------------------------------------------------
# Languages shown in the dropdowns.
#   nllb : NLLB-200 language code (used for translation)
#   tts  : gTTS language code (used for speech)
#   ocr  : PaddleOCR recognition model used when this is the *source* language
#   rtl  : right-to-left script (needs reshaping before drawing)
# To add a language, add one line here. Check the PaddleOCR model name in the
# PaddleOCR docs if you add a script that is not Latin/Arabic.
# ---------------------------------------------------------------------------
LANGUAGES = {
    "English": dict(nllb="eng_Latn", tts="en", ocr="en_PP-OCRv5_mobile_rec"),
    "Arabic":  dict(nllb="arb_Arab", tts="ar", ocr="arabic_PP-OCRv5_mobile_rec", rtl=True),
    "French":  dict(nllb="fra_Latn", tts="fr", ocr="latin_PP-OCRv5_mobile_rec"),
    "Spanish": dict(nllb="spa_Latn", tts="es", ocr="latin_PP-OCRv5_mobile_rec"),
    "German":  dict(nllb="deu_Latn", tts="de", ocr="latin_PP-OCRv5_mobile_rec"),
    "Italian": dict(nllb="ita_Latn", tts="it", ocr="latin_PP-OCRv5_mobile_rec"),
}

# Any font that contains Arabic glyphs. Set FONT_PATH to use your own.
FONT_CANDIDATES = [
    "C:/Windows/Fonts/arial.ttf",
    "C:/Windows/Fonts/tahoma.ttf",
    "/Library/Fonts/Arial Unicode.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
]


@lru_cache(maxsize=64)
def load_font(size):
    env = os.environ.get("FONT_PATH")
    for path in ([env] if env else []) + FONT_CANDIDATES:
        if path and os.path.exists(path):
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def shape_text(text, rtl):
    """Join Arabic letters and fix the direction so PIL draws it correctly."""
    if rtl:
        return get_display(arabic_reshaper.reshape(text))
    return text


# ---------------------------------------------------------------------------
# Cropping 
# ---------------------------------------------------------------------------
def order_points(pts):
    pts = np.array(pts, dtype="float32")
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1)
    return np.array([
        pts[np.argmin(s)],     # top-left
        pts[np.argmin(diff)],  # top-right
        pts[np.argmax(s)],     # bottom-right
        pts[np.argmax(diff)],  # bottom-left
    ], dtype="float32")


def crop_text_region(image, box):
    pts = order_points(box)
    tl, tr, br, bl = pts
    width = int(max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl)))
    height = int(max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl)))
    if width < 2 or height < 2:
        return None
    dst = np.array([[0, 0], [width - 1, 0],
                    [width - 1, height - 1], [0, height - 1]], dtype="float32")
    matrix = cv2.getPerspectiveTransform(pts, dst)
    return cv2.warpPerspective(image, matrix, (width, height))


# ---------------------------------------------------------------------------
# Overlay: paint over the original text and write the translation on top
# ---------------------------------------------------------------------------
def overlay_translations(frame_bgr, items, rtl):
    out = frame_bgr.copy()
    styles = []

    # 1) pick a background colour per box (median colour inside the box)
    for it in items:
        pts = np.array(it["box"], dtype=np.int32).reshape(-1, 2)
        mask = np.zeros(frame_bgr.shape[:2], np.uint8)
        cv2.fillPoly(mask, [pts], 255)
        pixels = frame_bgr[mask > 0]
        bg = np.median(pixels, axis=0) if len(pixels) else np.array([255, 255, 255])
        cv2.fillPoly(out, [pts], tuple(int(c) for c in bg))
        luminance = 0.114 * bg[0] + 0.587 * bg[1] + 0.299 * bg[2]
        styles.append((pts, (0, 0, 0) if luminance > 128 else (255, 255, 255)))

    # 2) draw the translated text with PIL (OpenCV can't draw Arabic)
    pil = Image.fromarray(cv2.cvtColor(out, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil)
    for it, (pts, color) in zip(items, styles):
        x, y, w, h = cv2.boundingRect(pts)
        text = shape_text(it["translation"], rtl)
        size = max(10, int(h * 0.8))
        font = load_font(size)
        while size > 8 and draw.textlength(text, font=font) > w:
            size -= 1
            font = load_font(size)
        tw = draw.textlength(text, font=font)
        # color is pure black or pure white, so BGR/RGB order doesn't matter
        draw.text((x + (w - tw) / 2, y + h / 2), text, font=font,
                  fill=color, anchor="lm")
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


# ---------------------------------------------------------------------------
# The pipeline
# ---------------------------------------------------------------------------
class TranslatorPipeline:
    def __init__(self, max_side=1280):
        self.max_side = max_side
        self.lock = threading.Lock()   # one frame at a time through the models
        self._recognizers = {}
        self._cache = {}               # (text, src, tgt) -> translation
        self._load_models()

    def _load_models(self):
        # torch must be imported before paddle (avoids DLL clashes on Windows)
        import torch
        import paddle
        from craft_text_detector import Craft
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        self.torch, self.paddle = torch, paddle
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print("Device:", self.device)

        print("Loading CRAFT ...")
        # CRAFT's official weights use an old file format that PyTorch >= 2.6
        # refuses by default. Allow it only while CRAFT loads its own weights.
        os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
        try:
            self.craft = Craft(output_dir=None, crop_type="poly",
                               cuda=torch.cuda.is_available())
        finally:
            os.environ.pop("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", None)

        print("Loading NLLB ...")
        name = "facebook/nllb-200-distilled-600M"
        self.tokenizer = AutoTokenizer.from_pretrained(name)
        self.mt = AutoModelForSeq2SeqLM.from_pretrained(name).to(self.device).eval()
        if self.device == "cuda":
            self.mt = self.mt.half()

        print("Loading PaddleOCR (English) ...")
        self.get_recognizer("English")
        print("Ready.")

    def get_recognizer(self, language):
        from paddleocr import TextRecognition
        model_name = LANGUAGES[language]["ocr"]
        if model_name not in self._recognizers:
            self._recognizers[model_name] = TextRecognition(
                model_name=model_name,
                device="gpu:0" if self.paddle.is_compiled_with_cuda() else "cpu",
            )
        return self._recognizers[model_name]

    # -- stage 1+2: detect and read ----------------------------------------
    def read_text(self, frame_bgr, src_language, min_conf):
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        boxes = self.craft.detect_text(rgb)["boxes"]
        recognizer = self.get_recognizer(src_language)

        items = []
        for box in boxes:
            if box is None:
                continue
            crop = crop_text_region(frame_bgr, box)
            if crop is None:
                continue
            result = recognizer.predict(input=crop, batch_size=1)[0].json
            result = result.get("res", result)
            text = (result.get("rec_text") or "").strip()
            score = float(result.get("rec_score", 0.0))
            if text and score >= min_conf:
                items.append({"box": np.array(box), "text": text, "score": score})

        # reading order: top to bottom, then left to right
        items.sort(key=lambda it: (it["box"][:, 1].min(), it["box"][:, 0].min()))
        return items

    # -- stage 3: translate (batched + cached) ------------------------------
    def translate(self, texts, src_language, tgt_language):
        if src_language == tgt_language:
            return list(texts)
        src = LANGUAGES[src_language]["nllb"]
        tgt = LANGUAGES[tgt_language]["nllb"]

        todo = [t for t in dict.fromkeys(texts) if (t, src, tgt) not in self._cache]
        if todo:
            self.tokenizer.src_lang = src
            inputs = self.tokenizer(todo, return_tensors="pt", padding=True,
                                    truncation=True, max_length=256).to(self.device)
            with self.torch.no_grad():
                out = self.mt.generate(
                    **inputs,
                    forced_bos_token_id=self.tokenizer.convert_tokens_to_ids(tgt),
                    max_length=256,
                    num_beams=4,
                )
            decoded = self.tokenizer.batch_decode(out, skip_special_tokens=True)
            for text, translated in zip(todo, decoded):
                self._cache[(text, src, tgt)] = translated
        return [self._cache[(t, src, tgt)] for t in texts]

    # -- full pipeline on one frame -----------------------------------------
    def process(self, frame_bgr, src_language, tgt_language, min_conf=0.5):
        with self.lock:
            h, w = frame_bgr.shape[:2]
            scale = min(self.max_side / max(h, w), 1.0)
            if scale < 1.0:
                frame_bgr = cv2.resize(frame_bgr, None, fx=scale, fy=scale,
                                       interpolation=cv2.INTER_AREA)

            items = self.read_text(frame_bgr, src_language, min_conf)
            translations = self.translate([it["text"] for it in items],
                                          src_language, tgt_language)
            for it, tr in zip(items, translations):
                it["translation"] = tr

            rtl = LANGUAGES[tgt_language].get("rtl", False)
            annotated = overlay_translations(frame_bgr, items, rtl)
        return cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), items

    # -- text to speech ------------------------------------------------------
    @staticmethod
    def speak(text, language):
        text = text.strip()[:500]
        if not text:
            return None
        try:
            from gtts import gTTS  # needs internet
            path = os.path.join(tempfile.gettempdir(), f"tts_{uuid.uuid4().hex}.mp3")
            gTTS(text=text, lang=LANGUAGES[language]["tts"]).save(path)
            return path
        except Exception as exc:
            print("TTS failed:", exc)
            return None