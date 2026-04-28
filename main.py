import os
import io
import re
import time
import cv2
import torch
import json
import speech_recognition as sr
import subprocess
import numpy as np
import warnings

from PIL import Image
from picamera2 import Picamera2
from google.cloud import vision
from scipy import ndimage
from scipy.ndimage import gaussian_filter
import torchvision.transforms as transforms
import torchvision.models as models

warnings.filterwarnings("ignore")

# ══════════════════════════════════════════════════════════════
# GOOGLE CLOUD + CAMERA SETUP
# Update the path below to point to your Google Cloud credentials JSON
# ══════════════════════════════════════════════════════════════
os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = os.getenv(
    "GOOGLE_APPLICATION_CREDENTIALS",
    "credentials/google_cloud_credentials.json"
)

picam2 = Picamera2()

IMAGE_DIR = os.getenv("IMAGE_DIR", "captured_images")
os.makedirs(IMAGE_DIR, exist_ok=True)

# ══════════════════════════════════════════════════════════════
# MODEL PATHS — update these to match your local paths
# ══════════════════════════════════════════════════════════════
MODEL_DIR = os.getenv("MODEL_DIR", "models")

CURRENCY_CLASSIFIER_PATH = os.path.join(MODEL_DIR, "currency_classifier_mobilenet_v3.pth")
CURRENCY_LABELS_PATH      = os.path.join(MODEL_DIR, "all_currency_class_names.json")

DENOM_MODEL_PATHS = {
    'INR':  os.path.join(MODEL_DIR, "Indian_mobilenet_v3.pth"),
    'CAD':  os.path.join(MODEL_DIR, "CAD_mobilenet_v3.pth"),
    'USD':  os.path.join(MODEL_DIR, "USD_mobilenet_v3.pth"),
    'Euro': os.path.join(MODEL_DIR, "euro_mobilenet_v3.pth"),
    'GBP':  os.path.join(MODEL_DIR, "Pound_mobilenet_v3.pth"),
    'Thai': os.path.join(MODEL_DIR, "thai_mobilenet_v3.pth"),
}

DENOM_LABEL_PATHS = {
    'INR':  os.path.join(MODEL_DIR, "Indian_class_names.json"),
    'CAD':  os.path.join(MODEL_DIR, "CAD_class_names.json"),
    'USD':  os.path.join(MODEL_DIR, "USD_class_names.json"),
    'Euro': os.path.join(MODEL_DIR, "euro_class_names.json"),
    'GBP':  os.path.join(MODEL_DIR, "Pound_class_names.json"),
    'Thai': os.path.join(MODEL_DIR, "thai_class_names.json"),
}

# ══════════════════════════════════════════════════════════════
# MICROPHONE SETUP
# ══════════════════════════════════════════════════════════════
r = sr.Recognizer()

mic_name = "USB PnP Sound Device"
device_id = None
mic_list = sr.Microphone.list_microphone_names()

for i, microphone_name in enumerate(mic_list):
    if mic_name in microphone_name:
        device_id = i
        break

if device_id is None:
    print("Microphone not found! Using the default device.")

# ══════════════════════════════════════════════════════════════
# VOICE I/O
# ══════════════════════════════════════════════════════════════
def google_text_speech(text):
    festival_process = subprocess.Popen(['festival', '--tts'], stdin=subprocess.PIPE)
    festival_process.communicate(input=text.encode())

def capture_image():
    image_path = os.path.join(IMAGE_DIR, "captured_image.jpg")
    picam2.start()
    time.sleep(10)
    picam2.capture_file(image_path)
    picam2.stop()
    print(f"Image captured and saved to {image_path}")
    google_text_speech("Image captured")
    return image_path

def voice_input():
    with sr.Microphone(device_index=device_id, sample_rate=48000, chunk_size=2048) as source:
        print(f"Using microphone: {mic_list[device_id] if device_id is not None else 'Default Device'}")
        r.adjust_for_ambient_noise(source, duration=2)
        print("Say Something...")
        google_text_speech("Say Something")

        try:
            print("Listening...")
            audio = r.listen(source, timeout=10, phrase_time_limit=5)
            print("Audio captured! Processing...")
            google_text_speech("Audio captured")
            google_text_speech("Audio Processing")

            text = r.recognize_google(audio).lower()
            print(f"Audio Input: {text}")
            google_text_speech(f"the Captured Audio: {text}")
            return text

        except sr.UnknownValueError:
            print("Could not understand audio.")
            google_text_speech("Could not understand. Please repeat.")
            return None
        except sr.RequestError:
            print("Speech recognition service unavailable.")
            return None

# ══════════════════════════════════════════════════════════════
# OBJECT DETECTION (Google Vision)
# ══════════════════════════════════════════════════════════════
def detect_objects(image_path, confidence_threshold=0.0):
    client = vision.ImageAnnotatorClient()
    with io.open(image_path, 'rb') as image_file:
        content = image_file.read()
    image = vision.Image(content=content)
    response = client.object_localization(image=image)
    objects = response.localized_object_annotations

    unique_objects = {}
    for obj in objects:
        if obj.score >= confidence_threshold:
            if obj.name not in unique_objects or obj.score > unique_objects[obj.name]:
                unique_objects[obj.name] = obj.score

    if unique_objects:
        result_text = f"Number of objects detected: {len(unique_objects)}. "
        for obj_name in unique_objects:
            result_text += f"{obj_name} detected. "
        print(result_text)
        google_text_speech(result_text)
    else:
        print("No objects detected.")
        google_text_speech("No objects detected.")

# ══════════════════════════════════════════════════════════════
# TEXT DETECTION (Google Vision)
# ══════════════════════════════════════════════════════════════
def detect_text(image_path):
    client = vision.ImageAnnotatorClient()
    with io.open(image_path, 'rb') as image_file:
        content = image_file.read()
    image = vision.Image(content=content)
    response = client.text_detection(image=image)
    texts = response.text_annotations

    if texts:
        detected_text = texts[0].description
        print(f"\nDetected Text: {detected_text}")
        google_text_speech(detected_text)
    else:
        print("No text detected.")
        google_text_speech("No text detected.")

# ══════════════════════════════════════════════════════════════
# CURRENCY DETECTION (PyTorch Models)
# ══════════════════════════════════════════════════════════════
def load_model(model_path):
    device = torch.device("cpu")
    with torch.serialization.safe_globals([models.MobileNetV3]):
        model = torch.load(model_path, map_location=device, weights_only=False)
    model.eval()
    return model

def load_labels(json_file):
    with open(json_file, 'r') as f:
        return json.load(f)

def preprocess_image(image_path):
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])
    image = Image.open(image_path).convert('RGB')
    return transform(image).unsqueeze(0)

def predict_currency(model, image, currency_label_map):
    with torch.no_grad():
        output = model(image)
        _, predicted = torch.max(output, 1)
    pred_idx = predicted.item()
    if isinstance(currency_label_map, list):
        return currency_label_map[pred_idx] if pred_idx < len(currency_label_map) else "Unknown Currency"
    return currency_label_map.get(str(pred_idx), "Unknown Currency")

def predict_denomination(model, image, denom_label_map):
    with torch.no_grad():
        output = model(image)
        _, predicted = torch.max(output, 1)
    pred_idx = predicted.item()
    return denom_label_map[pred_idx] if pred_idx < len(denom_label_map) else "Unknown Denomination"

def normalize_currency_label(predicted_currency, available_keys):
    predicted_currency = re.sub(r'^\d+\s*', '', predicted_currency).strip()
    for key in available_keys:
        if key.lower() in predicted_currency.lower():
            return key
    return predicted_currency

def detect_currency_and_denomination(currency_classifier, denomination_models, currency_label_map, denomination_label_files, image_path):
    image = preprocess_image(image_path)
    currency = predict_currency(currency_classifier, image, currency_label_map)
    currency_key = normalize_currency_label(currency, denomination_models.keys())

    if currency_key not in denomination_models:
        print(f"No denomination model available for currency: {currency_key}")
        google_text_speech(f"No denomination model available for currency: {currency}")
        return

    denom_model = denomination_models[currency_key]
    denom_label_map = load_labels(denomination_label_files[currency_key])
    denomination = predict_denomination(denom_model, image, denom_label_map)

    result_text = f"Detected Currency: {currency}, Denomination: {denomination}."
    print(result_text)
    google_text_speech(result_text)

# ══════════════════════════════════════════════════════════════
# BRAILLE DETECTION — mapping table + utilities
# ══════════════════════════════════════════════════════════════
BRAILLE_TO_ENGLISH = {
    "1": "a", "12": "b", "14": "c", "145": "d", "15": "e", "124": "f", "1245": "g",
    "125": "h", "24": "i", "245": "j", "13": "k", "123": "l", "134": "m", "1345": "n",
    "135": "o", "1234": "p", "12345": "q", "1235": "r", "234": "s", "2345": "t",
    "136": "u", "1236": "v", "2456": "w", "1346": "x", "13456": "y", "1356": "z",
    "2": ",", "25": ":", "23": ";", "235": "!", "236": "?",
    "2356": "\"", "36": "-", "256": ")", "126": "(", "16": "@",
    "156": ".", "34": "/",
}

NUMBER_MAP = {
    "1": "1", "12": "2", "14": "3", "145": "4", "15": "5",
    "124": "6", "1245": "7", "125": "8", "24": "9", "245": "0",
}

STOP_WORDS = {
    "a","an","the","is","in","on","at","to","of","and","or","but","for",
    "it","its","be","as","by","if","do","so","up","my","he","she","we",
    "no","not","yet","nor","via","per","re","ex","vs","etc",
}

def _auto_threshold(gray):
    blurred = gaussian_filter(gray.astype(float), sigma=2)
    mn, mx = blurred.min(), blurred.max()
    if mx - mn < 10:
        return 0.15
    norm = (blurred - mn) / (mx - mn)
    lo = np.percentile(norm, 10)
    hi = np.percentile(norm, 90)
    return max(0.10, min(0.35, (hi - lo) * 0.25))

def _detect_dots(gray, polarity="auto"):
    blurred = gaussian_filter(gray.astype(float), sigma=1.5)
    mn, mx = blurred.min(), blurred.max()
    norm = (blurred - mn) / (mx - mn + 1e-6)
    median_val = np.median(norm)

    if polarity == "auto":
        is_dark_bg = median_val > 0.5
    else:
        is_dark_bg = polarity == "dark"

    if is_dark_bg:
        binary = (norm > (median_val + 0.15)).astype(np.uint8)
    else:
        binary = (norm < (median_val - 0.15)).astype(np.uint8)

    labeled, n = ndimage.label(binary)
    dots = []
    for i in range(1, n + 1):
        region = np.where(labeled == i)
        area = len(region[0])
        if area < 5:
            continue
        cy = float(np.mean(region[0]))
        cx = float(np.mean(region[1]))
        dots.append((cx, cy, area))
    return dots

def _cluster(vals, gap_factor=0.5):
    if not vals:
        return []
    vals = sorted(vals)
    diffs = [vals[i+1] - vals[i] for i in range(len(vals)-1)]
    median_diff = np.median(diffs) if diffs else 1
    threshold = median_diff * gap_factor
    clusters = [[vals[0]]]
    for v in vals[1:]:
        if v - clusters[-1][-1] < threshold:
            clusters[-1].append(v)
        else:
            clusters.append([v])
    return [float(np.mean(c)) for c in clusters]

def _split_gaps(centers):
    if len(centers) < 2:
        return (centers[0] if centers else 0), 10, 1
    gaps = sorted([centers[i+1]-centers[i] for i in range(len(centers)-1)])
    median_g = np.median(gaps)
    small = [g for g in gaps if g <= median_g * 1.5]
    big   = [g for g in gaps if g >  median_g * 1.5]
    within = float(np.mean(small)) if small else median_g
    between = float(np.mean(big))  if big   else median_g * 2.5
    origin = centers[0] - within / 2
    return within, between, origin

def _fit_grid(centers, cell_size, dots_per_cell):
    if not centers or cell_size <= 0:
        return 0.0, cell_size * dots_per_cell, max(1, len(centers) // dots_per_cell)
    pitch = cell_size * dots_per_cell
    n = max(1, round((centers[-1] - centers[0]) / pitch) + 1)
    origin = centers[0]
    return origin, pitch, n

def _get_dot_pattern(crop, rel_coords, wx, threshold_val):
    h, w = crop.shape
    radius = max(4, int(wx * 0.30))
    bg = np.median(crop)
    is_dark_bg = bg < 127
    active = []
    for dot_id, (rx, ry) in rel_coords.items():
        y0, y1 = max(0, int(ry-radius)), min(h, int(ry+radius+1))
        x0, x1 = max(0, int(rx-radius)), min(w, int(rx+radius+1))
        patch = crop[y0:y1, x0:x1]
        if patch.size == 0:
            continue
        diff = (np.mean(patch)-bg) if is_dark_bg else (bg-np.mean(patch))
        if diff > threshold_val:
            active.append(str(dot_id))
    return "".join(sorted(active))

def _fix_word_breaks(text):
    prev = None
    while prev != text:
        prev = text
        tokens = text.split(" ")
        merged = []
        for tok in tokens:
            if (merged and 1 <= len(tok) <= 3 and tok.isalpha()
                    and tok.lower() not in STOP_WORDS and merged[-1][-1:].isalpha()):
                merged[-1] += tok
            else:
                merged.append(tok)
        text = " ".join(merged)
        text = re.sub(r'(?<=[A-Za-z]) ([A-Za-z]{1,2})([,\.!\?;:])',
                      lambda m: m.group(1)+m.group(2), text)
    return text

def _fix_number_mode_tail(text):
    letter_to_digit = {'a':'1','b':'2','c':'3','d':'4','e':'5',
                       'f':'6','g':'7','h':'8','i':'9','j':'0'}
    def _fix(m):
        mapped = letter_to_digit.get(m.group(3).lower())
        return m.group(1)+mapped if mapped else m.group(0)
    return re.sub(r'(\d+)( )([a-j])(?=[\s,\.\-]|$)', _fix, text)

def _fix_line_joins(raw_lines):
    result = ""
    for line in raw_lines:
        line = line.strip()
        if not line:
            continue
        if not result:
            result = line
        elif result.endswith("-"):
            result = result[:-1] + line
        elif result[-1].isalpha() and line[0].islower():
            result += line
        else:
            result += " " + line
    return result

def detect_braille(image_path):
    """
    Full Braille OCR pipeline.
    Returns the translated English string, or None if no dots found.
    Speaks the result via festival TTS.
    """
    try:
        img_pil = Image.open(image_path).convert("L")
        gray    = np.array(img_pil)

        contrast_threshold = _auto_threshold(gray)
        threshold_val      = contrast_threshold * 255

        dots = _detect_dots(gray, polarity="auto")
        if not dots:
            msg = "No Braille dots detected in the image."
            print(msg)
            google_text_speech(msg)
            return None

        x_centers = _cluster([d[0] for d in dots])
        y_centers = _cluster([d[1] for d in dots])
        wx, bx, _ = _split_gaps(x_centers)
        wy, by, _ = _split_gaps(y_centers)
        ax, px, n_cols = _fit_grid(x_centers, wx, 2)
        ay, py, n_rows = _fit_grid(y_centers, wy, 3)
        pad_x = (px - wx) / 2.0
        pad_y = (py - 2*wy) / 2.0

        raw_lines = []
        for row in range(n_rows):
            line_str    = ""
            is_num_mode = False
            is_cap_mode = False

            for col in range(n_cols):
                x0 = ax + col*px - pad_x
                y0 = ay + row*py - pad_y
                crop = gray[int(max(0,y0)):int(y0+py), int(max(0,x0)):int(x0+px)]
                if crop.size == 0:
                    continue

                rel = {
                    1: (pad_x,      pad_y),
                    2: (pad_x,      pad_y + wy),
                    3: (pad_x,      pad_y + 2*wy),
                    4: (pad_x + wx, pad_y),
                    5: (pad_x + wx, pad_y + wy),
                    6: (pad_x + wx, pad_y + 2*wy),
                }
                pattern = _get_dot_pattern(crop, rel, wx, threshold_val)

                if not pattern:
                    line_str += " "
                    is_num_mode = False
                    continue

                if pattern == "3456":
                    is_num_mode = True
                    continue
                if pattern == "6":
                    is_cap_mode = True
                    continue

                if is_num_mode:
                    if pattern in NUMBER_MAP:
                        char = NUMBER_MAP[pattern]
                    else:
                        is_num_mode = False
                        char = BRAILLE_TO_ENGLISH.get(pattern, "")
                else:
                    char = BRAILLE_TO_ENGLISH.get(pattern, "")

                if is_cap_mode and char.isalpha():
                    char = char.upper()
                    is_cap_mode = False

                line_str += char
            raw_lines.append(line_str.strip())

        full_text = _fix_line_joins(raw_lines)
        full_text = _fix_number_mode_tail(full_text)
        full_text = _fix_word_breaks(full_text)
        full_text = re.sub(r' {2,}', ' ', full_text).strip()

        if full_text:
            print(f"\nBraille Translated: {full_text}")
            google_text_speech(full_text)
        else:
            msg = "Braille detected but could not translate any characters."
            print(msg)
            google_text_speech(msg)

        return full_text

    except Exception as e:
        msg = f"Braille detection failed: {e}"
        print(msg)
        google_text_speech("Braille detection encountered an error.")
        return None

# ══════════════════════════════════════════════════════════════
# MAIN LOOP
# ══════════════════════════════════════════════════════════════
if __name__ == "__main__":
    currency_classifier = load_model(CURRENCY_CLASSIFIER_PATH)
    currency_label_map  = load_labels(CURRENCY_LABELS_PATH)

    denomination_models = {k: load_model(v) for k, v in DENOM_MODEL_PATHS.items()}

    while True:
        command = voice_input()
        if command and "jarvis" in command:
            image_path = capture_image()

            if "object" in command:
                detect_objects(image_path)

            elif "text" in command:
                detect_text(image_path)

            elif "currency" in command:
                detect_currency_and_denomination(
                    currency_classifier,
                    denomination_models,
                    currency_label_map,
                    DENOM_LABEL_PATHS,
                    image_path
                )

            elif "braille" in command:
                detect_braille(image_path)

            else:
                google_text_speech(
                    "Please say jarvis followed by object, text, currency, or braille."
                )
