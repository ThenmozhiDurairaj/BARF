# BARF - Blind Assistive Recognition Frame

A wearable assistive device built using Raspberry Pi and Pi Camera to help visually impaired people understand their surroundings. The device listens to voice commands and speaks back the results using a speaker.

---

## What it can do

Say **"Jarvis"** followed by what you want:

- **"Jarvis object"** - tells you what objects are in front of you
- **"Jarvis text"** - reads out any text it sees
- **"Jarvis currency"** - tells you the currency and how much it is
- **"Jarvis braille"** - reads braille and speaks it out

Currencies it can identify: INR, USD, EUR, GBP, CAD, THB

---

## Hardware I used

- Raspberry Pi 5
- Raspberry Pi Camera Module
- USB microphone
- USB Speaker
- Power bank
- A wearable frame to hold everything

---

## How it works

1. You speak a command into the USB mic
2. The Pi camera takes a photo
3. Depending on what you said, it runs one of these:
   - Google Cloud Vision API for object and text detection
   - A custom MobileNetV3 model for currency detection
   - A custom computer vision pipeline for braille (no API needed)
4. The result is spoken back to you using Festival TTS

---

## Download the models

The trained model files are too large for GitHub so I uploaded them to Hugging Face.

Download here: https://huggingface.co/sha-20/Currency-detection/tree/main

After downloading put all the `.pth` and `.json` files inside the `models/` folder.

---

## How to set it up

**1. Clone this repo**
```bash
git clone https://github.com/your-username/BARF-assistive-frame.git
cd BARF-assistive-frame
```

**2. Install system packages** (on Raspberry Pi)
```bash
sudo apt-get update
sudo apt-get install -y festival python3-picamera2 portaudio19-dev
```

**3. Install Python packages**
```bash
pip install -r requirements.txt
```

**4. Set up Google Cloud Vision**

- Go to Google Cloud Console
- Enable the Cloud Vision API
- Create a service account and download the JSON key
- Save it as `credentials/google_cloud_credentials.json`

**5. Download the models from Hugging Face** (link above) and put them in `models/`

**6. Run it**
```bash
python main.py
```

---

## Project files

```
BARF-assistive-frame/
├── main.py
├── requirements.txt
├── models/
│   ├── currency_classifier_mobilenet_v3.pth
│   ├── Indian_mobilenet_v3.pth
│   ├── CAD_mobilenet_v3.pth
│   ├── USD_mobilenet_v3.pth
│   ├── euro_mobilenet_v3.pth
│   ├── Pound_mobilenet_v3.pth
│   ├── thai_mobilenet_v3.pth
│   └── *_class_names.json files
└── credentials/
    └── google_cloud_credentials.json  (not uploaded - private)
```

---

## Things I built myself

The braille detection part has no external API. I wrote the full pipeline from scratch:
- detects the dots using image processing
- figures out which braille cell each dot belongs to
- maps the pattern to a letter or number
- handles capital letters and number mode too

The currency detection is also trained by me using MobileNetV3. It first identifies which country the currency is from and then identifies the denomination.

---

## Common issues

**Mic not detected** - run this to find your mic name and update it in main.py:
```bash
python -c "import speech_recognition as sr; print(sr.Microphone.list_microphone_names())"
```

**Camera not working** - run `libcamera-hello` to check if Pi can see the camera

**No sound** - make sure festival is installed: `sudo apt-get install festival`

---

## Requirements

- Python 3.8+
- PyTorch (CPU)
- Google Cloud Vision API key
- Raspberry Pi OS

Full list in `requirements.txt`

---

## License

MIT
