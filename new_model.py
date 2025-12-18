import os
import re
import sys
import time
import tempfile
import unicodedata
import sounddevice as sd
import numpy as np
from scipy.io.wavfile import write as wav_write
import whisper
from gtts import gTTS
import pygame
import speech_recognition as sr

# Optional TTS/playsound libs (import guarded)
try:
    import pyttsx3
except Exception:
    pyttsx3 = None

try:
    from playsound import playsound
except Exception:
    playsound = None

# If you use official OpenAI python package, import correctly.
# This code uses the 'openai' package naming in the original (kept compatibility).
# Replace with your preferred client if different.
try:
    from openai import OpenAI
except Exception:
    # If OpenAI client not installed, set to None and OpenAI calls will be caught.
    OpenAI = None

# -------------------------
# Config
# -------------------------
WHISPER_MODEL = os.environ.get("WHISPER_MODEL", "tiny")  # tiny|small|base
SAMPLE_RATE = 16000
RECORD_SECONDS = 4
TAMIL_RE = re.compile(r"[\u0B80-\u0BFF]")

# -------------------------
# Setup OpenAI client (do NOT hardcode API keys in shared code)
# -------------------------
#OPENAI_API_KEY = os.getenv("OPENAI_API_KEY",)
#f not OPENAI_API_KEY:
#    print("Warning: OPENAI_API_KEY not found in environment. OpenAI fallback answers will fail if invoked.")
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY", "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"))

"""if OpenAI is not None and OPENAI_API_KEY:
    try:
        client = OpenAI(api_key=OPENAI_API_KEY)
    except Exception as e:
        print("OpenAI client init error:", e)
        client = None"""

# -------------------------
# Knowledge DB (exactly as provided)
# -------------------------
SOIL_MAP = {
    "red": {"en": ["Groundnut", "Millets", "Cotton", "Maize"], "ta": ["நிலக்கடலை", "சோளம்/வரகு", "பருத்தி", "சோளம்"]},
    "black": {"en": ["Cotton", "Paddy", "Pulses", "Turmeric"], "ta": ["பருத்தி", "நெல்", "பயறு வகைகள்", "மஞ்சள்"]},
    "sandy": {"en": ["Groundnut", "Coconut", "Banana", "Watermelon"], "ta": ["நிலக்கடலை", "தேங்காய்", "வாழை", "தர்பூசணி"]},
    "clay": {"en": ["Paddy", "Banana", "Sugarcane"], "ta": ["நெல்", "வாழை", "கரும்பு"]},
    "loamy": {"en": ["Tea", "Coffee", "Sugarcane", "Turmeric"], "ta": ["தேயிலை", "காப்பி", "கரும்பு", "மஞ்சள்"]},
}

PRACTICES = {
    "paddy": {
        "ta": {
            "seed_rate": "விதை வீதம்: 20-30kg/ha",
            "spacing": "இடைவெளி: 20x15cm",
            "irrigation": "பாசனம்: 2-5cm நீர் நிலை (தொடர்ச்சியே பராமரிக்கவும்).",
            "fertilizer": "உரம்: NPK 150:50:50 (உங்கள் மண்ணின் சோதனைப் படி திருத்தவும்).",
            "harvest": "அறுவடை: 120-150 நாட்கள்"
        },
        "en": {
            "seed_rate": "Seed rate: 20-30 kg/ha",
            "spacing": "Spacing: 20x15 cm",
            "irrigation": "Irrigation: Maintain 2-5 cm water level",
            "fertilizer": "Fertilizer: NPK 150:50:50 (adjust as per soil test)",
            "harvest": "Harvest: 120-150 days"
        }
    },
    "groundnut": {
        "ta": {
            "seed_rate": "விதை வீதம்: 100-120kg/ha",
            "spacing": "இடைவெளி: 30x10cm",
            "irrigation": "பாசனம்: 7-10 நாட்களுக்கு ஒருமுறை (pod formation காலத்தில்).",
            "fertilizer": "உரம்: ஜிப்சம் பயன் (pod formation-க்கு).",
            "harvest": "அருவடை: 100-120 நாட்கள்"
        },
        "en": {
            "seed_rate": "Seed rate: 100-120 kg/ha",
            "spacing": "Spacing: 30x10 cm",
            "irrigation": "Irrigation: Every 7-10 days during pod formation",
            "fertilizer": "Fertilizer: Apply gypsum during pegging",
            "harvest": "Harvest: 100-120 days"
        }
    },
    "cotton": {
        "ta": {
            "seed_rate": "விதை வீதம்: 15-20kg/ha",
            "spacing": "இடைவெளி: 90x60cm",
            "irrigation": "பாசனம்: வளர்ச்சி கட்டங்களில் தேவையான நீர்",
            "fertilizer": "உரம்: சமச்சீர் NPK; பொட்டாசியம் சிக்கல்களுக்கு முக்கியம்",
            "harvest": "அறுவடை: 150-180 நாட்கள்"
        },
        "en": {
            "seed_rate": "Seed rate: 15-20 kg/ha",
            "spacing": "Spacing: 90x60 cm",
            "irrigation": "Irrigation: At critical growth stages",
            "fertilizer": "Fertilizer: Balanced NPK; higher K for boll formation",
            "harvest": "Harvest: 150-180 days"
        }
    },
    "maize": {
        "ta": {
            "seed_rate": "விதை வீதம்: 20-25kg/ha",
            "spacing": "இடைவெளி: 60x25cm",
            "irrigation": "பாசனம்: 10-12 நாட்களுக்கு ஒருமுறை",
            "fertilizer": "உரம்: NPK 120:60:40 kg/ha",
            "harvest": "அறுவடை: 90-110 நாட்கள்"
        },
        "en": {
            "seed_rate": "Seed rate: 20-25 kg/ha",
            "spacing": "Spacing: 60x25 cm",
            "irrigation": "Irrigate every 10-12 days",
            "fertilizer": "Fertilizer: NPK 120:60:40 kg/ha",
            "harvest": "Harvest: 90-110 days"
        }
    },
    "sugarcane": {
        "ta": {
            "seed_rate": "செட்டுகள்: 3-4 கண்கள் கொண்ட செட்",
            "spacing": "இடைவெளி: பகுதிக்கு பொருத்தமாக",
            "irrigation": "பாசனம்: 7-10 நாட்களுக்கு ஒருமுறை",
            "fertilizer": "உரம்: அதிக N மற்றும் K",
            "harvest": "அறுவடை: 10-12 மாதங்கள்"
        },
        "en": {
            "seed_rate": "Setts with 3-4 buds",
            "spacing": "Spacing: Depends on local practice",
            "irrigation": "Irrigation: Every 7-10 days",
            "fertilizer": "Fertilizer: High nitrogen and potash",
            "harvest": "Harvest: 10-12 months"
        }
    },
    "banana": {
        "ta": {
            "seed_rate": "நட்டு ஆழம்: 45cm குழி",
            "spacing": "Spacing: depends on variety",
            "irrigation": "தண்ணீர்: வாரத்திற்கு இரண்டு முறை",
            "fertilizer": "உரம்: அதிக K",
            "harvest": "அறுவடை: 11-12 மாதங்கள்"
        },
        "en": {
            "seed_rate": "Pit depth: 45 cm",
            "spacing": "Spacing: Depends on variety",
            "irrigation": "Water: Twice a week",
            "fertilizer": "Fertilizer: High potassium",
            "harvest": "Harvest: 11-12 months"
        }
    },
    "turmeric": {
        "ta": {
            "seed_rate": "விதை/இலையடுகள்: 2000-2500kg/ha",
            "spacing": "இடைவெளி: 30x15 cm",
            "irrigation": "பாசனம்: வாரத்திற்கு 1 முறை",
            "fertilizer": "உரம்: மேம்பட்ட உயிரியல் நுகர்வு",
            "harvest": "அறுவடை: 8-9 மாதங்கள்"
        },
        "en": {
            "seed_rate": "Seed rhizomes: 2000-2500 kg/ha",
            "spacing": "Spacing: 30x15 cm",
            "irrigation": "Irrigation: Once a week",
            "fertilizer": "Fertilizer: High organic matter",
            "harvest": "Harvest: 8-9 months"
        }
    },
    "tea": {
        "ta": {
            "seed_rate": "அண்டை பயிர் பொருத்தமில்லை (saplings/nursery)",
            "spacing": "Spacing in rows depends on local practice",
            "irrigation": "மழை + supplemental irrigation (hill regions)",
            "fertilizer": "உரை: சிறு அளவாக அடிக்கடி",
            "harvest": "இலை சேகரிப்பு: 7-15 நாட்களுக்கு ஒருமுறை"
        },
        "en": {
            "seed_rate": "Use nursery saplings",
            "spacing": "Spacing depends on local practice",
            "irrigation": "Rainfed with supplemental irrigation",
            "fertilizer": "Frequent small doses of fertilizer",
            "harvest": "Pluck leaves every 7-15 days"
        }
    },
    "coffee": {
        "ta": {
            "seed_rate": "saplings (nursery)",
            "spacing": "Spacing typical for the variety",
            "irrigation": "மிதமான நீர், shade required",
            "fertilizer": "NPK balanced",
            "harvest": "அறுவடை: 6-9 மாதங்கள் பிறகு"
        },
        "en": {
            "seed_rate": "Use nursery saplings",
            "spacing": "Follow varietal spacing",
            "irrigation": "Moderate water; shade required",
            "fertilizer": "Balanced NPK",
            "harvest": "Harvest: 6-9 months after flowering"
        }
    }
}

# -------------------------
# Biomass plants (bilingual)
# -------------------------
BIOMASS_PLANTS = {
    "namakkal": {
        "en": "AV Biogas Private Limited, Pudhuchatram, Namakkal",
        "ta": "AV பயோகாஸ் பிரைவேட் லிமிடெட், புதுச்சத்திரம், நாமக்கல்",
        "feedstock_en": "High poultry waste availability",
        "feedstock_ta": "அதிக கோழிக் கழிவு கிடைப்பது"
    },
    "erode": {
        "en": "Canopus Biofuels, Kathirampatti, Erode",
        "ta": "Canopus Biofuels, கதிரம்பட்டி, ஈரோடு",
        "feedstock_en": "Agro-residue briquettes",
        "feedstock_ta": "வேளாண் கழிவு பிரிக்கெட்டுகள்"
    },
    "neyveli": {
        "en": "Neyveli New Thermal Power Station (biomass unit), Neyveli",
        "ta": "நெய்வேலி புதிய அனல் மின் நிலையம் (பயோமாஸ் யூனிட்), நெய்வேலி",
        "feedstock_en": "Biomass co-firing with lignite",
        "feedstock_ta": "லிக்னைட் உடன் பயோமாஸ் சேர்த்து எரிப்பு"
    },
    "pudhupettai": {
        "en": "IL&FS Thermal Power Station, Pudhupettai / Parangipettai",
        "ta": "IL&FS அனல் மின் நிலையம், புதுப்பேட்டை / பரங்கிப்பேட்டை",
        "feedstock_en": "Mixed agri-residue and industrial biomass",
        "feedstock_ta": "வேளாண் கழிவு மற்றும் தொழிற்சாலை பயோமாஸ்"
    },
    "chennai": {
        "en": "NTPC Tamilnadu Energy, Vallur (Vallur Thermal Project), Chennai",
        "ta": "NTPC தமிழ்நாடு எனர்ஜி, வல்லூர் (வல்லூர் அனல் திட்டம்), சென்னை",
        "feedstock_en": "Urban biomass & agro waste",
        "feedstock_ta": "நகர்ப்புற மற்றும் வேளாண் கழிவு"
    }
}

# -------------------------
# Diseases DB (selected crops) - bilingual (medium style)
# Only a subset included for brevity; extend as needed
# -------------------------
DISEASE_DB = {
    "paddy": {
        "bacterial_blight": {
            "en": {
                "name": "Bacterial Blight",
                "cause": "Caused by bacteria spread through rainwater and infected fields.",
                "symptoms": "Leaf tips turn yellow, dry up, and plants may wilt.",
                "natural": "Soak seed in warm water (52°C for 30 min); spray neem extract (5%) every 10 days.",
                "chemical": "Spray Streptocycline (100 ppm) + Copper oxychloride (0.25%)."
            },
            "ta": {
                "name": "பாக்டீரியல் பிளைட்",
                "cause": "மழைநீர் மற்றும் பாதிக்கப்பட்ட வயல்கள் மூலம் பரவது பாக்டீரியா.",
                "symptoms": "இலை முனைகள் மஞ்சளாகி வாடி கிடக்கும்.",
                "natural": "விதையை வெந்நீரில் (52°C 30 நிமிடம்) ஊறவைக்கவும்; 10 நாட்களுக்கு ஒருமுறை 5% வேப்பெண்ணெய் தெளிக்கவும்.",
                "chemical": "Streptocycline (100 ppm) + Copper oxychloride (0.25%) தெளிக்கவும்."
            }
        },
        "blast": {
            "en": {
                "name": "Blast",
                "cause": "Fungal disease favored by cool, wet weather.",
                "symptoms": "Gray/diamond spots on leaves; neck or node rot in severe cases.",
                "natural": "Treat seed with Trichoderma; spray Trichoderma solution (0.2%) every 10 days.",
                "chemical": "Spray Tricyclazole (0.06%) or Isoprothiolane (1 ml/l)."
            },
            "ta": {
                "name": "பிளாஸ்ட்",
                "cause": "சீரும் ஈரமான காலநிலையில் விரைவில் பரவும் பூஞ்சை.",
                "symptoms": "இலைகளில் சாம்பல் நிற புள்ளிகள்.",
                "natural": "விதையை Trichoderma (10 g/kg) ஆல் சிகிச்சை செய்யவும்; 10 நாட்களுக்கு ஒருமுறை 0.2% Trichoderma தெளிக்கவும்.",
                "chemical": "Tricyclazole (0.06%) அல்லது Isoprothiolane (1 ml/l) தெளிக்கவும்."
            }
        }
    },

    "cotton": {
        "aphids": {
            "en": {
                "name": "Aphids",
                "cause": "Sap-sucking insects spread in humid conditions.",
                "symptoms": "Leaves curl, sticky honeydew, sooty mold.",
                "natural": "Spray neem oil 5 ml/litre; encourage ladybird beetles.",
                "chemical": "Spray Imidacloprid 0.3 ml/litre."
            },
            "ta": {
                "name": "ஆபிட்ஸ்",
                "cause": "இலை சாறு நுகைக்கும் பூச்சிகள்.",
                "symptoms": "இலைகள் சுருண்டு, சர்க்கரைப்பூச்சிகள் விரைவில் வளரும்.",
                "natural": "5 ml/l வேப்பெண்ணெய் தெளிக்கவும்; ladybird beetle விகிதத்தை ஊக்குவிக்கவும்.",
                "chemical": "Imidacloprid 0.3 ml/l தெளிக்கவும்."
            }
        },
        "bacterial_blight": {
            "en": {
                "name": "Bacterial Blight (Cotton)",
                "cause": "Bacteria spread by rain and infected material.",
                "symptoms": "Water-soaked spots that become brown and angular.",
                "natural": "Use disease-free seed; crop rotation; burn infected debris.",
                "chemical": "Spray Copper oxychloride (0.3%) or Streptocycline mix."
            },
            "ta": {
                "name": "பாக்டீரியல் பிளைட் (பருத்தி)",
                "cause": "மழை, தொற்றினால் பரவும் பாக்டீரியா.",
                "symptoms": "இலையில் நீர் ஊடுபாய்ச்சல்கள், பின்னர் கரும்பட்டு ஆகும்.",
                "natural": "நோயற்ற விதைகள் பயன்படுத்தவும்; பாதிக்கப்பட்ட பொருட்களை எரிக்கவும்.",
                "chemical": "Copper oxychloride (0.3%) தெளிக்கவும்."
            }
        }
    },

    "sugarcane": {
        "red_rot": {
            "en": {
                "name": "Red Rot",
                "cause": "Fungal pathogen Colletotrichum/Glomerella species via infected setts.",
                "symptoms": "Cane interior turns red with sour smell; leaves yellow and dry.",
                "natural": "Use disease-free setts; soak in Trichoderma solution before planting.",
                "chemical": "Dip setts in Carbendazim (0.1%) before planting."
            },
            "ta": {
                "name": "ரெட் ராட்",
                "cause": "பூஞ்சை கிருமிகள் மூலம் பரவும் நோய்.",
                "symptoms": "கரும்பு உட்பகுதி சிவப்பு; இலைகள் மஞ்சள் ஆகி காணப்படும்.",
                "natural": "நோயற்ற செட்டுகள் பயன்படுத்தவும்; Trichoderma கரைப்பில் மூடுக.",
                "chemical": "Carbendazim (0.1%) உடன் செட்டுகளை ஊறவைக்கவும்."
            }
        }
    },
}

# -------------------------
# Vocab / keyword maps (extended)
# -------------------------
VOCAB_MAP = {
    # crops / soils / aliases
    "nel": "நெல்", "rice": "நெல்", "groundnut": "நிலக்கடலை", "kadalai": "நிலக்கடலை",
    "cotton": "பருத்தி", "maize": "சோளம்", "corn": "சோளம்",
    "banana": "வாழை", "sugarcane": "கரும்பு", "turmeric": "மஞ்சள்",
    "tea": "தேயிலை", "coffee": "காப்பி",
    # soils
    "red soil": "சிவப்பு மண்", "black soil": "கரிமண்", "sandy": "மணல் மண்",
    "clay": "களிமண்", "loamy": "கலவை மண்",
    # biomass / plant names
    "namakkal": "namakkal", "pudhuchatram": "namakkal",
    "erode": "erode", "neyveli": "neyveli", "pudhupettai": "pudhupettai",
    "chennai": "chennai", "biomass": "biomass", "biogas": "biogas",
    # disease hints
    "blast": "blast", "bacterial": "bacterial", "blight": "bacterial_blight",
    "aphid": "aphids", "aphids": "aphids", "tungro": "tungro",
    # generic
    "soil": "மண்", "seed": "விதை", "fertilizer": "உரம்", "irrigation": "நீர்"
}

CROP_KEYWORDS = {
    "நெல்": "paddy", "நிலக்கடலை": "groundnut", "பருத்தி": "cotton", "சோளம்": "maize",
    "கரும்பு": "sugarcane", "வாழை": "banana", "மஞ்சள்": "turmeric", "தேயிலை": "tea", "காப்பி": "coffee",
    "paddy": "paddy", "groundnut": "groundnut", "cotton": "cotton", "maize": "maize",
    "sugarcane": "sugarcane", "banana": "banana", "turmeric": "turmeric", "tea": "tea", "coffee": "coffee"
}

SOIL_KEYWORDS = {
    "சிவப்பு": "red", "சிவப்பு மண்": "red", "red": "red",
    "கரிமண்": "black", "black": "black",
    "மணல்": "sandy", "மணல் மண்": "sandy", "sandy": "sandy",
    "களிமண்": "clay", "clay": "clay", "கலவை மண்": "loamy", "loamy": "loamy"
}

PLACE_KEYWORDS = {
    "namakkal": "namakkal", "நாமக்கல்": "namakkal",
    "erode": "erode", "ஈரோடு": "erode",
    "neyveli": "neyveli", "நெய்வேலி": "neyveli",
    "pudhupettai": "pudhupettai", "புதுப்பேட்டை": "pudhupettai",
    "chennai": "chennai", "சென்னை": "chennai"
}

INTENT_KEYWORDS = {
    "seed_rate": ["seed rate", "விதை", "விதை வீதம்"],
    "spacing": ["spacing", "இடைவெளி"],
    "irrigation": ["irrigation", "பாசனம்", "நீர்"],
    "fertilizer": ["fertilizer", "உரம்", "urea", "dap", "NPK"],
    "harvest": ["harvest", "அறுவடை"],
    "what_grows": ["what grows", "which crops", "grown in", "பயிர்கள்", "ஏற்ற"],
    "biomass": ["biomass", "biogas", "power plant", "பயோமாஸ்", "பயோகாஸ்", "மின் நிலையம்"],
    "disease": ["disease", "remedy", "symptom", "நோய்", "காயம்", "குறிப்பு", "மறியல்", "பாதிப்பு"]
}

# -------------------------
# Utilities
# -------------------------
def unicode_normalize(text: str) -> str:
    return unicodedata.normalize("NFC", text) if text else text

def is_tamil_text(text: str) -> bool:
    return bool(TAMIL_RE.search(text or ""))

def apply_vocab_map(text: str) -> str:
    if not text: return text
    t = text.lower()
    for wrong, right in VOCAB_MAP.items():
        t = t.replace(wrong, right)
    return t

def find_entities(text: str):
    t = apply_vocab_map(unicode_normalize(text))
    crop = soil = place = None
    for k, v in CROP_KEYWORDS.items():
        if k in t:
            crop = v; break
    for k, v in SOIL_KEYWORDS.items():
        if k in t:
            soil = v; break
    for k, v in PLACE_KEYWORDS.items():
        if k in t:
            place = v; break
    return crop, soil, place

def detect_intent(text: str):
    t = text.lower()
    for intent, keys in INTENT_KEYWORDS.items():
        for k in keys:
            if k in t:
                return intent
    # fallback heuristics
    if "what" in t or "எது" in t:
        return "what_grows"
    return None

# -------------------------
# Audio / TTS helpers
# -------------------------
# initialize pyttsx3 engine once (if available) for speed
_pyttsx3_engine = None
if pyttsx3 is not None:
    try:
        _pyttsx3_engine = pyttsx3.init()
        # Optional: set slower / faster voice rate if desired
        # rate = _pyttsx3_engine.getProperty('rate')
        # _pyttsx3_engine.setProperty('rate', max(120, rate - 20))
    except Exception as e:
        print("pyttsx3 init error:", e)
        _pyttsx3_engine = None

def speak(text: str):
    """Robust TTS: try pyttsx3 for English, gTTS+playsound for Tamil, fallbacks to pygame."""
    if not text:
        return
    tam = is_tamil_text(text)
    # If text is Tamil, prefer gTTS (better Tamil voices)
    if tam:
        # Use gTTS -> playsound if possible
        try:
            tts = gTTS(text=text, lang="ta")
            fd, mp3 = tempfile.mkstemp(suffix=".mp3")
            os.close(fd)
            tts.save(mp3)
            # Try playsound first (blocking)
            if playsound is not None:
                try:
                    playsound(mp3)
                    try: os.remove(mp3)
                    except: pass
                    return
                except Exception as e:
                    print("playsound playback error:", e)
            # Fallback to pygame playback
            try:
                pygame.mixer.init()
                pygame.mixer.music.load(mp3)
                pygame.mixer.music.play()
                while pygame.mixer.music.get_busy():
                    time.sleep(0.1)
                pygame.mixer.quit()
                try: os.remove(mp3)
                except: pass
                return
            except Exception as e:
                print("pygame TTS playback error:", e)
                try: os.remove(mp3)
                except: pass
        except Exception as e:
            print("gTTS (Tamil) error:", e)
        # If everything fails, fall through to final print fallback
        print("[TTS failed] (Tamil) —", text)
        return

    # Non-Tamil (prefer offline pyttsx3)
    if _pyttsx3_engine is not None:
        try:
            _pyttsx3_engine.say(text)
            _pyttsx3_engine.runAndWait()
            return
        except Exception as e:
            print("pyttsx3 playback error:", e)
            # fallthrough to gTTS

    # Fallback to gTTS -> playsound or pygame for English as well
    try:
        tts = gTTS(text=text, lang="en")
        fd, mp3 = tempfile.mkstemp(suffix=".mp3")
        os.close(fd)
        tts.save(mp3)
        if playsound is not None:
            try:
                playsound(mp3)
                try: os.remove(mp3)
                except: pass
                return
            except Exception as e:
                print("playsound playback error (eng):", e)
        try:
            pygame.mixer.init()
            pygame.mixer.music.load(mp3)
            pygame.mixer.music.play()
            while pygame.mixer.music.get_busy():
                time.sleep(0.1)
            pygame.mixer.quit()
            try: os.remove(mp3)
            except: pass
            return
        except Exception as e:
            print("pygame fallback playback error (eng):", e)
            try: os.remove(mp3)
            except: pass
    except Exception as e:
        print("gTTS (english) error:", e)

    # final fallback: print (no audio) so user sees message
    print("[TTS failed] —", text)

def record_wav_file(duration=RECORD_SECONDS, fs=SAMPLE_RATE):
    """Record and return path to wav file (int16)"""
    try:
        print(f"Recording {duration}s... speak now.")
        audio = sd.rec(int(duration * fs), samplerate=fs, channels=1, dtype='int16')
        sd.wait()
        fd, path = tempfile.mkstemp(suffix=".wav"); os.close(fd)
        wav_write(path, fs, audio)
        return path
    except Exception as e:
        print("Recording error:", e); return None

def transcribe_whisper(model, wav_path):
    """Whisper transcribe + normalize + vocab map"""
    try:
        r = model.transcribe(wav_path)
        text = r.get("text", "") or ""
        text = unicode_normalize(text)
        text = apply_vocab_map(text)
        return text
    except Exception as e:
        print("Whisper error:", e); return ""

def recognize_tamil_google():
    """Use Google SpeechRecognition for Tamil (fallback/refinement)"""
    r = sr.Recognizer()
    try:
        with sr.Microphone() as source:
            print("Listening (Tamil) via Google STT... speak clearly")
            r.adjust_for_ambient_noise(source, duration=0.6)
            audio = r.listen(source, timeout=6, phrase_time_limit=6)
    except Exception as e:
        print("Microphone listen error:", e); return ""
    try:
        text = r.recognize_google(audio, language="ta-IN")
        text = unicode_normalize(text); text = apply_vocab_map(text)
        return text
    except Exception as e:
        print("Google STT error:", e); return ""

# -------------------------
# Disease helper (medium-style reply)
# -------------------------
def find_disease_for_crop(crop_key: str, query_text: str):
    """Try to find a disease key mentioned in query_text for given crop"""
    if not crop_key or crop_key not in DISEASE_DB: return None
    t = query_text.lower()
    for disease_key, disease_obj in DISEASE_DB[crop_key].items():
        # check disease key or its english name
        en_name = disease_obj.get("en", {}).get("name", "").lower()
        ta_name = disease_obj.get("ta", {}).get("name", "").lower()
        if disease_key in t or (en_name and en_name in t) or (ta_name and ta_name in t):
            return disease_key
    return None

# -------------------------
# OpenAI NLM (fallback)
# -------------------------
def openai_agri_answer(query: str, lang_hint_tamil: bool = False) -> str:
    """
    Uses OpenAI GPT (chat completions) to answer generic agriculture-related questions.
    Tamil queries are answered in Tamil automatically based on detection.
    """
    if client is None:
        return ("மன்னிக்கவும், இப்போது பதில் தர முடியவில்லை." if lang_hint_tamil else "Sorry, I couldn’t get an answer right now.")
    try:
        system_prompt = (
            "You are FarmBuddy — a helpful, bilingual (Tamil + English) agriculture assistant. "
            "You answer simple agricultural, crop, soil, and weather-related questions clearly and concisely. "
            "If the question is in Tamil, reply in Tamil. Otherwise, reply in English. "
            "Avoid unnecessary technical jargon. Keep the answer short and actionable."
        )

        user_prompt = f"Question: {query}"

        completion = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.5,
            max_tokens=250
        )

        reply = completion.choices[0].message.content.strip()
        return reply

    except Exception as e:
        print("OpenAI error:", e)
        return (
            "மன்னிக்கவும், இப்போது பதில் தர முடியவில்லை."
            if lang_hint_tamil
            else "Sorry, I couldn’t get an answer right now."
        )

# -------------------------
# Response generation (integrated)
# -------------------------
def generate_reply(user_text: str) -> str:
    if user_text is None or user_text == "":
        return "பதிலளிக்க மாட்டேன் — input 없음." if is_tamil_text(user_text) else "No input detected."

    original = user_text
    t_norm = apply_vocab_map(unicode_normalize(user_text))
    crop, soil, place = find_entities(t_norm)
    intent = detect_intent(t_norm)
    tam = is_tamil_text(original)

    # Biomass intent handling
    if intent == "biomass" or any(k in t_norm for k in ["biomass", "biogas", "biomass plant", "பயோமாஸ்", "பயோகாஸ்"]):
        # if place provided, return plant info; else ask for place
        if place:
            plant = BIOMASS_PLANTS.get(place)
            if plant:
                if tam:
                    return f"{plant['ta']} | மூலப்பொருள்: {plant['feedstock_ta']}"
                else:
                    return f"{plant['en']} | Feedstock: {plant['feedstock_en']}"
        else:
            return ("உங்கள் இடத்தை குறிப்பிடுங்கள் (உதாரணம்: நாமக்கல், ஈரோடு, நெய்வேலி, புதுப்பேட்டை, சென்னை)"
                    if tam else "Which location? e.g., Namakkal, Erode, Neyveli, Pudhupettai, Chennai")

    # Disease intent handling (medium style)
    if intent == "disease":
        # prefer crop mentioned
        if crop:
            disease_key = find_disease_for_crop(crop, t_norm)
            if disease_key:
                entry = DISEASE_DB[crop][disease_key]
                data = entry["ta"] if tam else entry["en"]
                nat = data.get("natural", "") if isinstance(data.get("natural", ""), str) else (data.get("natural")[0] if data.get("natural") else "")
                chem = data.get("chemical", "") if isinstance(data.get("chemical", ""), str) else (data.get("chemical")[0] if data.get("chemical") else "")
                if tam:
                    return f"{data.get('name','')}: காரணம்: {data.get('cause','')}. அறிகுறிகள்: {data.get('symptoms','')}. இயற்கை தீர்வு: {nat}. வேதியியல் தீர்வு: {chem}."
                else:
                    return f"{data.get('name','')}: Cause: {data.get('cause','')}. Symptoms: {data.get('symptoms','')}. Natural remedy: {nat}. Chemical remedy: {chem}."
            else:
                keys = list(DISEASE_DB.get(crop, {}).keys())
                if keys:
                    if tam:
                        names = [DISEASE_DB[crop][k]["ta"]["name"] for k in keys]
                        return f"{crop.capitalize()} பொதுவாக வரும் நோய்கள்: {', '.join(names)}"
                    else:
                        names = [DISEASE_DB[crop][k]["en"]["name"] for k in keys]
                        return f"Common diseases of {crop}: {', '.join(names)}"
                else:
                    return ("மன்னிக்கவும், அந்த பயிருக்கு நோய்கள் தரவுத்தளத்தில் இல்லை." if tam else "Sorry, no disease data for that crop.")
        else:
            return ("நோய் பற்றிக் கேட்டால், எந்த பயிர் என்று குறிப்பிடவும். உதாரணம்: 'rice blast remedy'." 
                    if tam else "If asking about disease, please mention crop. e.g., 'rice blast remedy'.")

    # Soil -> what grows
    if intent == "what_grows" and soil:
        info = SOIL_MAP.get(soil)
        if info:
            return (f"{soil} மண்ணிற்கு ஏற்ற பயிர்கள்: {', '.join(info['ta'])}" if tam
                    else f"Crops suitable for {soil} soil: {', '.join(info['en'])}")

    # Crop-specific intent (seed_rate, irrigation, spacing, fertilizer, harvest)
    if crop and intent:
        crop_info = PRACTICES.get(crop)
        if crop_info:
            lang = "ta" if tam else "en"
            data = crop_info.get(lang, {})
            if isinstance(data, dict) and intent in data:
                return data[intent]

    # If crop present but no explicit intent -> return general practices (joined)
    if crop:
        crop_info = PRACTICES.get(crop)
        if crop_info:
            lang = "ta" if tam else "en"
            data = crop_info.get(lang)
            if isinstance(data, dict):
                parts = [v for k, v in data.items()]
                return " | ".join(parts)
            return data

    # If soil present and no explicit what_grows -> still return crops list
    if soil:
        info = SOIL_MAP.get(soil)
        if info:
            return (f"{soil} மண்ணிற்கு ஏற்ற பயிர்கள்: {', '.join(info['ta'])}" if tam
                    else f"Crops suitable for {soil} soil: {', '.join(info['en'])}")

    # Intent-only fallback examples
    if intent:
        lang = "ta" if tam else "en"
        examples = []
        for ckey, cinfo in PRACTICES.items():
            data = cinfo.get(lang)
            if isinstance(data, dict) and intent in data:
                examples.append(f"{ckey}: {data[intent]}")
        if examples:
            return "\n".join(examples[:6])

    # Final fallback -> use OpenAI NLM
    return openai_agri_answer(user_text, tam)

# -------------------------
# Main interactive loop (single v: auto-detect voice)
# -------------------------
def main():
    print("Loading Whisper model (this may take some time)...")
    try:
        model_w = whisper.load_model(WHISPER_MODEL)
    except Exception as e:
        print("Failed to load Whisper model:", e)
        sys.exit(1)
    print("Whisper model loaded:", WHISPER_MODEL)
    pygame.init()

    print("""
FarmBuddy — Local (Mode 2: single voice command auto-detect)
Commands:
  t: <text>   -> text input (Tamil or English)
  v:          -> voice input (auto detect language)
  exit        -> quit
Examples:
  t: What crops grow in red soil?
  t: பருத்திக்கு விதை வீதம் என்ன?
  v:
""")

    while True:
        try:
            cmd = input(">> ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nExiting.")
            break

        if not cmd:
            continue
        if cmd.lower() in ("exit", "quit"):
            speak("Goodbye")
            break

        user_text = ""
        if cmd.lower().startswith("t:"):
            user_text = cmd[2:].strip()
            print("You (text):", user_text)

        elif cmd.lower() == "v:" or cmd.lower() == "v":
            wav = record_wav_file()
            if not wav:
                print("Recording failed.")
                continue

            whisper_text = transcribe_whisper(model_w, wav)
            print("Whisper heard:", whisper_text)

            final_text = whisper_text
            if is_tamil_text(whisper_text):
                print("Detected Tamil content — switching to Google STT to refine Tamil transcription...")
                tamil_text = recognize_tamil_google()
                if tamil_text:
                    final_text = tamil_text
                    print("Google STT heard:", final_text)
                else:
                    print("Google STT failed; using Whisper result.")

            if not final_text.strip():
                print("Whisper returned empty — attempting Google STT fallback...")
                fallback = recognize_tamil_google()
                if fallback:
                    final_text = fallback

            try:
                os.remove(wav)
            except:
                pass

            user_text = final_text
            print("You (voice):", user_text)

        else:
            # treat raw as text query
            user_text = cmd
            print("You (text):", user_text)

        if not user_text:
            print("No recognized input. Try again.")
            speak("I could not understand. Please try again.")
            continue

        reply = generate_reply(user_text)
        print("Bot:", reply)
        speak(reply)  # voice output enabled

    pygame.quit()

if __name__ == "__main__":
    main()