"""Settings. Secrets live outside the repo (default ~/.config/clinic-voice-agent/.env)."""

from __future__ import annotations

import os
from pathlib import Path
from zoneinfo import ZoneInfo

from dotenv import load_dotenv

SECRETS_FILE = Path(os.environ.get("CLINIC_AGENT_ENV", "~/.config/clinic-voice-agent/.env")).expanduser()
load_dotenv(SECRETS_FILE)
load_dotenv()

ROOT = Path(__file__).resolve().parents[2]

# --- the fake clinic -------------------------------------------------------------------------
CLINIC_NAME = os.environ.get("CLINIC_NAME", "Lakeside Family Clinic")
AGENT_PERSONA = os.environ.get("AGENT_PERSONA", "Nora")
CLINIC_TZ = ZoneInfo(os.environ.get("CLINIC_TZ", "America/New_York"))
EMERGENCY_NUMBER = os.environ.get("EMERGENCY_NUMBER", "911")
OPEN_DAYS = {0, 1, 2, 3, 4}  # Mon-Fri
OPEN_HOURS = [(9, 12), (13, 17)]  # lunch 12-1
SLOT_MINUTES = 30
MIN_NOTICE_MINUTES = 120  # no bookings that start within 2 hours
LATE_CANCEL_HOURS = 24
BOOKING_HORIZON_DAYS = 14
PART_OF_DAY = {"morning": (8, 12), "afternoon": (12, 18), "any": (0, 24)}
MAX_SLOTS_RETURNED = 3
MAX_VERIFY_ATTEMPTS = 3
# Visit types the clinic books (clinic settings). The model picks one from this list from the caller's own words;
# which doctor offers which type lives in the EHR (PractitionerRole), not in the prompt.
VISIT_TYPES = {
    "sick visit": "a new problem: fever, cough, ear pain, rash, minor injury",
    "follow-up": "checking in on something a doctor already saw",
    "chronic care": "ongoing conditions: diabetes, blood pressure, asthma, thyroid",
    "annual physical": "yearly check-up for adults",
    "lab review": "going over blood test or other lab results",
    "well-child": "routine check-up or vaccines for a child under 18",
    "women's health": "pap smear, contraception, pregnancy test",
}
# v2 (hill-climb step 1): writes need a code-checked read-back of the exact day + time. 0 reproduces v1.
READBACK_CHECK = os.environ.get("READBACK_CHECK", "1") == "1"
# v3 (hill-climb step 2): find_patient refuses a date of birth / phone the caller never said. 0 = v2.
GROUNDING_CHECK = os.environ.get("GROUNDING_CHECK", "1") == "1"

# --- services --------------------------------------------------------------------------------
FHIR_BASE = os.environ.get("FHIR_BASE", "http://127.0.0.1:8080/fhir")
FHIR_TIMEOUT_S = float(os.environ.get("FHIR_TIMEOUT_S", "4"))
CLINIC_API = os.environ.get("CLINIC_API", "http://127.0.0.1:8791")
DB_PATH = Path(os.environ.get("CLINIC_DB", ROOT / "logs" / "clinic.db"))
LOG_DIR = Path(os.environ.get("LOG_DIR", ROOT / "logs"))
IDENTIFIER_SYSTEM = "urn:clinic-voice-agent:idempotency"

# --- models ----------------------------------------------------------------------------------
# "openrouter": OpenRouter (local dev). "vertex": Vertex AI with ADC (GCP VM). "gemini": Gemini API key.
LLM_BACKEND = os.environ.get("LLM_BACKEND", "openrouter")
OPENROUTER_MODEL = os.environ.get("OPENROUTER_MODEL", "google/gemini-3.1-flash-lite")
OPENROUTER_CONFIRM_MODEL = os.environ.get("OPENROUTER_CONFIRM_MODEL", "google/gemini-3.1-flash-lite")
LLM_MODEL = os.environ.get("LLM_MODEL", "gemini-3.1-flash-lite")
CONFIRM_MODEL = os.environ.get("CONFIRM_MODEL", "gemini-3.1-flash-lite")  # the yes/no/unclear classifier
GCP_PROJECT = os.environ.get("GCP_PROJECT", "")
GCP_LOCATION = os.environ.get("GCP_LOCATION", "global")

AGENT_NAME = os.environ.get("AGENT_NAME", "clinic-receptionist")
STT_MODEL = os.environ.get("STT_MODEL", "flux-general-en")
FLUX_EOT_THRESHOLD = float(os.environ.get("FLUX_EOT_THRESHOLD", "0.7"))
FLUX_EAGER_EOT_THRESHOLD = float(os.environ.get("FLUX_EAGER_EOT_THRESHOLD", "0.5"))
FLUX_EOT_TIMEOUT_MS = int(os.environ.get("FLUX_EOT_TIMEOUT_MS", "2000"))
TTS_MODEL = os.environ.get("TTS_MODEL", "aura-2-thalia-en")
VOICE_FILLERS = os.environ.get("VOICE_FILLERS", "0") == "1"  # holding lines spoken by code while tools run
MAX_CALL_SECONDS = int(os.environ.get("MAX_CALL_SECONDS", "300"))
MAX_CONCURRENT_CALLS = int(os.environ.get("MAX_CONCURRENT_CALLS", "2"))
