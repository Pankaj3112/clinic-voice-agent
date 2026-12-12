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
# Spoken by code (not the model) when a red flag is confirmed, then the call ends. No callback promise: the caller
# must not wait for one instead of calling for help.
EMERGENCY_LINE = (
    f"This sounds like it could be a medical emergency. Please hang up and call {EMERGENCY_NUMBER} right "
    "away, or go to your nearest emergency room."
)
EMERGENCY_LINE_SELF_HARM = " If you're thinking about hurting yourself, you can also call or text 988, any time."
# Opening hours by weekday (0 = Monday). Lunch 12-1 on weekdays; Saturday mornings only Dr. Mehta works (her
# Saturday slots are the only ones in the EHR).
HOURS = {d: [(9, 12), (13, 17)] for d in range(5)} | {5: [(9, 12)]}
OPEN_DAYS = set(HOURS)
HOURS_SPOKEN = (
    "Monday to Friday 9 am to 5 pm, closed 12 to 1 for lunch; Saturday 9 am to noon (Dr. Mehta only); closed Sunday"
)
CLINIC_ADDRESS = "1450 Lakeside Drive, Suite 200, Brookline, Massachusetts 02445"
CLINIC_ADDRESS_SPOKEN = (
    "fourteen fifty Lakeside Drive, suite two hundred, in Brookline, across from the main entrance of Lakeside Park"
)
CLINIC_PHONE = "617 555 0100"
# A second office that exists but takes no bookings yet: asked about on real calls (a caller near the other office).
OTHER_OFFICE_SPOKEN = (
    "a second office at twenty two Station Street near Brookline Village, opening in the spring; it "
    "isn't seeing patients yet, so every visit is at Lakeside Drive"
)
NEW_PATIENT_PREP = (
    "bring a photo ID, the insurance card and a list of current medicines, and arrive 15 minutes early "
    "to fill in the registration forms"
)
SLOT_MINUTES = 30
MIN_NOTICE_MINUTES = 120  # no bookings that start within 2 hours
# An appointment that starts within this many hours can't be moved or cancelled by phone: the clinic handles it.
CHANGE_CUTOFF_HOURS = 24
# What the caller is told when a request goes to the team (there is no live transfer). Said once per call.
CALLBACK_WINDOW = "within 24 to 48 hours"
REFILL_WINDOW = CALLBACK_WINDOW  # refills get the same window as every other request (real-call row #28)
BOOKING_HORIZON_DAYS = 14
PART_OF_DAY = {"morning": (8, 12), "afternoon": (12, 17), "evening": (17, 24), "any": (0, 24)}
MAX_SLOTS_RETURNED = 3
# Identification: one date of birth per call, and one retry for a misheard name (spelled). A second, different date of
# birth ends identification: it's guessing, and the real-call spec says never ask for the date of birth twice.
MAX_VERIFY_ATTEMPTS = 2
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
    "new patient": "first visit for someone who has never been seen here (find_slots sets it; not shown to the model)",
}
# Insurance carriers the clinic is in network with: canonical name -> other names callers use. Checked in code
# (service.check_insurance), not by the model. "Depends on the plan" carriers count as accepted; the front desk
# confirms the plan. A real clinic would also run an eligibility check (X12 270/271) through a clearinghouse here.
INSURANCE = {
    "Aetna": ["aetna"],
    "Blue Cross Blue Shield": ["blue cross", "blue shield", "bcbs", "anthem"],
    "Cigna": ["cigna"],
    "UnitedHealthcare": ["united healthcare", "united health care", "unitedhealthcare", "united", "uhc", "optum"],
    "Harvard Pilgrim": ["harvard pilgrim"],
    "Tufts Health Plan": ["tufts"],
    "Medicare": ["medicare"],
    "MassHealth": ["masshealth", "mass health", "medicaid"],
}
# Medicines the clinic never renews over the phone (controlled substances): the patient needs a visit.
NO_PHONE_REFILLS = [
    "oxycodone",
    "hydrocodone",
    "percocet",
    "vicodin",
    "codeine",
    "tramadol",
    "morphine",
    "alprazolam",
    "xanax",
    "lorazepam",
    "ativan",
    "clonazepam",
    "klonopin",
    "diazepam",
    "valium",
    "adderall",
    "amphetamine",
    "methylphenidate",
    "ritalin",
    "vyvanse",
    "zolpidem",
    "ambien",
    "oxycontin",
    "norco",
    "fentanyl",
    "suboxone",
    "buprenorphine",
    "methadone",
    "temazepam",
    "concerta",
    "focalin",
    "dexedrine",
    "lunesta",
    "eszopiclone",
    "carisoprodol",
    "soma",
    "phentermine",
]
# Medicines the clinic doesn't prescribe at all: a refill request is refused in code, never filed.
NOT_PRESCRIBED = [
    "semaglutide",
    "ozempic",
    "wegovy",
    "tirzepatide",
    "mounjaro",
    "zepbound",
    "saxenda",
    "liraglutide",
    "cannabis",
    "marijuana",
]
# Words that name a plan type, not a carrier: "it's an HMO" says nothing about whether the clinic takes it.
# Words that never name an insurance company: plan types, "not sure", and the small talk a model may pass by mistake
# (check_insurance got "I'll take that one." as the carrier and called it not accepted, eval Wed 9 Dec).
PLAN_WORDS = [
    "hmo",
    "ppo",
    "epo",
    "pos",
    "hdhp",
    "plan",
    "insurance",
    "through",
    "work",
    "my",
    "employer",
    "its",
    "it",
    "an",
    "a",
    "the",
    "i",
    "think",
    "dont",
    "know",
    "not",
    "sure",
    "um",
    "uh",
    "card",
    "health",
    "ill",
    "take",
    "that",
    "this",
    "one",
    "yes",
    "please",
    "ok",
    "okay",
    "is",
    "with",
    "from",
    "have",
    "got",
    "me",
    "works",
    "go",
    "ahead",
    "sounds",
    "good",
    "great",
    "fine",
    "thanks",
    "thank",
    "you",
]
# Of those, the words that make an answer about insurance (a plan type, "not sure", "through work"). An answer with
# none of them ("I'll take that one.") isn't one, and doesn't use up the one ask for the company name.
PLAN_TYPE_WORDS = [
    "hmo",
    "ppo",
    "epo",
    "pos",
    "hdhp",
    "plan",
    "insurance",
    "employer",
    "work",
    "card",
    "health",
    "sure",
    "know",
]
# v2 (hill-climb step 1): writes need a code-checked read-back of the exact day + time. 0 reproduces v1.
READBACK_CHECK = os.environ.get("READBACK_CHECK", "1") == "1"
# v3 (hill-climb step 2): find_patient refuses a date of birth / phone the caller never said. 0 = v2.
GROUNDING_CHECK = os.environ.get("GROUNDING_CHECK", "1") == "1"
# A caller turn whose speech-to-text confidence (mean word confidence) is below this is treated as unclear.
# Untuned: set from Deepgram's docs, not from our calls.
ASR_MIN_CONFIDENCE = float(os.environ.get("ASR_MIN_CONFIDENCE", "0.6"))
# ...or any single word below this (one mumbled pharmacy name among ten clear words averages fine). Also untuned.
ASR_MIN_WORD_CONFIDENCE = float(os.environ.get("ASR_MIN_WORD_CONFIDENCE", "0.35"))
# Pin the clinic clock (ISO time in clinic time, e.g. 2026-12-14T08:00) so evals give the same result whatever
# the time of day. Unset = the real clock.
CLINIC_NOW = os.environ.get("CLINIC_NOW", "")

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
# Multiplies the classifier / knowledge-base time budgets. 1 live (tight budgets, OpenRouter behind Vertex). Vertex-only
# evals use 3: shared Vertex capacity sometimes takes 3-8 s, and without the fallback a slow "yes" check would count as
# "not confirmed", which measures the network, not the agent (27 timeouts in one eval half, Thu 10 Dec).
FASTLLM_BUDGET_SCALE = float(os.environ.get("FASTLLM_BUDGET_SCALE", "1"))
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
