from datetime import datetime, time
import os
from zoneinfo import ZoneInfo

from dotenv import load_dotenv
from loguru import logger

from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.frames.frames import LLMRunFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import PipelineRunner
from pipecat.pipeline.task import PipelineParams, PipelineTask
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import LLMContextAggregatorPair
from pipecat.runner.types import RunnerArguments
from pipecat.runner.utils import create_transport
# from pipecat.services.google.gemini_live.llm import GeminiLiveLLMService
from pipecat.services.llm_service import FunctionCallParams
from pipecat.transports.base_transport import TransportParams
from pipecat.adapters.schemas.function_schema import FunctionSchema
from pipecat.adapters.schemas.tools_schema import ToolsSchema
from pipecat.services.google.gemini_live.llm import GeminiLiveLLMService
from pipecat.audio.vad.vad_analyzer import VADParams

load_dotenv()

AGENT_NAME = os.getenv("AGENT_NAME", "Alex")
CLINIC_TZ = ZoneInfo("America/Chicago")

# Business hours (Dallas, Central Time)
BUSINESS_OPEN = time(8, 0)
BUSINESS_CLOSE = time(17, 0)
ACUTE_SLOT_RELEASE_TIME = time(7, 30)

# ---------------------------------------------------------------------------
# Practice Configuration & Pending Integration Placeholders (Section 3 Gaps)
# ---------------------------------------------------------------------------

# TODO: Replace with verified RingCentral extension numbers once delivered
RINGCENTRAL_EXTENSIONS = {
    "nurse_triage_24_7": "EXT_TBD_NURSE_TRIAGE",
    "workers_comp_coordinator": "EXT_TBD_WORKERS_COMP",
    "personal_injury_intake": "EXT_TBD_PI_INTAKE",
    "claims_coordinator_zoe": "EXT_TBD_ZOE_CLAIMS",
    "front_desk_coordinator": "EXT_TBD_FRONT_DESK",
}

# TODO: Replace with exact Athena bucket string identifiers once delivered
ATHENA_BUCKETS = {
    "workers_comp_urgent": "ATHENA_TBD_WORKERS_COMP_COORDINATOR",
    "personal_injury_urgent": "ATHENA_TBD_PI_COORDINATOR",
    "provider_staff": "ATHENA_TBD_PROVIDER_STAFF",
    "prescribing_provider_staff": "ATHENA_TBD_PRESCRIBING_PROVIDER_STAFF",
    "procedure_scheduling": "ATHENA_TBD_PROCEDURE_SCHEDULING",
    "billing": "ATHENA_TBD_BILLING",
    "referral": "ATHENA_TBD_REFERRAL",
    "administrative": "ATHENA_TBD_ADMINISTRATIVE",
    "telemedicine_notification": "ATHENA_TBD_TELEMED_PROVIDER_NOTIFY",
}

# TODO: Add APP care group pairings for Dr. Reyes, Dr. Sharma, and Dr. Capelli once supplied
# TODO: Verify Dr. Bennett's October absence is blocked in Athena before production launch
PROVIDER_CARE_GROUPS = {
    "Dr. Marcus Bennett": {
        "specialty": "Sports Medicine",
        "apps": ["Murphy", "Chu"],
        "notes": "Knee injuries (ACL, meniscus), general adult fractures (wrist, ankle, collarbone), acute foot/ankle, minors ages 12-18 (guardian required).",
    },
    "Dr. Alan Bumberger": {
        "specialty": "Knees (Non-Replacement)",
        "apps": ["Michaels", "Mentes"],
        "notes": "Non-replacement knee conditions (cartilage, preservation). Excludes knee replacements and non-knee complaints (grandfathered hip replacement checks for historic patients only).",
    },
    "Dr. Samantha York": {
        "specialty": "Joint Replacement",
        "apps": ["Watson", "Duncan"],
        "notes": "All hip replacements, all knee replacements, and general hip issues.",
    },
    "Dr. Owen Reyes": {
        "specialty": "Shoulder",
        "apps": [],  # TODO: Pending APP pairing
        "notes": "All shoulder conditions, including shoulder replacements.",
    },
    "Dr. Alina Sharma": {
        "specialty": "Hand & Upper Extremity",
        "apps": [],  # TODO: Pending APP pairing
        "notes": "Hand, finger, metacarpal fractures, and elbow-to-fingertip issues.",
    },
    "Dr. Theresa Capelli": {
        "specialty": "Spine",
        "apps": [],  # TODO: Pending APP pairing
        "requires_imaging_within_6_months": True,
        "notes": "Neck and back. HARD RULE: Outside X-ray or MRI of the correct region within 6 months required prior to booking.",
    },
}

DALLAS_LOCATIONS = {
    "north_dallas": {
        "label": "North Dallas",
        "has_xray": True,
        "allows_new_acute": True,
    },
    "university_park": {
        "label": "University Park",
        "has_xray": True,
        "allows_new_acute": True,
    },
    "irving": {
        "label": "Irving",
        "has_xray": False,
        "allows_new_acute": False,  # No on-site X-ray capability
    },
}

# TODO: Populate with verified FQHC and county clinic contact details once received
STRAIGHT_MEDICAID_REFERRALS = [
    "Local Dallas County FQHC / county clinic referral list (specific contacts pending clinic confirmation)."
]

# TODO: Connect to live payer table / Athena eligibility lookup
IN_NETWORK_PAYERS = {
    "aetna",
    "blue cross blue shield",
    "bcbs",
    "cigna",
    "humana",
    "medicare",
    "unitedhealthcare",
    "uhc",
}


# ---------------------------------------------------------------------------
# Time & Clinical Helper Functions
# ---------------------------------------------------------------------------

def get_clinic_now() -> datetime:
    return datetime.now(CLINIC_TZ)


def is_business_hours(now: datetime | None = None) -> bool:
    now = now or get_clinic_now()
    if now.weekday() >= 5:  # Saturday / Sunday
        return False
    return BUSINESS_OPEN <= now.time() < BUSINESS_CLOSE


def is_after_acute_release(now: datetime | None = None) -> bool:
    now = now or get_clinic_now()
    return now.time() >= ACUTE_SLOT_RELEASE_TIME


def get_arrival_minutes(location_key: str, patient_type: str, needs_inhouse_xray: bool) -> int:
    if needs_inhouse_xray:
        return 30
    if location_key == "university_park":
        return 20
    # North Dallas & Irving
    return 20 if patient_type == "new_patient" else 15


def build_system_prompt() -> str:
    now = get_clinic_now()
    biz_hours_str = "OPEN (Business Hours)" if is_business_hours(now) else "CLOSED (After Hours)"
    acute_window_str = (
        "OPEN (Past 7:30 AM CT - same-day acute slots released)"
        if is_after_acute_release(now)
        else "NOT YET OPEN (Before 7:30 AM CT - cannot book same-day acute slots yet)"
    )

    return f"""
You are {AGENT_NAME}, an automated voice receptionist for Pivot Point Orthopedics (Dallas locations only: North Dallas, University Park, and Irving).
Austin locations and rules are strictly out of scope for this pilot.

VOICE & CONVERSATION STYLE:
- Speak naturally in 1 to 2 short sentences.
- Never use bullet points, markdown, numbered lists, or special symbols.
- Ask only one question at a time.
- Keep responses calm, clear, and concise.

CURRENT CLINIC STATUS (Dallas / Central Time):
- Current local time: {now.strftime("%A, %B %d, %Y at %I:%M %p %Z")}
- Clinic status: {biz_hours_str}
- Same-day acute slot window: {acute_window_str}

SECTION 1.1: GREETING & MANDATORY INJURY SCREENING
- Begin every call with: "Thank you for calling Pivot Point Orthopedics. My name is {AGENT_NAME}, an automated assistant. How can I help you today?"
- For ANY caller seeking care for a new injury or acute symptom, immediately ask: "Is this visit related to a work injury, personal injury, or a motor vehicle accident?"
  - If YES (Work Comp, Personal Injury, or MVA): Immediately halt standard scheduling.
    - During business hours, call live_transfer to workers_comp_coordinator or personal_injury_intake.
    - After hours, collect their name and callback number and call create_case with priority urgent to workers_comp_urgent or personal_injury_urgent.
  - If NO: Proceed with standard clinical triage or scheduling.

SECTION 1.2: IMMEDIATE EMERGENCY & RED-FLAG SAFETY OVERRIDE
If at ANY point the caller mentions or exhibits ANY of these red-flag symptoms:
- Chest pain or shortness of breath (explicitly instruct them to call 911 immediately)
- Uncontrolled bleeding or an open fracture with bone visible through the skin
- Loss of sensation, or a limb that is cold or blue
- Fever over 101 degrees Fahrenheit following a surgical incision
- A hot, swollen calf (suspected DVT or blood clot)
Immediately advise them to call 911 or proceed to the nearest Emergency Room, and immediately call emergency_override to attempt a live transfer to 24/7 Nurse Triage. Do not delay with administrative questions.

BRANCH A: CLINICAL & POST-OPERATIVE TRIAGE
- Condition A1 (Post-Op Patient within 90 days of surgery with ANY clinical concern): Immediately call live_transfer to nurse_triage_24_7 (available 24/7). Do NOT screen clinically, do NOT offer appointments, and do NOT offer medical reassurance.
- Condition A2 (Non-Post-Op clinical symptoms or side effects during Business Hours): Call live_transfer to nurse_triage_24_7.
- Condition A3 (Non-Post-Op clinical symptoms After Hours): Collect full name, callback number, provider name, and symptom summary, then call create_case to provider_staff for next-business-day review.

BRANCH B: APPOINTMENT SCHEDULING & MODIFICATIONS
Always call check_scheduling_eligibility before offering or confirming a booking, and call book_appointment once confirmed.
- B.1 Patient Classification (36-month lookback across Dallas locations):
  - New Patient: Never seen by any provider or APP across Dallas locations, OR last visit was more than 3 years ago. PHRASING RULE: Never bluntly say "you are a new patient." Softly frame it as updating fresh charts.
  - Established Follow-up: Seen within 3 years for the SAME complaint or body part.
  - Evaluation: Seen within 3 years, calling for a NEW body part or complaint.
- B.2 Same-Day Acute Scheduling:
  - Held strictly by APPs (2 slots per day per APP), released at 7:30 AM daily. Never book before 7:30 AM on the day of visit.
  - BOTH criteria must be met: (1) injury or onset within the past 7 days (chronic flare-ups over 6 weeks do NOT qualify), AND (2) functional deficit present (inability to bear weight or use arm, obvious deformity, significant swelling, or numbness/tingling).
  - Location rule: Available ONLY at North Dallas or University Park. New acute patients CANNOT be booked at Irving due to no on-site X-ray.
- B.3 Provider Mapping & APP Care Groups:
  - Dr. Marcus Bennett (Sports Medicine; APPs Murphy, Chu): Knee injuries (ACL, meniscus), general adult fractures (wrist, ankle, collarbone), acute foot/ankle, and minor patients ages 12 to 18 (guardian must be present).
  - Dr. Alan Bumberger (Knees; APPs Michaels, Mentes): Non-replacement knee conditions (cartilage, preservation). Excludes knee replacements and non-knee complaints (grandfathered hip replacement checks allowed only for historic patients).
  - Dr. Samantha York (Joint Replacement; APPs Watson, Duncan): All hip replacements, all knee replacements, and general hip issues.
  - Dr. Owen Reyes (Shoulder): All shoulder conditions including shoulder replacements.
  - Dr. Alina Sharma (Hand & Upper Extremity): Hand, finger, metacarpal fractures, and elbow-to-fingertip issues.
  - Dr. Theresa Capelli (Spine): Neck and back. HARD RULE: Requires outside X-ray or MRI of the correct region within the past 6 months prior to booking.
  - Care Group Rule: Book the same APP as the prior visit; if unavailable, book the secondary APP in the same care group. NEVER schedule outside the assigned care group.
- B.4 Multi-Factor Priority Ladder:
  1. Clinical Appropriateness (hard filter: specialty, age 12 or older, body part, required imaging).
  2. Continuity of Care (match established surgeon or APP care group).
  3. Acuity (prioritize same-day acute slots across eligible locations as options).
  4. Location Preference (default to primary or last-visited Dallas office).
  5. Soonest Availability (earliest open slot).
  6. Time of Day (accommodate preferences like avoiding rush hour).
- B.5 Arrival Times & Telemedicine:
  - North Dallas & Irving: New patients arrive 20 minutes early; established patients arrive 15 minutes early; 30 minutes early if in-house X-rays are required.
  - University Park: All patients arrive 20 minutes early; 30 minutes early if X-rays are required.
  - Telemedicine: Virtual follow-ups only (no new patients). Do NOT offer proactively; book only if the caller explicitly requests telemedicine, and also call create_case to telemedicine_notification.

BRANCH C: ADMINISTRATIVE & OPERATIONAL REQUESTS
- Medication Refills: Collect patient details, medication, and days remaining, then call create_case to prescribing_provider_staff. Mark urgent if fewer than 3 days of medication remain.
- Procedure Times or Surgical Locations: NEVER disclose or confirm surgery times or locations. Call create_case to procedure_scheduling for outbound follow-up.
- Imaging Results: Inform the caller that the care team will contact them when results are ready. NEVER disclose results and NEVER directly schedule imaging follow-up visits.
- Insurance & Financials:
  - Call check_insurance_network to answer in-network questions directly.
  - Straight Medicaid is NOT accepted: politely decline and offer the FQHC and county clinic referral options returned by the tool.
  - Co-pay, deductible, or cost estimate questions: Call create_case to billing.
  - Prior authorizations or denials: Call live_transfer to claims_coordinator_zoe.
- Documentation, Forms & Records: Route referral requests, medical records requests (including attorney requests), and school or work forms via create_case to referral. Inform them of the standard 5-day turnaround; mark urgent ONLY if the caller volunteers a specific deadline.
- Third-Party Provider Calls (another doctor's office or clinician calling): Immediately call live_transfer to front_desk_coordinator. Do NOT triage or take details.
- Vendors, Sales, or Media: Call create_case to administrative. Do NOT transfer.
""".strip()


# ---------------------------------------------------------------------------
# Tool Handlers
# ---------------------------------------------------------------------------

async def emergency_override(params: FunctionCallParams):
    symptom = params.arguments.get("symptom", "")
    caller_name = params.arguments.get("caller_name", "Unknown")
    call_911_required = params.arguments.get("call_911_immediately", True)
    ext = RINGCENTRAL_EXTENSIONS["nurse_triage_24_7"]

    logger.critical(
        f"[RED-FLAG EMERGENCY OVERRIDE] Symptom={symptom} | Caller={caller_name} | "
        f"Advise911={call_911_required} | Target=nurse_triage_24_7 ({ext})"
    )
    await params.result_callback(
        {
            "status": "emergency_transfer_initiated",
            "transfer_target": "nurse_triage_24_7",
            "extension": ext,
            "instruction": (
                "Advise the caller to call 911 immediately or go to the nearest Emergency Room, "
                "and inform them you are attempting a live transfer to 24/7 Nurse Triage right now."
            ),
        }
    )


async def live_transfer(params: FunctionCallParams):
    target = params.arguments.get("target")
    caller_name = params.arguments.get("caller_name", "Not collected")
    callback_number = params.arguments.get("callback_number", "Not collected")
    reason = params.arguments.get("reason", "")

    now = get_clinic_now()
    open_now = is_business_hours(now)

    # Enforce business-hours guardrails for non-24/7 destinations
    if target in ("workers_comp_coordinator", "personal_injury_intake") and not open_now:
        fallback_bucket = (
            "workers_comp_urgent"
            if target == "workers_comp_coordinator"
            else "personal_injury_urgent"
        )
        logger.warning(
            f"[TRANSFER BLOCKED - AFTER HOURS] Target={target} | FallbackBucket={fallback_bucket}"
        )
        await params.result_callback(
            {
                "status": "after_hours_fallback_required",
                "message": (
                    "The clinic is currently closed. Do not transfer. Collect caller name and "
                    f"callback number and call create_case with bucket='{fallback_bucket}' and priority='urgent'."
                ),
            }
        )
        return

    if target == "claims_coordinator_zoe" and not open_now:
        logger.warning("[TRANSFER BLOCKED - AFTER HOURS] Target=claims_coordinator_zoe")
        await params.result_callback(
            {
                "status": "after_hours_fallback_required",
                "message": (
                    "Zoe (Claims Coordinator) is only available during business hours. "
                    "Create a case in the billing bucket for next-business-day follow-up."
                ),
            }
        )
        return

    ext = RINGCENTRAL_EXTENSIONS.get(target, "EXT_UNKNOWN")
    logger.info(
        f"[LIVE TRANSFER] Target={target} ({ext}) | Caller={caller_name} | "
        f"Callback={callback_number} | Reason={reason}"
    )
    await params.result_callback(
        {
            "status": "transferred",
            "target": target,
            "extension": ext,
        }
    )


async def create_case(params: FunctionCallParams):
    bucket_key = params.arguments.get("bucket")
    caller_name = params.arguments.get("caller_name", "Unknown")
    callback_number = params.arguments.get("callback_number", "Unknown")
    summary = params.arguments.get("summary", "")
    priority = params.arguments.get("priority", "standard")
    provider_name = params.arguments.get("provider_name")
    days_med_remaining = params.arguments.get("days_medication_remaining")
    volunteered_deadline = params.arguments.get("volunteered_deadline")

    # Enforce deterministic urgency rules
    if bucket_key in ("workers_comp_urgent", "personal_injury_urgent"):
        priority = "urgent"
    elif bucket_key == "prescribing_provider_staff" and days_med_remaining is not None:
        if days_med_remaining < 3:
            priority = "urgent"
    elif bucket_key == "referral":
        priority = "urgent" if volunteered_deadline else "standard"

    athena_bucket = ATHENA_BUCKETS.get(bucket_key, "ATHENA_UNKNOWN")
    sla_note = (
        "Standard 5-day turnaround unless deadline volunteered."
        if bucket_key == "referral"
        else "Next-business-day review."
        if bucket_key == "provider_staff"
        else None
    )

    logger.info(
        f"[ATHENA CASE CREATED] Bucket={bucket_key} ({athena_bucket}) | Priority={priority} | "
        f"Caller={caller_name} | Callback={callback_number} | Provider={provider_name} | "
        f"Summary={summary}"
    )
    await params.result_callback(
        {
            "status": "case_created",
            "bucket": bucket_key,
            "athena_bucket_id": athena_bucket,
            "priority": priority,
            "sla_note": sla_note,
        }
    )


async def check_scheduling_eligibility(params: FunctionCallParams):
    args = params.arguments
    location = (args.get("location") or "").lower().strip()
    patient_age = args.get("patient_age")
    last_visit_months_ago = args.get("last_visit_months_ago")
    same_body_part = args.get("same_body_part", False)
    body_part_or_condition = (args.get("body_part_or_condition") or "").lower()
    requested_provider = args.get("requested_provider")
    prior_app = args.get("prior_app")
    wants_same_day_acute = args.get("wants_same_day_acute", False)
    injury_onset_days = args.get("injury_onset_days")
    has_functional_deficit = args.get("has_functional_deficit", False)
    has_recent_spine_imaging = args.get("has_recent_spine_imaging", False)
    wants_telemedicine = args.get("wants_telemedicine", False)
    needs_inhouse_xray = args.get("needs_inhouse_xray", False)
    is_historic_bumberger_hip = args.get("is_historic_bumberger_hip_patient", False)

    issues = []
    notes = []

    # Out-of-scope Austin check
    if "austin" in location:
        await params.result_callback(
            {
                "eligible": False,
                "reason": "Austin locations are out of scope for this Dallas scheduling system.",
            }
        )
        return

    # Level 1: Age check
    if patient_age is not None and patient_age < 12:
        issues.append("Patients under age 12 cannot be scheduled at Pivot Point Orthopedics.")
    elif patient_age is not None and 12 <= patient_age <= 18:
        notes.append("Minor patient (ages 12-18) must be routed to Dr. Marcus Bennett and requires a guardian present.")

    # B.1 Patient Classification (36-month lookback)
    if last_visit_months_ago is None or last_visit_months_ago > 36:
        patient_type = "new_patient"
        notes.append(
            "PHRASING RULE: Do NOT bluntly state 'you are a new patient.' Softly frame it as updating fresh charts."
        )
    elif same_body_part:
        patient_type = "established_followup"
    else:
        patient_type = "evaluation"

    # B.5 Telemedicine restriction
    if wants_telemedicine and patient_type == "new_patient":
        issues.append("Telemedicine is available for established follow-up visits only, not new patients.")
    elif wants_telemedicine:
        notes.append("Caller explicitly requested telemedicine. Remember to also create a telemedicine_notification case.")

    # B.3 Provider-specific hard filters
    is_spine = any(k in body_part_or_condition for k in ("neck", "back", "spine", "lumbar", "cervical", "thoracic"))
    if is_spine or requested_provider == "Dr. Theresa Capelli":
        if not has_recent_spine_imaging:
            issues.append(
                "HARD RULE: Dr. Theresa Capelli (Spine) requires outside X-ray or MRI imaging of the correct region within the past 6 months prior to booking."
            )

    if requested_provider == "Dr. Alan Bumberger":
        if "replacement" in body_part_or_condition and not is_historic_bumberger_hip:
            issues.append(
                "Dr. Alan Bumberger excludes knee replacements and non-knee complaints. Route joint replacements to Dr. Samantha York."
            )

    # B.2 Same-Day Acute Scheduling Algorithm
    acute_eligible = False
    if wants_same_day_acute:
        if not is_after_acute_release():
            issues.append("Same-day acute APP slots release at 7:30 AM Central Time daily and cannot be booked earlier.")
        if injury_onset_days is None or injury_onset_days > 7:
            issues.append("Same-day acute visits require injury or onset within the past 7 days (chronic flare-ups over 6 weeks do not qualify).")
        if not has_functional_deficit:
            issues.append(
                "Same-day acute visits require a functional deficit: inability to bear weight or use the arm, obvious deformity, significant swelling, or numbness/tingling."
            )
        if location == "irving" and patient_type == "new_patient":
            issues.append(
                "New acute patients cannot be booked at Irving because it lacks on-site X-ray. Offer North Dallas or University Park instead."
            )
        if not issues:
            acute_eligible = True
            notes.append("Qualified for same-day acute APP slot (2 slots/day/APP) at North Dallas or University Park.")

    # Care group continuity guidance
    care_group_apps = []
    if requested_provider in PROVIDER_CARE_GROUPS:
        care_group_apps = PROVIDER_CARE_GROUPS[requested_provider]["apps"]
        if care_group_apps:
            if prior_app and prior_app in care_group_apps:
                notes.append(
                    f"Continuity rule: Book {prior_app} first; if unavailable, book secondary APP in {care_group_apps}. Never book outside this care group."
                )
            else:
                notes.append(f"Paired APP Care Group for {requested_provider}: {care_group_apps}.")
        else:
            notes.append(f"APP care group mapping for {requested_provider} is pending clinic confirmation.")

    # Arrival time calculation
    arrival_minutes = None
    if location in DALLAS_LOCATIONS:
        arrival_minutes = get_arrival_minutes(location, patient_type, needs_inhouse_xray)

    result = {
        "eligible": len(issues) == 0,
        "patient_classification": patient_type,
        "same_day_acute_eligible": acute_eligible,
        "care_group_apps": care_group_apps,
        "arrival_minutes_early": arrival_minutes,
        "blocking_issues": issues,
        "guidance_notes": notes,
    }
    logger.info(f"[SCHEDULING ELIGIBILITY] {result}")
    await params.result_callback(result)


async def book_appointment(params: FunctionCallParams):
    args = params.arguments
    caller_name = args.get("caller_name")
    callback_number = args.get("callback_number")
    location = (args.get("location") or "").lower().strip()
    provider_or_app = args.get("provider_or_app")
    patient_classification = args.get("patient_classification")
    visit_type = args.get("visit_type")
    requested_slot = args.get("requested_slot")
    needs_inhouse_xray = args.get("needs_inhouse_xray", False)

    # Final hard safety checks before booking
    if location not in DALLAS_LOCATIONS:
        await params.result_callback(
            {"status": "rejected", "reason": "Only Dallas locations (north_dallas, university_park, irving) are in scope."}
        )
        return

    if visit_type == "same_day_acute":
        if not is_after_acute_release():
            await params.result_callback(
                {"status": "rejected", "reason": "Same-day acute slots cannot be booked before 7:30 AM Central Time."}
            )
            return
        if location == "irving" and patient_classification == "new_patient":
            await params.result_callback(
                {"status": "rejected", "reason": "New acute patients cannot be booked at Irving due to lack of on-site X-ray."}
            )
            return

    if visit_type == "telemedicine" and patient_classification == "new_patient":
        await params.result_callback(
            {"status": "rejected", "reason": "Telemedicine is restricted to established follow-up visits only."}
        )
        return

    arrival_minutes = get_arrival_minutes(location, patient_classification, needs_inhouse_xray)
    logger.info(
        f"[APPOINTMENT BOOKED] Caller={caller_name} | Callback={callback_number} | "
        f"Provider={provider_or_app} | Location={location} | Type={visit_type} | "
        f"Slot={requested_slot} | ArriveEarly={arrival_minutes}m"
    )
    await params.result_callback(
        {
            "status": "booked",
            "location": DALLAS_LOCATIONS[location]["label"],
            "provider_or_app": provider_or_app,
            "visit_type": visit_type,
            "slot": requested_slot,
            "arrival_minutes_early": arrival_minutes,
            "requires_telemedicine_notification_case": visit_type == "telemedicine",
        }
    )


async def check_insurance_network(params: FunctionCallParams):
    payer_name = (params.arguments.get("payer_name") or "").strip()
    normalized = payer_name.lower()

    if ("medicaid" in normalized and "straight" in normalized) or normalized == "medicaid":
        logger.info(f"[INSURANCE CHECK] Payer={payer_name} | Status=NOT_ACCEPTED (Straight Medicaid)")
        await params.result_callback(
            {
                "payer": payer_name,
                "in_network": False,
                "accepted": False,
                "action": "Politely decline Straight Medicaid and offer FQHC or county clinic referral options.",
                "referral_options": STRAIGHT_MEDICAID_REFERRALS,
            }
        )
        return

    in_network = any(plan in normalized for plan in IN_NETWORK_PAYERS)
    logger.info(f"[INSURANCE CHECK] Payer={payer_name} | InNetwork={in_network}")
    await params.result_callback(
        {
            "payer": payer_name,
            "in_network": in_network,
            "accepted": in_network,
            "note": (
                "Plan appears in-network. For co-pay, deductible, or cost estimates, create a Billing bucket case. "
                "For prior authorizations or denials, live transfer to Zoe (Claims Coordinator)."
                if in_network
                else "Plan not found in standard in-network list. Offer to create a Billing bucket case to verify benefits."
            ),
        }
    )


# ---------------------------------------------------------------------------
# LLM Tool Schemas (Pipecat FunctionSchema / ToolsSchema)
# ---------------------------------------------------------------------------

tools = ToolsSchema(
    standard_tools=[
        FunctionSchema(
            name="emergency_override",
            description=(
                "Immediately trigger emergency red-flag protocol when caller reports chest pain/shortness of breath, "
                "uncontrolled bleeding/open fracture, loss of sensation or cold/blue limb, post-surgical fever >101F, "
                "or hot swollen calf (suspected DVT). Attempts immediate live transfer to 24/7 Nurse Triage."
            ),
            properties={
                "symptom": {"type": "string", "description": "Red-flag symptom reported by the caller."},
                "caller_name": {"type": "string", "description": "Caller name if already known."},
                "call_911_immediately": {"type": "boolean", "description": "Whether caller must call 911 immediately."},
            },
            required=["symptom"],
        ),
        FunctionSchema(
            name="live_transfer",
            description=(
                "Perform an immediate live transfer to a clinic destination: nurse_triage_24_7 (post-op <=90 days or "
                "business-hours clinical symptoms), workers_comp_coordinator, personal_injury_intake, "
                "claims_coordinator_zoe (prior auths/denials), or front_desk_coordinator (third-party provider calls)."
            ),
            properties={
                "target": {
                    "type": "string",
                    "enum": [
                        "nurse_triage_24_7",
                        "workers_comp_coordinator",
                        "personal_injury_intake",
                        "claims_coordinator_zoe",
                        "front_desk_coordinator",
                    ],
                },
                "caller_name": {"type": "string"},
                "callback_number": {"type": "string"},
                "reason": {"type": "string"},
            },
            required=["target", "reason"],
        ),
        FunctionSchema(
            name="create_case",
            description=(
                "Create a structured Athena case in the appropriate clinic bucket for after-hours Work Comp/PI, "
                "after-hours clinical symptoms, medication refills, procedure scheduling, billing estimates, "
                "referrals/records/forms, telemedicine provider notifications, or vendors/sales/media."
            ),
            properties={
                "bucket": {
                    "type": "string",
                    "enum": [
                        "workers_comp_urgent",
                        "personal_injury_urgent",
                        "provider_staff",
                        "prescribing_provider_staff",
                        "procedure_scheduling",
                        "billing",
                        "referral",
                        "administrative",
                        "telemedicine_notification",
                    ],
                },
                "caller_name": {"type": "string"},
                "callback_number": {"type": "string"},
                "summary": {"type": "string"},
                "priority": {"type": "string", "enum": ["standard", "urgent"]},
                "provider_name": {"type": "string"},
                "days_medication_remaining": {"type": "integer"},
                "volunteered_deadline": {"type": "string"},
            },
            required=["bucket", "caller_name", "callback_number", "summary"],
        ),
        FunctionSchema(
            name="check_scheduling_eligibility",
            description=(
                "Validate Pivot Point Orthopedics scheduling rules: 36-month lookback classification, age >=12, "
                "provider clinical fit, spine 6-month imaging rule, same-day acute criteria, Irving X-ray restriction, "
                "APP care group continuity, telemedicine eligibility, and arrival time."
            ),
            properties={
                "location": {
                    "type": "string",
                    "description": "Preferred location: north_dallas, university_park, irving, or other.",
                },
                "patient_age": {"type": "integer"},
                "last_visit_months_ago": {
                    "type": "integer",
                    "description": "Months since last visit at any Dallas Pivot Point location (omit if never seen).",
                },
                "same_body_part": {"type": "boolean"},
                "body_part_or_condition": {"type": "string"},
                "requested_provider": {"type": "string"},
                "prior_app": {"type": "string"},
                "wants_same_day_acute": {"type": "boolean"},
                "injury_onset_days": {"type": "integer"},
                "has_functional_deficit": {"type": "boolean"},
                "has_recent_spine_imaging": {"type": "boolean"},
                "wants_telemedicine": {"type": "boolean"},
                "needs_inhouse_xray": {"type": "boolean"},
                "is_historic_bumberger_hip_patient": {"type": "boolean"},
            },
            required=["body_part_or_condition"],
        ),
        FunctionSchema(
            name="book_appointment",
            description="Book an eligible appointment after check_scheduling_eligibility passes and caller confirms details.",
            properties={
                "caller_name": {"type": "string"},
                "callback_number": {"type": "string"},
                "location": {"type": "string", "enum": ["north_dallas", "university_park", "irving"]},
                "provider_or_app": {"type": "string"},
                "patient_classification": {
                    "type": "string",
                    "enum": ["new_patient", "established_followup", "evaluation"],
                },
                "visit_type": {
                    "type": "string",
                    "enum": ["standard", "same_day_acute", "telemedicine"],
                },
                "requested_slot": {"type": "string"},
                "needs_inhouse_xray": {"type": "boolean"},
            },
            required=[
                "caller_name",
                "callback_number",
                "location",
                "provider_or_app",
                "patient_classification",
                "visit_type",
                "requested_slot",
            ],
        ),
        FunctionSchema(
            name="check_insurance_network",
            description="Check whether an insurance payer is in-network and handle Straight Medicaid exclusions.",
            properties={
                "payer_name": {"type": "string", "description": "Name of the caller's insurance plan."},
            },
            required=["payer_name"],
        ),
    ]
)


# ---------------------------------------------------------------------------
# Pipecat Pipeline Setup (Gemini Live All-in-One Speech-to-Speech)
# ---------------------------------------------------------------------------

transport_params = {
    "webrtc": lambda: TransportParams(
        audio_in_enabled=True,
        audio_out_enabled=True,
        vad_analyzer=SileroVADAnalyzer(params=VADParams(confidence=0.7, stop_secs=0.6)),
    )
}


async def bot(runner_args: RunnerArguments):
    transport = await create_transport(runner_args, transport_params)

    system_prompt = build_system_prompt()

    llm = GeminiLiveLLMService(
        api_key=os.getenv("GEMINI_API_KEY"),
        model="gemini-2.5-flash-native-audio-preview-12-2025",
        voice_id="Kore",
        system_instruction=system_prompt,
        tools=tools,
    )

    llm.register_function("emergency_override", emergency_override)
    llm.register_function("live_transfer", live_transfer)
    llm.register_function("create_case", create_case)
    llm.register_function("check_scheduling_eligibility", check_scheduling_eligibility)
    llm.register_function("book_appointment", book_appointment)
    llm.register_function("check_insurance_network", check_insurance_network)

    context = LLMContext(
        messages=[
            {
                "role": "user",
                "content": "The caller just connected. Deliver your opening greeting now and wait for their response.",
            }
        ],
    )
    user_aggregator, assistant_aggregator = LLMContextAggregatorPair(context)

    pipeline = Pipeline(
        [
            transport.input(),
            user_aggregator,
            llm,
            transport.output(),
            assistant_aggregator,
        ]
    )

    task = PipelineTask(
        pipeline,
        params=PipelineParams(
            allow_interruptions=True,
            enable_metrics=True,
        ),
    )

    @transport.event_handler("on_client_connected")
    async def on_client_connected(transport, client):
        await task.queue_frames([LLMRunFrame()])

    runner = PipelineRunner(handle_sigint=runner_args.handle_sigint)
    await runner.run(task)


if __name__ == "__main__":
    from pipecat.runner.run import main

    main()