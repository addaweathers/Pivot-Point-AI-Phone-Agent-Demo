# AI Phone Demo - Pivot Point Orthopedics

A browser-based AI voice receptionist demo built in Python using Pipecat and the Google Gemini Live API (`GeminiLiveLLMService`). This application simulates a front-desk phone agent for Pivot Point Orthopedics (Dallas locations), demonstrating real-time conversational routing, emergency triage escalation, and provider-specific appointment scheduling constraints.

## Repository Structure

```text
Pivot-Point-AI-Phone-Agent-Demo/
├── .vscode/            # Local editor configuration
├── .gitignore          # Excludes .env, .venv/, and Python cache artifacts
├── main.py             # Pipecat voice pipeline, WebRTC runner, and clinic routing logic
└── requirements.txt    # Required Python dependencies
```

---

## Key Capabilities & Clinic Constraints

The voice agent enforces Pivot Point Orthopedics' operational and clinical scheduling rules during live browser-based calls:

* **Emergency & Acute Triage:** Immediately escalates red-flag symptoms (such as a hot, swollen calf) to the 24/7 Nurse Triage Line or 911 rather than booking a routine visit.
* **Provider & Specialty Routing:**
  * Routes pediatric/adolescent sports injuries (ages 12–18, such as a 14-year-old football arm injury) to Dr. Marcus Bennett, enforcing minimum age rules (under-12s unseen) and parent/guardian presence requirements.
  * Routes chronic knee and hip replacement evaluations to Dr. York (avoiding Dr. Bumberger, same-day slots, or unsupported imaging sites).
* **Facility & Imaging Rules:** Verifies new-patient status across Dallas locations and directs 7-day injuries requiring X-rays exclusively to supported imaging clinics (North Dallas or University Park, excluding Irving).
* **Administrative & Non-Clinical Boundaries:** Withholds medical diagnoses or history disclosures, routes legal inquiries directly to prevent hold delays, and logs structured cases for surgery scheduling or Front Desk Coordinator follow-up.

---

## Prerequisites

* Python 3.10+
* A Google Gemini API Key with access to the Gemini Live multimodal API
* Headphones with a microphone (recommended to prevent audio feedback loops during browser WebRTC sessions)

---

## Setup & Installation

1. **Clone the repository:**

   ```bash
   git clone https://github.com/addaweathers/Pivot-Point-AI-Phone-Agent-Demo.git
   cd Pivot-Point-AI-Phone-Agent-Demo
   ```

2. **Create and activate a virtual environment:**

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

3. **Install required dependencies:**

   ```bash
   pip install -r requirements.txt
   ```

4. **Configure your environment variable:**

   Create a `.env` file in the root directory (ignored by Git via `.gitignore`) and add your Gemini API key:

   ```env
   GEMINI_API_KEY=your_gemini_api_key_here
   ```

---

## Running the Browser Phone Demo

1. **Start the Pipecat WebRTC server:**

   ```bash
   python main.py
   ```

2. **Connect via browser:**

   Open the local URL displayed in your terminal (typically `http://localhost:7860`), allow microphone permissions when prompted, and click **Connect** to begin a live voice call with the Pivot Point Orthopedics receptionist.
