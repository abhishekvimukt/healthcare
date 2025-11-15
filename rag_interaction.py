# rag_integration.py
import asyncio
from doctor_agent import run_doctor_agent  # your sync function

async def rag_on_new_patient(patient):
    """
    Background hook called when a new patient arrives.
    Runs your doctor agent in a thread to avoid blocking the event loop.
    """
    data = {
        "query": getattr(patient, "reason", "") or "",
        "user_location": getattr(patient, "assigned_bed", None) and getattr(patient.assigned_bed, "bed_id", "") or "",
        "preferred_specialization": "",  # fill if you collect it from patient
        "is_emergency": False,
        "mode": "normal"
    }
    loop = asyncio.get_running_loop()
    try:
        result = await loop.run_in_executor(None, run_doctor_agent, data)
        # TODO: persist or publish result (DB or broadcast)
        print("RAG result for", getattr(patient, "patient_id", None), ":", result)
    except Exception as e:
        print("Error in rag_on_new_patient:", e)
