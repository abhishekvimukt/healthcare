# main.py
from typing import List, Optional, Dict, Any
from fastapi import FastAPI
from pydantic import BaseModel

# your existing doctor agent (synchronous function)
from doctor_agent import run_doctor_agent

# Emergency queue router and core system (local files)
from queue_router import router as queue_router
from hospital_system import HospitalQueueSystem

# Try to import rag_integration if you created it under a 'core' package;
# if not present we ignore it (startup will still work).
try:
    from core import rag_integration  # optional
    _HAS_RAG = True
except Exception:
    rag_integration = None
    _HAS_RAG = False


app = FastAPI(title="ANTZ Backend — Healthcare + Emergency Queue")

# ===== Startup wiring: attach HospitalQueueSystem and optional RAG hook =====
@app.on_event("startup")
async def startup():
    # create in-memory system and attach it to app.state
    app.state.hospital_system = HospitalQueueSystem(total_beds=10, bed_types={"General": 10})

    # attach RAG hook if available
    if _HAS_RAG and hasattr(rag_integration, "rag_on_new_patient"):
        app.state.rag_on_new_patient = rag_integration.rag_on_new_patient
    else:
        # ensure key exists to avoid attribute errors in routers
        app.state.rag_on_new_patient = None


# Include the emergency queue router
app.include_router(queue_router)


# -------------------- Pydantic models and RAG endpoint --------------------
class DocChunk(BaseModel):
    name: str
    doc_id: str
    specialization: str
    description: str
    location: str
    tags: Optional[List[str]] = None
    source_id: Optional[str] = None
    chunk: Optional[str] = None
    additional_info: Optional[Dict[str, Any]] = None


class QueryPayload(BaseModel):
    query: str
    user_location: Optional[str] = None
    preferred_specialization: Optional[str] = None
    is_emergency: Optional[bool] = False
    mode: Optional[str] = "normal"   # normal | telemedicine | discovery
    retrieved_documents: Optional[List[DocChunk]] = None


@app.post("/recommend")
def recommend(payload: QueryPayload):
    """
    Main endpoint for doctor recommendations.
    Converts Pydantic models to plain dicts and calls your doctor agent.
    """
    data = payload.dict()
    if data.get("retrieved_documents"):
        # convert Pydantic models to plain dicts
        data["retrieved_documents"] = [d.dict() for d in payload.retrieved_documents]

    # run_doctor_agent is synchronous — if it becomes blocking you can run it in a thread executor
    response = run_doctor_agent(data)
    return response
