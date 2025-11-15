# queue_router.py
from fastapi import APIRouter, FastAPI, WebSocket, WebSocketDisconnect, Request, HTTPException
from pydantic import BaseModel
from typing import Optional
import asyncio

from hospital_system import HospitalQueueSystem, Patient  # adjust import if needed
# If your HospitalQueueSystem exports a Patient dataclass, import it; or use simple dicts.

router = APIRouter(prefix="/emergency", tags=["emergency"])

# simple pydantic model
class PatientIn(BaseModel):
    patient_id: str
    name: str
    priority: str  # "CRITICAL"|"SERIOUS"|"ROUTINE"
    reason: str
    length_of_stay_hours: Optional[int] = 24

# A tiny websocket broadcaster for dev (single process)
class ConnectionManager:
    def __init__(self):
        self.active = []

    async def connect(self, ws: WebSocket):
        await ws.accept()
        self.active.append(ws)

    def disconnect(self, ws: WebSocket):
        if ws in self.active:
            self.active.remove(ws)

    async def broadcast(self, msg: dict):
        for ws in list(self.active):
            try:
                await ws.send_json(msg)
            except:
                self.disconnect(ws)

manager = ConnectionManager()

@router.post("/patients")
async def add_patient(payload: PatientIn, request: Request):
    app: FastAPI = request.app
    system: HospitalQueueSystem = app.state.hospital_system

    # convert priority string -> PriorityLevel enum used inside your system
    from hospital_system import PriorityLevel
    pri = PriorityLevel[payload.priority.upper()]

    patient = system.add_patient(
        patient_id=payload.patient_id,
        name=payload.name,
        priority=pri,
        reason=payload.reason,
        length_of_stay_hours=payload.length_of_stay_hours
    )

    # schedule RAG background task if available
    try:
        # app.state.rag_on_new_patient must be set in main.py startup
        asyncio.create_task(app.state.rag_on_new_patient(patient))
    except Exception:
        pass

    # notify UI
    await manager.broadcast({"event":"patient_added","patient_id":patient.patient_id,"assigned_bed": getattr(patient.assigned_bed,'bed_id',None)})
    return {"ok": True, "patient_id": patient.patient_id, "assigned_bed": getattr(patient.assigned_bed,'bed_id',None)}

@router.post("/patients/{patient_id}/discharge")
async def discharge(patient_id: str, request: Request):
    app: FastAPI = request.app
    system: HospitalQueueSystem = app.state.hospital_system
    ok = system.discharge_patient(patient_id)
    if not ok:
        raise HTTPException(status_code=404, detail="not found or not assigned")
    await manager.broadcast({"event":"patient_discharged","patient_id":patient_id})
    return {"ok": True}

@router.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    await manager.connect(ws)
    try:
        while True:
            await ws.receive_text()  # keep alive
    except WebSocketDisconnect:
        manager.disconnect(ws)
