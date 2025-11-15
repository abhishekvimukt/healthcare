# hospital_system.py
from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import Enum
from typing import Optional, List, Dict, Tuple
import heapq
import itertools


# -------------------- Priority Levels --------------------
class PriorityLevel(Enum):
    CRITICAL = 1
    SERIOUS = 2
    ROUTINE = 3


# -------------------- Patient Dataclass --------------------
@dataclass
class Patient:
    patient_id: str
    name: str
    priority: PriorityLevel
    arrival_time: datetime
    reason: str
    assigned_bed: Optional['Bed'] = None


# -------------------- Bed Dataclass --------------------
@dataclass
class Bed:
    bed_id: str
    bed_type: str
    is_occupied: bool = False
    current_patient: Optional[Patient] = None
    expected_discharge_time: Optional[datetime] = None


# -------------------- Emergency Queue Core --------------------
class HospitalQueueSystem:
    """
    In-memory queue + bed management system.
    Supports:
      - Add patient
      - Allocate bed immediately (if available)
      - Queue patient (priority + FIFO)
      - Discharge patient
      - Auto allocate next waiting patient
      - Predict wait times
      - Snapshots for UI
    """

    def __init__(self, total_beds: int, bed_types: Dict[str, int] = None):
        self.total_beds = total_beds
        self.current_time = datetime.now()

        # All beds
        self.beds: Dict[str, Bed] = {}

        # Min-heap: free beds → (counter, bed_id, Bed)
        self.available_beds_heap: List[Tuple[int, str, Bed]] = []

        # Min-heap: occupied beds → (expected_discharge_time, counter, Bed)
        self.occupied_beds_heap: List[Tuple[datetime, int, Bed]] = []

        if bed_types is None:
            bed_types = {"General": total_beds}

        # internal counters
        self._bed_counter = itertools.count(1)
        self._patient_counter = itertools.count(1)
        self._occupied_counter = itertools.count(1)

        # Initialize beds
        for bed_type, count in bed_types.items():
            for i in range(count):
                bid = f"{bed_type}BED{i+1}"
                bed = Bed(bed_id=bid, bed_type=bed_type)
                self.beds[bid] = bed
                heapq.heappush(self.available_beds_heap, (next(self._bed_counter), bid, bed))

        # Waiting queue: priority + FIFO
        self.waiting_queue: List[Tuple[int, float, int, Patient]] = []

        self.patient_records: Dict[str, Patient] = {}

        # Stats
        self.total_patients_treated = 0
        self.total_wait_time_hours = 0.0
        self.discharge_history: List[Dict] = []


    # -------------------- Add Patient --------------------
    def add_patient(self, patient_id: str, name: str, priority: PriorityLevel,
                    reason: str, length_of_stay_hours: int = 24) -> Patient:

        patient = Patient(
            patient_id=patient_id,
            name=name,
            priority=priority,
            arrival_time=self.current_time,
            reason=reason
        )

        self.patient_records[patient_id] = patient

        # If bed available → allocate immediately
        if self.available_beds_heap:
            self._allocate_bed_to_patient(patient, length_of_stay_hours)
        else:
            # Queue the patient
            heapq.heappush(self.waiting_queue, (
                priority.value,
                patient.arrival_time.timestamp(),
                next(self._patient_counter),
                patient
            ))

        return patient


    # -------------------- Allocate Bed --------------------
    def _allocate_bed_to_patient(self, patient: Patient, length_of_stay_hours: int = 24):
        if not self.available_beds_heap:
            # fallback: push into waiting queue
            heapq.heappush(self.waiting_queue, (
                patient.priority.value,
                patient.arrival_time.timestamp(),
                next(self._patient_counter),
                patient
            ))
            return False

        _, bed_id, bed = heapq.heappop(self.available_beds_heap)

        bed.is_occupied = True
        bed.current_patient = patient
        bed.expected_discharge_time = self.current_time + timedelta(hours=length_of_stay_hours)

        patient.assigned_bed = bed

        heapq.heappush(self.occupied_beds_heap, (
            bed.expected_discharge_time,
            next(self._occupied_counter),
            bed
        ))

        return True


    # -------------------- Discharge Patient --------------------
    def discharge_patient(self, patient_id: str) -> bool:
        if patient_id not in self.patient_records:
            return False

        patient = self.patient_records[patient_id]
        if not patient.assigned_bed:
            return False

        bed = patient.assigned_bed
        wait_hours = (self.current_time - patient.arrival_time).total_seconds() / 3600

        # Save discharge info
        self.discharge_history.append({
            "patient_id": patient.patient_id,
            "name": patient.name,
            "bed_id": bed.bed_id,
            "arrival_time": patient.arrival_time,
            "discharge_time": self.current_time,
            "wait_hours": wait_hours
        })

        # Free bed
        bed.is_occupied = False
        bed.current_patient = None
        bed.expected_discharge_time = None

        heapq.heappush(self.available_beds_heap, (
            next(self._bed_counter),
            bed.bed_id,
            bed
        ))

        self.total_patients_treated += 1
        self.total_wait_time_hours += wait_hours

        patient.assigned_bed = None

        # Allocate next patient from queue
        self._process_waiting_queue()
        return True


    # -------------------- Process Waiting Queue --------------------
    def _process_waiting_queue(self):
        while self.waiting_queue and self.available_beds_heap:
            _, _, _, patient = heapq.heappop(self.waiting_queue)
            self._allocate_bed_to_patient(patient)


    # -------------------- Utility --------------------
    def view_queue_snapshot(self) -> List[Dict]:
        """Used by API to show queue state."""
        snapshot = sorted(self.waiting_queue)
        result = []
        for _, arrival_ts, _, p in snapshot:
            result.append({
                "patient_id": p.patient_id,
                "name": p.name,
                "priority": p.priority.name,
                "reason": p.reason,
                "arrival_time": datetime.fromtimestamp(arrival_ts).isoformat(),
                "assigned_bed": p.assigned_bed.bed_id if p.assigned_bed else None
            })
        return result


    def view_beds_snapshot(self) -> List[Dict]:
        """Used by API to show bed state."""
        out = []
        for bed in self.beds.values():
            out.append({
                "bed_id": bed.bed_id,
                "type": bed.bed_type,
                "occupied": bed.is_occupied,
                "current_patient": bed.current_patient.name if bed.current_patient else None,
                "expected_discharge_time": bed.expected_discharge_time.isoformat() if bed.expected_discharge_time else None
            })
        return out
