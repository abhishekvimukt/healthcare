# knowledge_base.py
"""
Simple in-memory knowledge base of doctors.

Every doc MUST have: name, doc_id, specialization, description, location.
"""

DOCTORS = [
    {
        "name": "Dr. Arjun Sharma",
        "doc_id": "DOC143",
        "specialization": "Cardiologist",
        "description": "MBBS, MD Cardiology, 15 years experience",
        "location": "Bandra, Mumbai",
        "additional_info": {},
        "tags": ["senior"],
        "source_id": "HOSP1",
        "chunk": "full"
    },
    {
        "name": "Dr. Neha Rao",
        "doc_id": "DOC200",
        "specialization": "Cardiologist",
        "description": "MBBS, 5 years experience",
        "location": "Andheri, Mumbai",
        "additional_info": {"telemedicine_enabled": True},
        "tags": ["telemedicine"],
        "source_id": "HOSP2",
        "chunk": "full"
    },
    {
        "name": "Dr. Priya Menon",
        "doc_id": "DOC301",
        "specialization": "Pediatrician",
        "description": "MBBS, MD Pediatrics, 8 years experience",
        "location": "Bandra, Mumbai",
        "additional_info": {},
        "tags": ["paediatrics"],
        "source_id": "HOSP3",
        "chunk": "full"
    }
]


def get_all_doctors():
    """Return the full list of doctor documents."""
    return DOCTORS
