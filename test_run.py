# test_run.py
import json
from doctor_agent import run_doctor_agent

# Example payloads to test different modes
payloads = [
    {
        "query": "Suggest a cardiologist near Bandra for chest pain",
        "user_location": "Bandra, Mumbai",
        "preferred_specialization": "Cardiologist",
        "is_emergency": False,
        "mode": "normal"
    },
    {
        "query": "I need urgent help, severe chest pain",
        "user_location": "Andheri, Mumbai",
        "preferred_specialization": "Cardiologist",
        "is_emergency": True,
        "mode": "normal"
    },
    {
        "query": "I want an online pediatrician",
        "user_location": "Bandra, Mumbai",
        "preferred_specialization": "Pediatrician",
        "is_emergency": False,
        "mode": "telemedicine"
    },
    {
        "query": "Find me a dermatologist in Mumbai",
        "user_location": "Mumbai, Maharashtra",
        "preferred_specialization": "Dermatologist",
        "is_emergency": False,
        "mode": "normal"
    }
]

def pretty_print(resp):
    print(json.dumps(resp, indent=2, ensure_ascii=False))

if __name__ == "__main__":
    for p in payloads:
        print("\n---\nPayload:")
        print(json.dumps(p, indent=2, ensure_ascii=False))
        resp = run_doctor_agent(p)
        print("\nResponse:")
        pretty_print(resp)
