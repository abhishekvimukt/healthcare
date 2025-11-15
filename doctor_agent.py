# doctor_agent.py
"""
Doctor recommendation agent: deterministic rules + ranking.
Follows the spec:
- Only uses retrieved docs (from retriever or provided upstream)
- Intent classification: emergency_triage / telemedicine_request / doctor_filter / doctor_recommendation / unknown
- Ranking: specialization > location proximity > experience > text similarity
- Output: EXACT JSON schema required by the spec
"""

from typing import List, Dict, Any
import re

from retriever import retrieve_similar_docs

EMERGENCY_KEYWORDS = {"emergency", "urgent", "immediate", "asap", "chest pain", "severe", "collapse"}


# --- helper functions ---

def normalize_text(s: str) -> str:
    return (s or "").strip().lower()


def exact_specialization_match(doc_spec: str, user_spec: str) -> bool:
    if not user_spec:
        return False
    return normalize_text(user_spec) in normalize_text(doc_spec)


def location_score_simple(doc_loc: str, user_loc: str) -> float:
    """
    Deterministic location proximity score:
      exact match => 1.0
      substring (area contained) => 0.8
      same trailing token (city/state) => 0.5
      else => 0.0
    """
    if not user_loc or not doc_loc:
        return 0.0
    dl = normalize_text(doc_loc)
    ul = normalize_text(user_loc)
    if dl == ul:
        return 1.0
    if ul in dl or dl in ul:
        return 0.8
    if dl.split(",")[-1].strip() == ul.split(",")[-1].strip():
        return 0.5
    return 0.0


def parse_years_experience(description: str) -> float:
    desc = normalize_text(description)
    m = re.search(r"(\d{1,2})\s+years", desc)
    if m:
        return float(m.group(1))
    # conservative fallback when not present
    return 2.0


def normalize_cosine(sim: float) -> float:
    # map [-1,1] -> [0,1]
    return max(0.0, min(1.0, (sim + 1.0) / 2.0))


def is_emergency_query(query: str, flag: bool) -> bool:
    if flag:
        return True
    q = normalize_text(query)
    return any(kw in q for kw in EMERGENCY_KEYWORDS)


def compute_final_score(doc: Dict[str, Any],
                        sim: float,
                        user_loc: str,
                        user_spec: str,
                        is_emergency: bool) -> float:
    """
    Deterministic weighted formula:
      final = 0.45*spec + 0.25*loc + 0.20*exp + 0.10*text
    """
    spec_score = 1.0 if (
        exact_specialization_match(doc.get("specialization", ""), user_spec)
        or any(user_spec and user_spec.lower() in str(t).lower() for t in doc.get("tags", []))
    ) else 0.0

    loc_score = location_score_simple(doc.get("location", ""), user_loc)
    if is_emergency:
        # prioritise proximity for emergency
        loc_score = min(1.0, loc_score * 1.5)

    years = parse_years_experience(doc.get("description", ""))
    exp_score = min(1.0, years / 30.0)

    text_score = normalize_cosine(sim)

    final = 0.45 * spec_score + 0.25 * loc_score + 0.20 * exp_score + 0.10 * text_score
    return round(final, 6)


# --- main agent function ---

def run_doctor_agent(payload: Dict[str, Any]) -> Dict[str, Any]:
    """
    payload structure:
    {
      "query": "<user query>",
      "user_location": "<city/area/pincode>",
      "preferred_specialization": "<optional>",
      "is_emergency": <true|false>,
      "mode": "normal|telemedicine|discovery",
      "retrieved_documents": [optional upstream docs]
    }

    The returned JSON strictly follows the required schema.
    """
    query = payload.get("query", "")
    user_loc = payload.get("user_location", "") or ""
    user_spec = payload.get("preferred_specialization", "") or ""
    mode = payload.get("mode", "normal") or "normal"
    is_em = is_emergency_query(query, payload.get("is_emergency", False))

    # Intent classification
    if is_em:
        intent = "emergency_triage"
    elif mode == "telemedicine":
        intent = "telemedicine_request"
    elif user_spec or user_loc:
        intent = "doctor_filter"
    else:
        intent = "doctor_recommendation"

    # Get retrieved docs: use upstream if provided else local retriever
    if payload.get("retrieved_documents"):
        upstream_docs = payload["retrieved_documents"]
        retrieved = []
        # Upstream docs likely are raw doc dicts; attach score=0.0 as placeholder
        for d in upstream_docs:
            retrieved.append({"doc_id": d.get("doc_id", ""), "score": 0.0, "doc": d})
    else:
        retrieved = retrieve_similar_docs(query, k=10)

    # Telemedicine filter
    fallback = False
    docs = [r["doc"] for r in retrieved]
    if mode == "telemedicine":
        tele_docs = [
            d for d in docs
            if any(str(t).lower() == "telemedicine" for t in d.get("tags", []))
            or d.get("additional_info", {}).get("telemedicine_enabled") is True
        ]
        if tele_docs:
            docs = tele_docs
            # recompute retrieved filtered to docs (preserve similarity when present)
            retrieved = [r for r in retrieved if r["doc"] in docs]
        else:
            fallback = True  # no telemedicine docs found -> will fallback later

    # Scoring & ranking
    scored: List[tuple] = []
    for r in retrieved:
        d = r["doc"]
        if d not in docs:
            continue
        sim = r.get("score", -1.0)
        score = compute_final_score(d, sim, user_loc, user_spec, is_em)
        scored.append((score, d, sim))

    # sort by score desc; tiebreak by doc_id lexicographic
    scored.sort(key=lambda x: (-x[0], x[1].get("doc_id", "")))

    topk = scored[:3]
    recommended: List[Dict[str, Any]] = []

    for score, d, sim in topk:
        reasons = []
        if exact_specialization_match(d.get("specialization", ""), user_spec):
            reasons.append("Exact specialization match")
        if location_score_simple(d.get("location", ""), user_loc) >= 0.8:
            reasons.append("Near user location")
        yrs = parse_years_experience(d.get("description", ""))
        if yrs >= 1:
            reasons.append(f"{int(yrs)} years experience")
        else:
            reasons.append("Experience not specified")

        recommended.append({
            "name": d.get("name", ""),
            "doc_id": d.get("doc_id", ""),
            "specialization": d.get("specialization", ""),
            "location": d.get("location", ""),
            "match_reason": "; ".join(reasons)
        })

    if not recommended:
        return {
            "intent": "unknown",
            "recommended_doctors": [],
            "reasoning": "No matching doctors found in retrieved documents.",
            "next_steps": "Ask user to refine filters (location or specialization)."
        }

    reasoning = "Results computed deterministically from retrieved documents and ranking rules (specialization>location>experience>text)."
    if is_em:
        reasoning += " Emergency detected; prioritizing proximity."
    if mode == "telemedicine" and fallback:
        reasoning += " Telemedicine requested but no telemedicine-tagged doctors found; fallback to nearest specialists."

    next_steps = "Ask user preferred time for appointment or forward to booking agent with chosen doc_id."

    return {
        "intent": intent,
        "recommended_doctors": recommended,
        "reasoning": reasoning,
        "next_steps": next_steps
    }
