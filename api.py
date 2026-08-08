from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import uvicorn
import uuid

# Tumhare existing main.py se sahi functions import kar rahe hain
from main import build_graph
from intelligence import detect_language, detect_intent

app = FastAPI()

# CORS allow kar rahe hain (Frontend ko block na kare isliye)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Server start hote hi TO-MoE ka brain (Graph) load karenge
print("Loading TO-MoE Graph for API...")
to_moe_graph = build_graph()
print("Graph Loaded Successfully!")

# API ke request ka structure
class ChatRequest(BaseModel):
    message: str

@app.get("/")
def home():
    return {"status": "Online", "message": "TO-MoE API is running smoothly!"}

@app.post("/chat")
def chat_endpoint(req: ChatRequest):
    user_input = req.message.strip()
    
    if not user_input:
        return {"answer": "Message cannot be empty."}

    # Language aur intent detect karo
    lang = detect_language(user_input)
    intent = detect_intent(user_input)

    # Tumhare GraphState ko crash se bachane ke liye pura default state pass karenge
    initial_state = {
        "user_input": user_input,
        "original_user_input": user_input,
        "detected_language": lang,
        "detected_intent": intent,
        "conversation_history": [],  
        "session_context": "",
        "session_summary": "",
        "deep_history_summary": "",
        "profile_context": "",
        "key_value_entities": {},
        "runtime_context_header": "",
        "archive_context": "",
        "context_update_notice": "",
        "semantic_cache_hit": {},
        "maybe_important_context": "",
        "micro_anchor_gate": False,
        "micro_anchor_summary": "",
        "affirmative_trigger_guard": False,
        "affirmative_parent_tier": "",
        "affirmative_parent_summary": "",
        "capability_guard": {},
        "is_followup": False,
        "response_style": "medium",
        "difficulty_score": 0.0,
        "loop_depth": 1,
        "memory_context": "",
        "active_expert": "",
        "reasoning_traces": [],
        "final_output": "",
        "was_fallback": False,
        "domain_context": "",
        "request_id": f"req_{uuid.uuid4().hex[:12]}",
        "is_quarantined": True,
        "routing_debug": {},
        "route_feedback": {},
        "user_feedback_signal": "",
        "debug_enabled": False,
        "pasted_log_detected": False,
        "seamless_mode": True,
    }

    try:
        # TO-MoE ko call karo
        final_state = to_moe_graph.invoke(initial_state)
        
        # Jawab aur expert nikal lo
        answer = final_state.get("final_output", "No answer generated.")
        expert = final_state.get("active_expert", "unknown")
        
        return {
            "answer": answer,
            "expert_used": expert
        }
    except Exception as e:
        return {"answer": f"Backend Error: {str(e)}", "expert_used": "error"}

if __name__ == "__main__":
    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=True)