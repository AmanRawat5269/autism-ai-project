print("🔄 Starting LangChain LLM Explainer (Stable)...")

import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline

from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableSequence
from langchain_huggingface import HuggingFacePipeline

# ---------------- CONFIG ----------------
MODEL_NAME = "google/flan-t5-large"
DEVICE = 0 if torch.cuda.is_available() else -1
# ---------------------------------------

print("📦 Loading Hugging Face model...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)

hf_pipeline = pipeline(
    task="text2text-generation",
    model=model,
    tokenizer=tokenizer,
    max_length=220,
    do_sample=True,
    temperature=0.9,
    top_p=0.95,
    device=DEVICE
)

llm = HuggingFacePipeline(pipeline=hf_pipeline)

print("✅ Model loaded successfully!")

# ---------------- PROMPT TEMPLATE ----------------
prompt = PromptTemplate(
    input_variables=["avg_score", "disengaged_pct", "risk_level"],
    template="""
Task:
Explain a child's attention and engagement behavior to parents using simple, calm, and supportive language.

Context:
- Average engagement score: {avg_score} out of 100
- Disengaged time: {disengaged_pct} percent
- Attention category: {risk_level}

Guidelines:
- Describe how often attention was maintained or lost
- Explain what this behavior might look like in daily activities
- Use non-judgmental and reassuring language
- Do not diagnose or mention disorders
- Do not use medical or clinical terms

Answer:
"""
)

# ---------------- RUNNABLE CHAIN ----------------
chain = RunnableSequence(prompt, llm)

def generate_llm_explanation(avg_score, disengaged_pct, risk_level):
    explanation = chain.invoke({
        "avg_score": avg_score,
        "disengaged_pct": disengaged_pct,
        "risk_level": risk_level
    })

    # -------- LLM SCORE (0–100) --------
    if risk_level == "LOW":
        llm_score = min(100, avg_score + 5)
    elif risk_level == "MODERATE":
        llm_score = avg_score
    else:
        llm_score = max(0, avg_score - 10)

    return explanation.strip(), llm_score


# ---------------- TEST RUN ----------------
if __name__ == "__main__":
    print("🧪 Running test example...\n")

    explanation, score = generate_llm_explanation(
        avg_score=30,
        disengaged_pct=69.04,
        risk_level="HIGH"
    )

    print("===== LLM EXPLANATION =====\n")
    print(explanation)
    print("\nLLM Behavioral Score:", score, "/100")
