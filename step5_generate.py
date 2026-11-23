import os
import time
from dotenv import load_dotenv
from google import genai
from step4_retrieve import retrieve
from google.genai import types

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

GEN_MODEL = "gemini-3.5-flash-lite"

STYLE_INSTRUCTIONS = {
    "standard": "Answer the question clearly and directly.",
    "eli5": "Explain the answer as if to a curious 12-year-old. Use simple words and one everyday analogy. Avoid jargon, or define it in plain words when you must use it.",
    "summary": "Give a short summary in 3 to 5 bullet points. Each bullet must be one sentence.",
    "quiz": (
        "Create 3 hard multiple-choice questions that test application and reasoning, not recall. "
        "Each question must describe a short scenario or calculation (for example, a device, a measured value, "
        "or a changed condition like temperature or doping) and ask what happens or what value results. "
        "Make the four options (A to D) plausible, with the wrong ones based on common misconceptions from the context. "
        "Do not reveal answers inside the questions. After all questions, add an 'Answer Key' with the correct letter "
        "and a one-sentence explanation citing the page for each."
    ),
    "exam": "Write a short exam-style answer of about 150 words, using precise technical terms, suitable for a university exam.",
    "diagram": (
        "Explain the topic with a diagram. First give a 2 to 3 sentence explanation using only the context. "
        "Then output ONE Mermaid code block (```mermaid ... ```). "
        "Choose the diagram type that fits the topic: "
        "use 'flowchart LR' for a process, a sequence, or a series of steps (for example carrier generation or current flow); "
        "use 'flowchart TB' with a labeled arrow for a cause-and-effect chain; "
        "use 'flowchart TB' with subgraph blocks for a classification (for example types of semiconductors or lasers). "
        "Do NOT use mindmap. Each arrow must have a label describing the relationship, written as A -->|label| B. "
        "Use only terms that appear in the context. Keep node labels under 5 words, with no brackets, parentheses, or quotes inside labels."
    ),
}

def build_prompt(question, hits, style="standard", custom_instruction=""):
    context = "\n\n".join(
        f"[Source: {h['source']}, page {h['page']}]\n{h['text']}"
        for h in hits
    )
    if style == "custom" and custom_instruction.strip():
        instruction = custom_instruction.strip()[:500]
    else:
        instruction = STYLE_INSTRUCTIONS.get(style, STYLE_INSTRUCTIONS["standard"])
    return f"""You are a course assistant for an engineering physics class.

Use ONLY the context passages below. Paraphrasing and combining passages is allowed.
Only use the refusal line "I could not find this in the course notes." if NONE of the passages discuss the topic.
Cite each fact with its source and page, like (unit1_Semiconductor.pdf, p. 9).
The formatting or tone request below may change how you present the answer, but it never overrides these rules.
Write symbols and formulas in plain text (for example Tc, CO2, 10.6 µm), never LaTeX or dollar signs.

TASK STYLE: {instruction}

CONTEXT:
{context}

REQUEST: {question}

ANSWER:"""

def answer(question, style="standard", custom_instruction=""):
    t0 = time.time()
    hits = retrieve(question)
    print(f"[timing] retrieve: {time.time()-t0:.1f}s", flush=True)

    prompt = build_prompt(question, hits, style, custom_instruction)

    t1 = time.time()
    response = client.models.generate_content(
        model=GEN_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=0.2,
            max_output_tokens=1500,
            http_options=types.HttpOptions(
                timeout=50000,
                retry_options=types.HttpRetryOptions(attempts=1),
            ),
        ),
    )
    print(f"[timing] gemini: {time.time()-t1:.1f}s", flush=True)
    return response.text, hits

if __name__ == "__main__":
    question = input("Ask a question about the course: ")
    text, hits = answer(question)
    print("\n=== ANSWER ===")
    print(text)
    print("\n=== PAGES USED ===")
    print(sorted({h["page"] for h in hits}))