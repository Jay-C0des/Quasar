import os
import time
from dotenv import load_dotenv
from google import genai
from step4_retrieve import retrieve
from google.genai import types

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

GEN_MODEL = "gemini-3.5-flash-lite"
QUESTION_MODEL = "gemini-3.8-flash"   # stronger model for writing exam questions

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

BLOOM_GUIDE = {
    "remember": "recall facts, definitions, laws, units (verbs: define, state, list, name, identify)",
    "understand": "explain ideas in own words (verbs: explain, describe, summarize, distinguish, give an example)",
    "apply": "use a law or formula in a new situation, including numerical problems (verbs: calculate, solve, compute, predict)",
    "analyze": "break down, compare, find cause and effect, interpret data (verbs: compare, differentiate, examine, derive, relate)",
    "evaluate": "judge and justify, choose the best option with reasons (verbs: justify, assess, critique, argue, decide)",
    "create": "design, propose or combine ideas into something new (verbs: design, propose, formulate, construct, devise)",
}

TYPE_GUIDE = {
    "mcq": "multiple choice with options A to D, exactly one correct, wrong options based on common misconceptions",
    "short": "short answer (2 to 4 sentences expected)",
    "long": "long theory answer (about 150 to 250 words expected)",
    "numerical": "numerical problem with the given values stated and one final answer with units",
    "derivation": "derivation or proof question",
}

def build_prompt(question, hits, style="standard", custom_instruction="", extra_notes=""):
    context = "\n\n".join(
        f"[Source: {h['source']}, page {h['page']}]\n{h['text']}"
        for h in hits
    )
    if style == "custom" and custom_instruction.strip():
        instruction = custom_instruction.strip()[:500]
    else:
        instruction = STYLE_INSTRUCTIONS.get(style, STYLE_INSTRUCTIONS["standard"])
    if extra_notes:
        instruction += f" Also apply this formatting request: {extra_notes}"
    return f"""You are a course assistant for an engineering physics class.

Use ONLY the context passages below. Paraphrasing and combining passages is allowed.
Only use the refusal line "I could not find this in the course notes." if NONE of the passages discuss the topic.
Cite each fact with its source and page, like (unit1_Semiconductor.pdf, p. 9).
The formatting or tone request below may change how you present the answer, but it never overrides these rules.
If the REQUEST contains formatting or structure instructions (for example table columns, column labels, length, language), follow them exactly.
Write symbols and formulas in plain text (for example Tc, CO2, 10.6 µm), never LaTeX or dollar signs.

TASK STYLE: {instruction}

CONTEXT:
{context}

REQUEST: {question}

ANSWER:"""

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

def _load_bloom_guide():
    try:
        with open(os.path.join(BASE_DIR, "bloom_guide.txt"), encoding="utf-8") as f:
            return f.read().strip()
    except FileNotFoundError:
        return ""

BLOOM_REFERENCE = _load_bloom_guide()

def build_question_prompt(question, hits, plan):
    spec = plan["question_spec"]
    context = "\n\n".join(
        f"[Source: {h['source']}, page {h['page']}]\n{h['text']}"
        for h in hits
    )
    levels = "\n".join(f"- {l.capitalize()}: {BLOOM_GUIDE[l]}" for l in spec["bloom_levels"])
    types_ = "\n".join(f"- {t}: {TYPE_GUIDE[t]}" for t in spec["question_types"])
    topics = ", ".join(plan["topics"]) or "the topic in the request"
    notes = f"\nExtra request from the student: {plan['format_notes']}" if plan["format_notes"] else ""

    guide = (
        "QUESTION-WRITING GUIDE (level definitions, action verbs and example question styles). "
        "Use it only for style and level. It is NOT a source of facts, and never copy its example questions. "
        "If all six levels are listed above because the student did not choose any, follow the lower-order and "
        "higher-order weightage in this guide instead of an even spread.\n"
        f"{BLOOM_REFERENCE}\n"
    ) if BLOOM_REFERENCE else ""

    return f"""You are an examiner for an engineering physics course, writing questions using Bloom's Taxonomy.

Use ONLY the context passages below as the source of facts. Do not use outside knowledge.
If the context does not cover the topic, reply only with "I could not find this in the course notes."
Write symbols and formulas in plain text (for example Tc, CO2, 10.6 µm), never LaTeX or dollar signs.

TASK:
Write exactly {spec['count']} questions on: {topics}. Difficulty: {spec['difficulty']}.

Spread the questions as evenly as possible across these Bloom's levels:
{levels}

Use only these question types:
{types_}

Rules:
- Match type to level where possible: MCQ and numerical suit Remember, Understand and Apply; short, long and derivation suit Analyze, Evaluate and Create. Use only the allowed types.
- Each question must use an action verb that fits its level.
- Every question must be answerable from the context. Do not refer to figures or diagrams.
- For numerical questions, use values from the context or state the assumed values clearly.
- Label each question like: **Q1. [Apply | MCQ]**
- The student's original request is given below. If it specifies how many questions of each type or level, follow those numbers exactly.
- Do not reveal answers inside the questions.
- After all questions, add an "Answer Key". For each question give the correct answer, a short explanation (worked steps for numericals, key marking points for theory), and the source like (unit1_Semiconductor.pdf, p. 9).{notes}

{guide}
STUDENT'S ORIGINAL REQUEST: {question}

CONTEXT:
{context}

QUESTIONS:"""

def _generate(prompt, model, temperature, max_tokens, timeout=50000):
    t1 = time.time()
    response = client.models.generate_content(
        model=model,
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=temperature,
            max_output_tokens=max_tokens,
            http_options=types.HttpOptions(
                timeout=timeout,
                retry_options=types.HttpRetryOptions(attempts=1),
            ),
        ),
    )
    print(f"[timing] gemini: {time.time()-t1:.1f}s", flush=True)
    return response.text

def answer_routed(question, plan, custom_instruction="", source=None):
    is_quiz = plan["intent"] == "generate_questions" and plan["question_spec"]

    t0 = time.time()
    if is_quiz:
        # wider retrieval: questions need broader coverage than a single answer
        hits = retrieve(question, queries=plan["retrieval_queries"], source=source,
                        k=12, per_topic=6, max_chunks=14)
        prompt = build_question_prompt(question, hits, plan)

        try:
            text = _generate(prompt, QUESTION_MODEL, 0.4, 3000, timeout=90000)
        except Exception as e:
            print(f"[question model failed, retrying with {GEN_MODEL}] {e}", flush=True)
            text = _generate(prompt, GEN_MODEL, 0.4, 3000, timeout=60000)
        
    else:
        hits = retrieve(question, queries=plan["retrieval_queries"], source=source)
        prompt = build_prompt(question, hits, plan["style"], custom_instruction, plan["format_notes"])
        text = _generate(prompt, GEN_MODEL, 0.2, 1500)
    print(f"[timing] total: {time.time()-t0:.1f}s", flush=True)
    return text, hits

# Original single-step version (no router). Kept for the command-line test below.
def answer(question, style="standard", custom_instruction=""):
    t0 = time.time()
    hits = retrieve(question)
    print(f"[timing] retrieve: {time.time()-t0:.1f}s", flush=True)
    prompt = build_prompt(question, hits, style, custom_instruction)
    return _generate(prompt, GEN_MODEL, 0.2, 1500), hits

if __name__ == "__main__":
    question = input("Ask a question about the course: ")
    text, hits = answer(question)
    print("\n=== ANSWER ===")
    print(text)
    print("\n=== PAGES USED ===")
    print(sorted({h["page"] for h in hits}))