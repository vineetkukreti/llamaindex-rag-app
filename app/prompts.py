"""Versioned answer prompts with an explicit "I don't know" rule.

LlamaIndex's default prompt says to use the context "and not prior knowledge"
but never says what to do when the context lacks the answer, and its default
refine prompt has no grounding rule at all. These prompts add both.

Plain ``(role, template)`` data with no LlamaIndex import, so the eval harness
can use the same prompts offline. Bump ``PROMPT_VERSION`` whenever the wording
changes, and re-run ``evals/grounding.py``: its results are per version.
"""

PROMPT_VERSION = "grounded-v1"

REFUSAL = "I don't know based on the provided documents."

_RULES = (
    "You answer questions using only the document excerpts you are given.\n"
    "Rules:\n"
    "1. Every claim in your answer must be supported by the excerpts. "
    "Do not use prior knowledge, even if you are sure it is correct.\n"
    "2. If the excerpts do not contain the answer, reply with exactly this "
    f"sentence and nothing else: {REFUSAL}\n"
    "3. If the excerpts answer only part of the question, answer that part "
    "and say what is missing."
)

QA_MESSAGES = [
    ("system", _RULES),
    (
        "user",
        "Excerpts:\n"
        "---------------------\n"
        "{context_str}\n"
        "---------------------\n"
        "Question: {query_str}\n"
        "Answer: ",
    ),
]

# Used only when the retrieved chunks do not fit into one LLM call. The answer
# may be in a later batch, so an earlier refusal must be replaceable, and a
# later irrelevant batch must not turn a good answer into a refusal.
REFINE_MESSAGES = [
    ("system", _RULES),
    (
        "user",
        "Question: {query_str}\n"
        "Answer so far, based on earlier excerpts: {existing_answer}\n"
        "More excerpts:\n"
        "---------------------\n"
        "{context_msg}\n"
        "---------------------\n"
        "If these excerpts help answer the question, rewrite the answer using "
        "them, keeping what the earlier excerpts supported. "
        "If they do not help, repeat the answer so far unchanged.\n"
        "Answer: ",
    ),
]
