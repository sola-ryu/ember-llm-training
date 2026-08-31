"""Builds synthetic chat-format training examples from corpus.txt.

NOT used by the default pipeline (train-lora.py) — this was Step 5's
chat+RAG approach, tried and reverted per AGENTS.md: it worked as designed
but produced verbatim corpus lines followed by gibberish, which wasn't the
goal (fun/loose style rambling, not Q&A). Kept here in case retrieval-backed
QA is wanted again later; train-lora.py now does plain block-packed
completion training instead (see its docstring).

corpus.txt is raw personal writing, not Q&A pairs, so there's no real
"question" to train on. Instead each line becomes a (system=context, user=
synthetic question about it, assistant=answer grounded in that context)
triple, using the same ChatML shape (system/user/assistant + a "Context:"
block in the system message) that the web RAG pipeline uses at inference
time (see web/retrieval.js). The point isn't to teach the model real facts
through the synthetic questions — a ~3M-param model won't reliably memorize
1400+ chunks anyway — it's to teach the *pattern* "read the context you were
given, answer from it, in this voice" so that at inference, real retrieved
context + a real user question produces a grounded answer.

Question quality here is a heuristic, not NLP: strip markdown leaders, take
the first few words as a "topic", drop it into a template. It'll read oddly
for chunks that aren't prose (e.g. stray data dumps in the corpus) — that's
a corpus-quality problem, not something this script tries to fix.
"""

import random
import re

SYSTEM_PROMPT_TEMPLATE = (
    "Answer the user's question using the following context from their own "
    "writing. Stay in their voice.\n\nContext:\n{context}"
)

QUESTION_TEMPLATES = [
    "What do you think about {topic}?",
    "Can you tell me about {topic}?",
    "What's your take on {topic}?",
    "Tell me something about {topic}.",
    "Do you have anything to say about {topic}?",
    "What happened with {topic}?",
]

_MARKDOWN_LEADER_RE = re.compile(r"^[#>*\-\s]+")
_SENTENCE_RE = re.compile(r"^(.{40,160}?[.!?])(\s|$)")

# Above this many chars, echoing the whole chunk back as the "answer" on top
# of it already being in the system context wastes most of the token budget
# on duplication instead of teaching anything. Lead with the first
# sentence-ish slice instead.
LONG_CHUNK_CHARS = 200


def extract_topic(chunk: str, max_words: int = 8) -> str:
    text = _MARKDOWN_LEADER_RE.sub("", chunk).strip()
    topic = " ".join(text.split()[:max_words]).rstrip(".,;:!?")
    return topic or chunk[:40]


def build_answer(chunk: str) -> str:
    if len(chunk) <= LONG_CHUNK_CHARS:
        return chunk
    m = _SENTENCE_RE.match(chunk)
    if m:
        return m.group(1)
    return chunk[:160].rsplit(" ", 1)[0]


def build_example(chunk: str, rng: random.Random) -> dict:
    topic = extract_topic(chunk)
    question = rng.choice(QUESTION_TEMPLATES).format(topic=topic)
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT_TEMPLATE.format(context=chunk)},
            {"role": "user", "content": question},
            {"role": "assistant", "content": build_answer(chunk)},
        ]
    }


def format_qa_pair(chunk: str, rng: random.Random) -> str:
    """Plain-text `Q: ...\\nA: ...` pair — no ChatML, no system/context
    wrapping, just the raw pattern (same one a user found worked fine via
    manual prompting). Used by train-lora.py's `--format qa` block-packing
    mode: the whole point is to keep the block-packing training approach
    that actually worked (see AGENTS.md Step 6) and only change what text
    goes into the stream, not how it's trained.
    """
    topic = extract_topic(chunk)
    question = rng.choice(QUESTION_TEMPLATES).format(topic=topic)
    return f"Q: {question}\nA: {chunk}\n"


def load_examples(corpus_path: str, seed: int = 42, min_chars: int = 3) -> list[dict]:
    rng = random.Random(seed)
    examples = []
    with open(corpus_path, encoding="utf-8") as f:
        for line in f:
            chunk = line.strip()
            if len(chunk) < min_chars:
                continue
            examples.append(build_example(chunk, rng))
    return examples
