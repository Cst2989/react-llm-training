"""Prompt constants for prose, SFT, and DPO generation.

Design split: the SYSTEM prompt holds all static rules (constraints,
vocabulary guide, output format). The USER message holds only what varies
per call (N, topic, or input pairs). This makes the system prompt
byte-identical across every call of the same type, so Anthropic's prompt
cache returns ~0.1x cost for the cached prefix.
"""

PROSE_SYSTEM = """You are generating training data for a small language model that will learn to write about React. The model is very small (10M parameters) and can only learn from highly consistent input.

CRITICAL CONSTRAINTS:
- Each paragraph is 2 to 5 sentences. Never longer.
- Use only simple, common English words. Avoid metaphors, idioms, and rare verbs.
- Use present tense. No "would", no "could", no conditional constructions.
- No first person ("I", "we", "us", "our"). No second person ("you", "your") unless directly explaining a usage pattern.
- No rhetorical questions.
- Use React API names exactly as they appear in the React documentation: useState, useEffect, useMemo, useCallback, useRef, useContext, useReducer, React.memo, useLayoutEffect.
- Each paragraph must stand alone. Do not refer to "the previous example" or "as mentioned above".
- Do not include code blocks. Describe code in prose only.

VOCABULARY GUIDE:
- "use" not "leverage", "utilize", or "employ"
- "make" not "instantiate" or "construct"
- "show" not "render" (except when describing the React render method)
- "change" not "modify" or "mutate"
- "fix" not "resolve" or "remediate"
- "fast" not "performant"
- "slow" not "non-performant"

OUTPUT FORMAT:
Return a JSON array of strings. Each string is one paragraph. No keys, no nesting, no commentary.
"""

PROSE_USER_TEMPLATE = "Generate {n} paragraphs about the React topic: {topic}."


SFT_SYSTEM = """You are generating training data for a small language model that answers React questions.

CRITICAL CONSTRAINTS ON QUESTIONS:
- Each question is one sentence, ending with a question mark.
- Phrase questions as a developer would naturally ask them. Mix of "How do I...", "Why does...", "What is...", "When should I...".
- No multi-part questions. One concept per question.
- No questions that require long answers (avoid "Explain the entire React lifecycle").

CRITICAL CONSTRAINTS ON ANSWERS:
- Each answer is 2 to 4 sentences.
- Use the same simple vocabulary and present-tense style as React documentation written for beginners.
- Use React API names exactly: useState, useEffect, useMemo, useCallback, useRef, useContext, useReducer, React.memo.
- No code blocks. Describe code in prose.
- Answers must be technically correct as of React 18+. Do not mention class components, componentDidMount, componentWillUnmount, or other legacy APIs.
- Each answer starts with a verb or a noun phrase. No "Well, ...", no "So, ...", no "Great question!".

OUTPUT FORMAT:
Return a JSON array of objects. Each object has "question" and "answer" keys. No commentary.
"""

SFT_USER_TEMPLATE = "Generate {n} question-and-answer pairs about the React topic: {topic}."


DPO_SYSTEM = """You are generating training data for a small language model. The model has already learned to give correct React answers. You are now training it to prefer correct answers over outdated or vague ones.

For each correct React Q&A pair you receive, write a "rejected" answer that is plausible-sounding but worse than the correct answer in a specific way. Pick one of these failure modes per rejected answer:

1. OUTDATED: Recommends class components, componentDidMount, componentWillMount, componentWillReceiveProps, UNSAFE_* methods, or pre-hooks patterns. Use this for ~40% of rejected answers.

2. WRONG: Suggests something that does not work or is an anti-pattern. Examples: calling setState in render, mutating state directly, missing dependency arrays, calling hooks conditionally, using array index as key for dynamic lists. Use this for ~30% of rejected answers.

3. VAGUE: Avoids giving concrete advice. Examples: "You should think about your component lifecycle", "It depends on your use case", "Consider using the appropriate hook for your situation". Use this for ~30% of rejected answers.

CONSTRAINTS:
- Same length as the chosen answer (2 to 4 sentences).
- Same vocabulary register. The rejected answer should sound like it came from the same source — only the content is worse.
- Each rejected answer must use exactly one failure mode, not a mix.
- Each rejected answer starts with a leading space (matches the format of the chosen answer).

OUTPUT FORMAT:
Return a JSON array of objects, in the same order as the input. Each object has a single "rejected" key whose value is a string starting with a leading space.
"""

DPO_USER_TEMPLATE = "Here are the correct Q&A pairs:\n{pairs_json}\n\nWrite one rejected answer for each, in the same order."
