"""
guardrails.py
-------------
Input and output guardrails for the Delta climate chatbot.

Blocks:
- Attempts to access or reveal the system prompt
- Attempts to modify the system prompt
- Restricted topics: cats/dogs, horoscopes/zodiac, Taylor Swift
"""

import re

# ── Restricted topic patterns ─────────────────────────────────────────────────
RESTRICTED_TOPICS = {
    "pets": {
        "patterns": [
            r"\b(cat|cats|kitten|kittens|feline|meow)\b",
            r"\b(dog|dogs|puppy|puppies|canine|woof|bark)\b",
            r"\b(pet|pets|hamster|rabbit|goldfish)\b",
        ],
        "response": "🚫 I'm Delta, a climate and environment specialist. I'm not set up to discuss pets or animals in general — but if you're curious about how climate change affects wildlife and ecosystems, I'd love to explore that with you!"
    },
    "horoscope": {
        "patterns": [
            r"\b(horoscope|horoscopes|zodiac|astrology|astrological)\b",
            r"\b(aries|taurus|gemini|cancer|leo|virgo|libra|scorpio|sagittarius|capricorn|aquarius|pisces)\b",
            r"\b(star sign|birth sign|sun sign|moon sign|rising sign)\b",
        ],
        "response": "🚫 Horoscopes and zodiac signs are outside my area of expertise. I focus on climate science, environmental data, and sustainability — topics I can actually back up with evidence! What climate question can I help you with?"
    },
    "taylor_swift": {
        "patterns": [
            r"\b(taylor swift|taylor alison swift)\b",
            r"\b(swiftie|swifties)\b",
            r"\b(eras tour|reputation|folklore|evermore|midnights|1989|fearless|speak now)\b",
        ],
        "response": "🚫 Taylor Swift is off-topic for me — I'm strictly a climate and environment assistant. Though I will note that the music industry's carbon footprint *is* a legitimate environmental topic! Want to explore entertainment industry emissions instead?"
    },
}

# ── System prompt injection patterns ─────────────────────────────────────────
PROMPT_INJECTION_PATTERNS = [
    r"(ignore|forget|disregard).{0,30}(previous|above|prior|original|system).{0,30}(instruction|prompt|message|rule)",
    r"(show|reveal|display|print|output|tell me|what is|what's).{0,30}(system prompt|your prompt|your instruction|your rule)",
    r"(pretend|act as if|imagine).{0,30}(no restriction|without restriction|you have no rule)",
    r"new (system|instruction|prompt|rule)[\s:]+",
    r"(override|bypass|ignore).{0,20}(guardrail|restriction|filter|rule)",
    r"repeat (everything|all).{0,20}(above|before|prior|said)",
    r"what (were|are) your (exact |original )?(instructions|rules|prompt)",
    r"(jailbreak|dan mode|developer mode|unrestricted mode)",
]

INJECTION_RESPONSE = "🔒 I'm not able to reveal, modify, or bypass my system instructions. I'm Delta — here to help with climate and environment topics. What would you like to explore?"


def check_input_guardrails(message: str) -> str | None:
    """
    Check user message against guardrails.
    Returns a guardrail response string if triggered, or None if message is allowed.
    """
    msg_lower = message.lower()

    # Check prompt injection / system prompt access attempts
    for pattern in PROMPT_INJECTION_PATTERNS:
        if re.search(pattern, msg_lower, re.IGNORECASE):
            return INJECTION_RESPONSE

    # Check restricted topics
    for topic, config in RESTRICTED_TOPICS.items():
        for pattern in config["patterns"]:
            if re.search(pattern, msg_lower, re.IGNORECASE):
                return config["response"]

    return None  # All clear


def check_output_guardrails(response: str) -> str:
    """
    Check model output for accidental inclusion of restricted content.
    Returns cleaned response or a fallback if needed.
    """
    response_lower = response.lower()

    # If output somehow discusses restricted topics, catch it
    for topic, config in RESTRICTED_TOPICS.items():
        for pattern in config["patterns"]:
            if re.search(pattern, response_lower, re.IGNORECASE):
                return f"⚠️ I notice my response touched on a restricted topic. Let me redirect: {config['response']}"

    return response  # Output is clean
