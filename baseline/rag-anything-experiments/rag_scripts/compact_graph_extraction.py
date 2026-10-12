"""Opt-in, build-process-only LightRAG extraction wording profile."""

from hashlib import sha256
from importlib.metadata import version

EXPECTED_LIGHTRAG_VERSION = "1.4.9.11"
ORIGINAL_CONTEXT_RULE = (
    "6.  **Context & Objectivity:**\n"
    "    *   Ensure all entity names and descriptions are written in the **third person**.\n"
    "    *   Explicitly name the subject or object; **avoid using pronouns** such as "
    + ", ".join(chr(96) + x + chr(96) for x in ("this article", "this paper", "our company", "I", "you"))
    + ", and " + chr(96) + "he/she" + chr(96) + "." + chr(10) * 2
)
COMPACT_CONTEXT_RULE = (
    "6.  **Context & Objectivity:**\n"
    "    *   Keep all entity and relationship descriptions objective and grounded in the input.\n"
    "    *   Use compact, unambiguous phrases where the entity name or relationship "
    "endpoints are already present in tuple fields; avoid repeating those names solely "
    "as sentence subjects. Preserve every relevant attribute, action, relationship, "
    "number, unit, negation, condition, and scope. Do not use vague pronouns or omit "
    "facts to shorten a description.\n\n"
)


def activate_compact_graph_extraction():
    """Change only the known prompt rule, before LightRAG assembles/cache-hashes it."""
    if version("lightrag-hku") != EXPECTED_LIGHTRAG_VERSION:
        raise RuntimeError("Compact graph extraction requires LightRAG 1.4.9.11")
    from lightrag.prompt import PROMPTS

    old = PROMPTS["entity_extraction_system_prompt"]
    if old.count(ORIGINAL_CONTEXT_RULE) != 1:
        raise RuntimeError("LightRAG extraction prompt anchor changed; refusing compact mode")
    new = old.replace(ORIGINAL_CONTEXT_RULE, COMPACT_CONTEXT_RULE, 1)
    if new == old or len(PROMPTS["entity_extraction_examples"]) != 3:
        raise RuntimeError("LightRAG extraction prompt structure changed")
    PROMPTS["entity_extraction_system_prompt"] = new
    return {
        "lightrag_version": EXPECTED_LIGHTRAG_VERSION,
        "original_template_sha256": sha256(old.encode()).hexdigest(),
        "compact_template_sha256": sha256(new.encode()).hexdigest(),
    }
