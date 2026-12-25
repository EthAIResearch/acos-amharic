"""
Unit Tests for ByT5 ACOSByteFSM Constrained Decoder
===================================================
Tests prefix trie construction, slot state transitions, delimiter enforcement,
and category/sentiment constraint logic with a mock byte tokenizer.
"""
import inspect
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src", "stage_byt5_acos"))
from constrained_decoder import ACOSByteFSM, ByteTrie
from linearization import CATEGORIES, SENTIMENTS


class MockByT5Tokenizer:
    """Mock tokenizer simulating ByT5 raw UTF-8 byte encoding."""
    def __init__(self):
        self.pad_token_id = 0
        self.eos_token_id = 1
        self.unk_token_id = 2

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        # ByT5 maps byte b -> b + 3
        raw_bytes = text.encode("utf-8")
        return [b + 3 for b in raw_bytes]

    def decode(self, token_ids: list[int], skip_special_tokens: bool = True) -> str:
        clean = []
        for tid in token_ids:
            if skip_special_tokens and tid in (self.pad_token_id, self.eos_token_id, self.unk_token_id):
                continue
            if tid >= 3 and tid <= 258:
                clean.append(tid - 3)
        return bytes(clean).decode("utf-8", errors="replace")


def test_fsm_initial_state():
    tok = MockByT5Tokenizer()
    fsm = ACOSByteFSM(tok)

    # Initial state on empty sequence
    allowed = fsm._get_allowed_tokens_for_sequence([])
    open_bracket_id = tok.encode("[")[0]
    none_first_id = tok.encode("N")[0]

    assert open_bracket_id in allowed
    assert none_first_id in allowed
    # Random byte should NOT be allowed at sequence start
    z_id = tok.encode("Z")[0]
    assert z_id not in allowed


def test_fsm_none_sequence():
    tok = MockByT5Tokenizer()
    fsm = ACOSByteFSM(tok)

    # Sequence is typing "None"
    prefix = tok.encode("Non")
    allowed = fsm._get_allowed_tokens_for_sequence(prefix)
    e_id = tok.encode("e")[0]
    assert allowed == {e_id}

    # Once "None" is complete, ONLY EOS allowed
    prefix_complete = tok.encode("None")
    allowed_end = fsm._get_allowed_tokens_for_sequence(prefix_complete)
    assert allowed_end == {tok.eos_token_id}


def test_fsm_category_slot_constraints():
    tok = MockByT5Tokenizer()
    fsm = ACOSByteFSM(tok)

    # Inside quad at Category slot: "[ aspect | "
    prefix = tok.encode("[ ምግብ | ")
    allowed = fsm._get_allowed_tokens_for_sequence(prefix)

    # Allowed tokens must be the first characters of the 22 categories
    first_cat_chars = {tok.encode(cat[0])[0] for cat in CATEGORIES}
    assert allowed == first_cat_chars

    # Partial category: "[ ምግብ | PUBLIC_SAFETY#"
    prefix_partial = tok.encode("[ ምግብ | PUBLIC_SAFETY#")
    allowed_partial = fsm._get_allowed_tokens_for_sequence(prefix_partial)
    # The valid continuations in INSA categories are C (CRIME, CRIME_SERVICES) and E (EMERGENCY_SERVICES)
    c_id = tok.encode("C")[0]
    e_id = tok.encode("E")[0]
    assert c_id in allowed_partial
    assert e_id in allowed_partial
    # Disallowed char like 'Z'
    z_id = tok.encode("Z")[0]
    assert z_id not in allowed_partial


def test_fsm_sentiment_slot_constraints():
    tok = MockByT5Tokenizer()
    fsm = ACOSByteFSM(tok)

    # Inside quad at Sentiment slot: "[ ምግብ | PUBLIC_SAFETY#CRIME | "
    prefix = tok.encode("[ ምግብ | PUBLIC_SAFETY#CRIME | ")
    allowed = fsm._get_allowed_tokens_for_sequence(prefix)

    # Sentiment must start with P (POSITIVE) or N (NEGATIVE, NEUTRAL)
    p_id = tok.encode("P")[0]
    n_id = tok.encode("N")[0]
    assert allowed == {p_id, n_id}


def test_fsm_quad_end_and_continuation():
    tok = MockByT5Tokenizer()
    fsm = ACOSByteFSM(tok)

    # Quad completed: "[ ምግብ | PUBLIC_SAFETY#CRIME | POSITIVE | ጥሩ ]"
    prefix = tok.encode("[ ምግብ | PUBLIC_SAFETY#CRIME | POSITIVE | ጥሩ ]")
    allowed = fsm._get_allowed_tokens_for_sequence(prefix)

    # Can finish with EOS or continue with " ; "
    semi_id = tok.encode(" ; ")[0]
    assert tok.eos_token_id in allowed
    assert semi_id in allowed


def test_fsm_34_category_with_spaces():
    tok = MockByT5Tokenizer()
    cats_34 = {
        "Local Relations(Border & Territorial Dispute)",
        "Local Relations(Conflict)",
        "Other",
    }
    fsm = ACOSByteFSM(tok, categories=cats_34, constrain_spans=False)

    # Space inside a category name is permitted when continuing the category
    prefix_mid = tok.encode("[ መሬት | Local")
    allowed_mid = fsm._get_allowed_tokens_for_sequence(prefix_mid)
    assert tok.encode(" ")[0] in allowed_mid

    # After a complete category name + space, '|' MUST be forced (no space loop)
    prefix_done = tok.encode("[ መሬት | Other ")
    allowed_done = fsm._get_allowed_tokens_for_sequence(prefix_done)
    assert allowed_done == {tok.encode("|")[0]}

    # After ' |', space MUST follow to complete ' | '
    prefix_pipe = tok.encode("[ መሬት | Other |")
    allowed_pipe = fsm._get_allowed_tokens_for_sequence(prefix_pipe)
    assert allowed_pipe == {tok.encode(" ")[0]}


def test_fsm_source_grounded_span_constraints():
    tok = MockByT5Tokenizer()
    fsm = ACOSByteFSM(tok, constrain_spans=True)
    src = "መንገዱ በጣም ጥሩ ነው"
    src_bytes = src.encode("utf-8")

    # At start of Aspect slot: out-of-sentence 'Z' is forbidden; 'መ' lead byte and 'N' (for NULL) allowed
    prefix_start = tok.encode("[ ")
    allowed_start = fsm._get_allowed_tokens_for_sequence(prefix_start, src_bytes=src_bytes)
    assert tok.encode("Z")[0] not in allowed_start
    assert tok.encode("N")[0] in allowed_start
    me_bytes = "መ".encode()
    assert (me_bytes[0] + 3) in allowed_start

    # Mid-UTF-8 character (first byte 0xE1 of 3-byte Ge'ez char 'መ'):
    # CANNOT close with space; only valid UTF-8 continuation bytes in source are allowed
    prefix_partial_utf8 = prefix_start + [me_bytes[0] + 3]
    allowed_mid_utf8 = fsm._get_allowed_tokens_for_sequence(prefix_partial_utf8, src_bytes=src_bytes)
    assert (me_bytes[1] + 3) in allowed_mid_utf8
    assert all(0x80 <= (tid - 3) <= 0xBF for tid in allowed_mid_utf8)
    assert tok.encode(" ")[0] not in allowed_mid_utf8

    # Structural delimiter '|' is forbidden inside span slots even before complete span
    prefix_valid_span = tok.encode("[ መንገዱ")
    allowed_after_word = fsm._get_allowed_tokens_for_sequence(prefix_valid_span, src_bytes=src_bytes)
    assert tok.encode("|")[0] not in allowed_after_word
    assert tok.encode(" ")[0] in allowed_after_word


def test_fsm_beam_batch_mapping():
    try:
        import torch
    except ImportError:
        return

    tok = MockByT5Tokenizer()
    fsm = ACOSByteFSM(tok, constrain_spans=True)
    # 2 source sentences, beam_size = 2 -> batch_size = 4
    fsm.set_batch_sources(["መንገዱ ጥሩ ነው", "ውሃው ደካማ ነው"])

    p0 = [0] + tok.encode("[ ")
    p1 = [0] + tok.encode("[ ")
    input_ids = torch.tensor([p0, p0, p1, p1], dtype=torch.long)
    scores = torch.zeros((4, 300), dtype=torch.float32)

    out_scores = fsm(input_ids, scores)
    me_lead = "መ".encode()[0] + 3
    wu_lead = "ው".encode()[0] + 3

    # Beams 0,1 belong to sentence 0 ("መንገዱ..."): 'መ' allowed, 'ው' masked
    assert out_scores[0, me_lead].item() == 0.0
    assert out_scores[1, wu_lead].item() == float("-inf")
    # Beams 2,3 belong to sentence 1 ("ውሃው..."): 'ው' allowed, 'መ' masked
    assert out_scores[2, wu_lead].item() == 0.0
    assert out_scores[3, me_lead].item() == float("-inf")


if __name__ == "__main__":
    current_module = sys.modules[__name__]
    test_funcs = [
        obj for name, obj in inspect.getmembers(current_module, inspect.isfunction)
        if name.startswith("test_")
    ]
    print(f"Running {len(test_funcs)} unit tests in test_constrained_decoder...")
    for fn in test_funcs:
        fn()
        print(f"  PASSED: {fn.__name__}")
    print("All constrained decoder tests passed successfully!")
