"""The chained Isolated splits of Hy4-flash's pre-tokenizer (formats.gguf _BPE_PRE["hy_v4"])."""
from reclank.formats.gguf import _BPE_PRE
from reclank.models.qwen.tokenizer import splitter


def test_hy4_chain_keeps_every_piece():
    split = splitter(_BPE_PRE["hy_v4"][0])
    for text in ("Hello, world! 1234567 tokens.", "你好，世界。カタカナ", "a\r\n\tb  c", ""):
        assert "".join(split(text)) == text


def test_hy4_digits_and_cjk_isolated():
    split = splitter(_BPE_PRE["hy_v4"][0])
    assert split("x1234567y") == ["x", "123", "456", "7", "y"]
    assert split("ab你好cd") == ["ab", "你好", "cd"]
