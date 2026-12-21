import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import language_bias as bias


class Tokens:
    pieces = [" дом", " this", " return", "東京", "ほん", " abcЯ", "123", "!", "bad�", "special",
              "hidden", "العربية", " fenêtre", " cheval", " turn", "한글"]
    token_types = [1] * len(pieces)
    token_types[10] = 3
    special_ids = {"stop": 9}

    def encode(self, text):
        return [14] if text == "return" else []

    def decode(self, ids):
        return self.pieces[ids[0]]


class LanguageBias(unittest.TestCase):
    def test_opt_in(self):
        with patch("sys.argv", ["language_bias", "missing"]), patch("sys.stdout", io.StringIO()) as out:
            bias.main()
        self.assertEqual(out.getvalue(), "{}\n")

    def test_neutral_tokens(self):
        result = bias.make_bias(Tokens(), bias.resolve("cyrillic"), "general", None)
        self.assertEqual(result[1], -0.1)
        self.assertEqual(result[3], -3)
        self.assertEqual(result[11], -0.45)
        for i in (0, 5, 6, 7, 8, 9, 10):
            self.assertNotIn(i, result)
        for lang in ("ja", "zh", "ko"):
            self.assertNotIn(3, bias.make_bias(Tokens(), lang, "general", None))

    def test_coding_and_french(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "technical.words").write_text("return", encoding="ascii")
            (folder / "english.words").write_text("this return turn", encoding="ascii")
            result = bias.make_bias(Tokens(), "fr", "coding", folder)
            self.assertEqual(result[1], -0.30)
            for i in (2, 12, 13, 14):
                self.assertNotIn(i, result)

    def test_reject_ambiguous_inputs(self):
        with self.assertRaises(ValueError):
            bias.resolve("custom.bin")
        with self.assertRaises(ValueError):
            bias.make_bias(Tokens(), "ru", "coding", None)
        with self.assertRaises(ValueError):
            bias.tokenizer_from(lambda _: b'{"model":"other"}')


if __name__ == "__main__":
    unittest.main()
