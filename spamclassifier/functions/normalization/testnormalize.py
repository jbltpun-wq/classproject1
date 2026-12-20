"""针对 normalize.normalize 的单元测试（仅使用标准库 unittest）。
"""

from __future__ import annotations

import unittest

from normalize import normalize

class EmptyAndWhitespaceTests(unittest.TestCase):
    def test_empty_string_returns_empty_string(self):
        self.assertEqual(normalize(""), "")

    def test_whitespace_only_returns_empty_string(self):
        self.assertEqual(normalize(" \t\r\n\u00a0\u3000\u2028\u2029"), "")

    def test_newlines_tabs_nbsp_and_ideographic_space_collapse(self):
        raw = "  Hello\r\n\tworld\u00a0\u3000你好\n"
        self.assertEqual(normalize(raw), "Hello world 你好")

    def test_newline_becomes_space_not_nothing(self):
        # Deleting the newline would glue the English words together.
        self.assertEqual(normalize("hello\nworld"), "hello world")

    def test_consecutive_spaces_are_single_spaced_and_trimmed(self):
        self.assertEqual(normalize("  a   b \t\t c  "), "a b c")

    def test_unicode_line_and_paragraph_separators(self):
        self.assertEqual(normalize("a\u2028b\u2029c"), "a b c")


class HtmlTests(unittest.TestCase):
    def test_html_entities_decoded_and_nbsp_collapsed(self):
        raw = "<p>Hello&nbsp;<b>World</b></p>"
        self.assertEqual(normalize(raw), "<p>Hello <b>World</b></p>")

    def test_named_entities(self):
        self.assertEqual(normalize("Tom &amp; Jerry &lt;3"), "Tom & Jerry <3")

    def test_numeric_entities(self):
        self.assertEqual(normalize("&#20320;&#x597d;"), "你好")

    def test_zero_width_numeric_entity_is_removed(self):
        self.assertEqual(normalize("&#8203;abc&#x200b;"), "abc")

    def test_double_escaped_entities_are_decoded_to_a_fixed_point(self):
        self.assertEqual(normalize("&amp;lt;tag&amp;gt;"), "<tag>")

    def test_tags_are_kept_not_stripped(self):
        # Low-loss policy: HTML tags are not guessed away.  The SMS corpus
        # also uses angle brackets for real text and placeholders.
        raw = "<p>Hello <b>World</b></p>"
        self.assertEqual(normalize(raw), raw)

    def test_dataset_style_placeholders_survive(self):
        raw = "<Forwarded from 88877>FREE <UKP>2000 <fed旗舰店>"
        self.assertEqual(normalize(raw), raw)

    def test_literal_less_than_and_greater_than_survive(self):
        raw = "5 < 10 and 7 > 3"
        self.assertEqual(normalize(raw), raw)

    def test_escaped_placeholders_are_decoded_not_removed(self):
        raw = "&lt;#&gt; &lt;URL&gt; &lt;DECIMAL&gt; &lt;EMAIL&gt;"
        self.assertEqual(normalize(raw), "<#> <URL> <DECIMAL> <EMAIL>")

    def test_unterminated_entity_like_text_is_untouched(self):
        raw = "a & b, AT&T, R&D; 100% &unknown"
        self.assertEqual(normalize(raw), raw)

    def test_unknown_named_entity_is_untouched(self):
        self.assertEqual(normalize("&thisisnotanentity;"), "&thisisnotanentity;")


class UrlTests(unittest.TestCase):
    def test_url_case_path_and_query_are_preserved(self):
        raw = "领取 http://Example.COM/a?x=1&y=2 现在"
        self.assertEqual(normalize(raw), raw)

    def test_ampersand_query_parameters_are_not_mistaken_for_entities(self):
        # html.unescape() alone would turn "&copy" into "(c)".
        raw = "https://example.com/?a=1&copy=2&reg=3"
        self.assertEqual(normalize(raw), raw)

    def test_escaped_ampersand_in_url_is_decoded(self):
        raw = "https://example.com/?a=1&amp;b=2"
        self.assertEqual(normalize(raw), "https://example.com/?a=1&b=2")

    def test_fullwidth_url_is_nfkc_normalized(self):
        raw = "ｈｔｔｐｓ：／／ｅｘａｍｐｌｅ．ｃｏｍ／ａ"
        self.assertEqual(normalize(raw), "https://example.com/a")

    def test_url_without_scheme_is_preserved(self):
        raw = "详见 www.Example.com/path?q=1"
        self.assertEqual(normalize(raw), raw)


class PhoneTests(unittest.TestCase):
    def test_phone_formatting_is_preserved(self):
        raw = "Tel: +86 (010) 1234-5678 / 13800138000"
        self.assertEqual(normalize(raw), raw)

    def test_phone_adjacent_to_chinese_text_is_preserved(self):
        raw = "询18950585318[菲迅咨询]"
        self.assertEqual(normalize(raw), raw)

    def test_fullwidth_phone_becomes_halfwidth(self):
        raw = "＋８６－１３８００１３８０００"
        self.assertEqual(normalize(raw), "+86-13800138000")


class CaseTests(unittest.TestCase):
    def test_case_is_preserved_by_default(self):
        raw = "FREE Entry!!! eBay iPhone"
        self.assertEqual(normalize(raw), raw)

    def test_casefold_is_opt_in(self):
        self.assertEqual(
            normalize("FREE Entry!!! eBay iPhone", casefold=True),
            "free entry!!! ebay iphone",
        )

    def test_casefold_handles_sharp_s_but_default_does_not(self):
        self.assertEqual(normalize("Straße"), "Straße")
        self.assertEqual(normalize("Straße", casefold=True), "strasse")

    def test_all_caps_signal_remains_a_difference(self):
        self.assertNotEqual(normalize("WIN NOW"), normalize("win now"))


class PunctuationTests(unittest.TestCase):
    def test_punctuation_is_not_removed(self):
        raw = "Hi!!! $$$ 100% ... :-)"
        self.assertEqual(normalize(raw), raw)

    def test_fullwidth_punctuation_is_normalized_not_deleted(self):
        raw = "你好，世界！ Hello... :)"
        self.assertEqual(normalize(raw), "你好,世界! Hello... :)")

    def test_ideographic_full_stop_and_enumeration_comma_remain(self):
        raw = "好。谢谢、再见！"
        self.assertEqual(normalize(raw), "好。谢谢、再见!")

    def test_typographic_quotes_and_em_dash_remain(self):
        raw = "“smart” ‘quotes’ — dash …"
        self.assertEqual(normalize(raw), "“smart” ‘quotes’ — dash ...")


class UnicodeTests(unittest.TestCase):
    def test_fullwidth_and_compatibility_forms_use_nfkc(self):
        raw = "ＡＢＣ１２３ ①② ﬁle ㎏"
        self.assertEqual(normalize(raw), "ABC123 12 file kg")

    def test_combining_accent_is_composed(self):
        self.assertEqual(normalize("e\u0301"), "é")

    def test_emoji_is_preserved(self):
        raw = "优惠😀🎉"
        self.assertEqual(normalize(raw), raw)

    def test_zero_width_joiners_bom_and_soft_hyphen_are_removed(self):
        raw = "免\u200b费\u200d办理\ufeff，fr\u00adee"
        self.assertEqual(normalize(raw), "免费办理,free")

    def test_bidi_controls_are_removed(self):
        self.assertEqual(normalize("\u202eabc\u202c"), "abc")

    def test_named_zero_width_entities_are_removed(self):
        self.assertEqual(normalize("&zwnj;&#8203;x&#x200b;y"), "xy")

    def test_windows_1252_control_artifacts_are_repaired(self):
        # The English corpus stores curly punctuation as C1 control chars.
        raw = "don\x92t \x93quote\x94 \x96 dash"
        self.assertEqual(normalize(raw), "don’t “quote” – dash")

    def test_non_whitespace_control_characters_are_removed(self):
        self.assertEqual(normalize("a\x00b\x07c\nd\x85e"), "abc d e")


class ContractTests(unittest.TestCase):
    SAMPLES = [
        "",
        " \t\n ",
        "  Hello\r\n\tworld  ",
        "Tom &amp; Jerry &lt;3",
        "&amp;lt;tag&amp;gt;",
        "<p>Hello&nbsp;<b>World</b></p>",
        "https://example.com/?a=1&copy=2",
        "&#8203;abc&#x200b;",
        "免\u200b费\ufeff，fr\u00adee",
        "don\x92t \x93quote\x94 \x96 dash",
        "ＡＢＣ１２３ ①② ﬁle ㎏",
        "a\x00b\x07c\nd\x85e",
    ]

    def test_output_is_always_str(self):
        for raw in self.SAMPLES:
            with self.subTest(raw=raw):
                self.assertIsInstance(normalize(raw), str)

    def test_normalization_is_idempotent(self):
        for raw in self.SAMPLES:
            with self.subTest(raw=raw):
                once = normalize(raw)
                self.assertEqual(normalize(once), once)

    def test_normalization_is_idempotent_with_casefold(self):
        raw = "FREE Straße &amp; CO."
        once = normalize(raw, casefold=True)
        self.assertEqual(normalize(once, casefold=True), once)

    def test_deterministic_repeated_calls(self):
        raw = "  Mixed CASE，全角ＡＢＣ &amp;  \n"
        self.assertEqual(normalize(raw), normalize(raw))

    def test_none_is_rejected(self):
        with self.assertRaises(TypeError):
            normalize(None)  # type: ignore[arg-type]

    def test_bytes_is_rejected(self):
        with self.assertRaises(TypeError):
            normalize(b"bytes")  # type: ignore[arg-type]

    def test_non_string_is_rejected(self):
        for bad in (123, 1.5, ["text"], {"text": "x"}):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    normalize(bad)  # type: ignore[arg-type]

    def test_long_text_is_not_truncated(self):
        raw = ("word " * 20_000).strip()
        out = normalize(raw)
        self.assertEqual(out, raw)
        self.assertEqual(len(out), len(raw))


if __name__ == "__main__":
    unittest.main(verbosity=2)
