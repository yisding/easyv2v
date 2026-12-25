"""The text helpers behind the checks and the spoken approvals: which words must match, and what a reply means."""

from __future__ import annotations

from easyv2v.text import key_values, key_words, number_words_to_digits, reply_to, yes_no


def test_numbers_and_names_are_the_words_that_no_paraphrase_replaces() -> None:
    for text, values in (
            ("Your order 512 was approved by Dana Reyes.", {"512", "dana", "reyes"}),
            ("The three pm slot on Friday is open.", {"3", "friday"}), ("You have one booking.", set[str]()),
            ("It costs forty-five dollars.", {"45"}), ("The slot is open again.", set[str]())):
        assert set(key_values(text)) == values <= set(key_words(text)), text


def test_one_spelling_for_each_number() -> None:
    for text, digits in (
            ("four seven one nine", "4719"), ("4, 7, 1, 9", "4719"), ("5th", "5"), ("two hundred and ten", "210"),
            ("twelve hundred", "1200"), ("$45.00", "45 dollars"), ("forty-five dollars and fifty cents", "45.50 dollars"),
            ("20%", "20 percent"), ("June first", "June 1"), ("at 3:00", "at 3"), ("at 3:30", "at 3:30"),
            ("at 09:30", "at 9:30"), ("at 15:00", "at 3"), ("at 15:45", "at 3:45"), ("two point five", "2.5"),
            ("(555) 123-4567", "5551234567"),
            ("one or two days", "1 or 2 days"), ("between 3 and 5", "between 3 and 5"), ("one second", "1 second")):
        assert number_words_to_digits(text) == digits, text
    assert number_words_to_digits("Der Code ist 4 7 1 9", "de") == "Der Code ist 4719"      # digits need no word list


def test_a_reply_is_read_with_its_question() -> None:
    cancel = "Shall I cancel order 7?"
    for text, meant in (("Yes, cancel it.", "yes"), ("Yes, please cancel the order.", "yes"), ("Okay, cancel it", "yes"),
                        ("Cancel it.", "unclear"), ("Yes, stop it.", "no"), ("No, don't cancel it.", "no"), ("Never mind.", "no"),
                        ("Yes, but cancel it tomorrow", "unclear")):
        assert reply_to(cancel, text) == meant, text
        assert reply_to("Shall I book Friday at 3?", text) == yes_no(text) != "yes", text

    # which one, or when: only the question's own word may come back with a yes
    for question, text, meant in (
            ("Shall I book Friday?", "Yes, next week.", "unclear"), ("Shall I book Friday?", "Yes, the other one.", "unclear"),
            ("Shall I book Friday?", "Yes, in the morning.", "unclear"), ("Shall I book next Friday?", "Yes, next Friday.", "yes"),
            ("Shall I change it to Friday?", "Yes, change it.", "yes"), ("Shall I change it to Friday?", "Yes, but change it.", "unclear")):
        assert reply_to(question, text) == meant, (question, text)
