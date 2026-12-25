"""easyv2v.text against the real tables, and the Expect builders on top of it."""

from __future__ import annotations

import random

import pytest

from easyv2v import text
from easyv2v.steering import directives as d

UNKNOWN = "xx"                                              # a language without a table


def test_normalise() -> None:
    for raw, wanted in {
        "Hello,  World!": "hello world", "It\u2019s 'fine'": "it's fine", "follow-up": "follow up",
        "$4,999.50": "4999.50", "1,2 and 3": "1 2 and 3", "at 3 p.m.": "at 3 pm", "at 3PM": "at 3 pm", "9:30": "9 30",
        "Dr. Lee.": "dr lee", "caf\u00e9 \uff14\uff12": "caf\u00e9 42", "\u0664\u0662": "42",
        "\u4e88\u7d04 OK": "\u4e88 \u7d04 ok", "\u0939\u093f\u0928\u094d\u0926\u0940": "\u0939\u093f\u0928\u094d\u0926\u0940",
        " ... ": "", "": "",
    }.items():
        assert text.normalise(raw) == wanted, raw
        assert text.normalise(wanted) == wanted, raw


def test_text_keywords_numbers_yes_no_stop_phrases() -> None:
    words = text.number_words_to_digits
    assert words("forty two and nine") == "42 and 9" and words("Twenty-one, please.") == "21, please."
    assert words("zero nineteen NINETY ninety  nine") == "0 19 90 99" and words("someone; that one's") == "someone; that one's"
    assert words("vierzig", "de") == "vierzig"
    for number in range(100):
        spoken = next(word for word, value in text._TABLES["en"].numbers.items() if value == number)
        assert words(spoken) == words(spoken.replace(" ", "-")) == str(number)

    assert text.key_words("Your order 42 arrives Tuesday.") == ["order", "42", "arrives", "tuesday"]
    assert text.key_words("Ask Dr. Lee about Dana's twenty two euros.") == ["lee", "dana's", "22", "euros"]
    assert text.key_words("All sorted.") == [] == text.key_words("That one would really please them.")
    assert text.key_words("The 3 PM slot, the 3 PM slot", "en") == ["3", "pm"]
    assert text.key_words("ORDER IT NOW") == ["order"]     # capitals everywhere are not names
    assert text.key_words("Termin am Freitag um 14 Uhr, ungefähr", UNKNOWN) == ["freitag", "14", "uhr"]

    replies = {
        "yes": ["Yes.", "yes please", "Yeah, go ahead", "okay", "Okay, book it.", "sure", "Perfect, thank you!",
                "Yes, Friday at two is perfect"],
        "no": ["No.", "no thanks", "don't", "that's not right", "yes, no", "stop", "Never mind.", "uh-uh",
               "no, but make it Friday"],
        "unclear": ["yes, but Thursday", "what?", "yes, make it Friday", "yes, if it is free", "is that correct?",
                    "yes?", "I don't know", "maybe", "no problem", "mm-hm", "thanks", "", "Friday",
                    "okay so what was the price again", "yes I was telling my wife about that only yesterday morning"],
    }
    for reply, cases in replies.items():
        for case in cases:
            assert text.yes_no(case) == reply, case

    stops = {
        "only": ["stop", "Stop!", "No, stop, please.", "never mind", "Cancel that.", "forget it, thanks", "ok stop",
                 "stop stop stop stop stop", "wait, stop"],
        "begins": ["stop by the shop on Friday", "Never mind the first one", "forget it, make it Friday",
                   "no, stop sending me letters", "wait", "hold on a second"],
        "none": ["don't stop", "please don't stop", "", "no", "please", "cancel my booking", "when do you stop serving",
                 "stopping by later", "I can't wait"],
    }
    for kind, cases in stops.items():
        for case in cases:
            assert text.stop_phrase(case) == kind, case
    assert text.stop_phrase("Halt!", UNKNOWN, ["halt"]) == "only"
    assert text.stop_phrase("please halt there", "en", ["Halt"]) == "begins"
    assert text.stop_phrase("just no more", "en", ["no more"]) == "begins"
    assert text.stop_phrase("no more", "en", ["no more"]) == "only"
    assert text.stop_phrase("stop", "en", ["halt"]) == text.stop_phrase("stop", "en", []) == "none"


def test_status_question_and_correction_markers() -> None:
    for case in ["Is it done yet?", "are you still there", "How long will it take?", "Any news?", "How's it going?",
                 "so, what's happening?", "Did it go through?", "have you found anything yet"]:
        assert text.status_question(case), case
    for case in ["Is it done yet, and can you add a bag?", "What's the status of my order?", "How long is the flight?",
                 "Are you open on Sunday?", "it is done", ""]:
        assert not text.status_question(case), case
    for case in ["Actually, make it Friday.", "Friday instead", "No, Thursday.", "Thursday, wait, Friday", "wait",
                 "Sorry, I meant two", "make it three", "oh no the other one"]:
        assert text.correction_marker(case), case
    for case in ["no", "No thanks.", "no problem", "I can't wait", "I can't make it on Monday", "three please",
                 "how long is the wait time", ""]:
        assert not text.correction_marker(case), case


def test_promises_and_claims() -> None:
    for said, phrase in {"Let me check that for you.": "let me check", "Sure. I'll book that.": "i'll book",
                         "One moment, please.": "one moment", "I'm just looking": "i'm just looking",
                         "let me check if you have a booking": "let me check"}.items():
        assert text.promise_phrase(said) == phrase, said
    for said in ["I'll be happy to help.", "Let me know.", "Once I have your name, I'll check.", "I'll see you on Friday.",
                 "I'll book it once you confirm.", "Let me ask you something.", "Would you like me to check?", ""]:
        assert text.promise_phrase(said) is None, said
    for said, phrase in {"I've booked it.": "i've booked", "Okay, that's cancelled.": "that's cancelled",
                         "I have just moved you.": "i have just moved", "You're all set!": "you're all set",
                         "I've booked it, is that okay?": "i've booked"}.items():
        assert text.claim_phrase(said) == phrase, said
    for said in ["Nothing has been changed.", "It hasn't been booked.", "If it's cancelled, call us.", "I can book it.",
                 "Is it booked?", "I've checked the calendar.", ""]:
        assert text.claim_phrase(said) is None, said


def test_backchannels_farewells_and_content() -> None:
    for said in ["Mm-hm.", "mhm", "uh-huh", "Hmm, mm-hmm", "Mmmm", "oh"]:
        assert text.is_backchannel(said) and text.is_backchannel(said, voice_audible=True), said
    for said in ["right", "Okay.", "yeah yeah", "mm-hm, got it"]:
        assert text.is_backchannel(said, voice_audible=True) and not text.is_backchannel(said), said
    for said in ["uh-uh", "yes", "no", "right, Thursday", "stop"]:
        assert not text.is_backchannel(said, voice_audible=True), said
    assert text.is_backchannel(" ... ")                     # a fragment without a word is not caller speech
    for said in ["Goodbye!", "okay bye bye", "Have a really nice day", "Take care.", "See you on Friday"]:
        assert text.farewell(said), said
    for said in ["I'll take care of that.", "I see you have two bookings", "hello", ""]:
        assert not text.farewell(said), said
    for said in ["Hi there.", "thanks very much", "uh, okay", ""]:
        assert not text.has_content_word(said), said
    for said in ["tomorrow", "how much is it?", "hi, my order is late"]:
        assert text.has_content_word(said), said


def test_sentence_split_and_trailing_question() -> None:
    for whole, parts in {
        "Dr. Lee is free at 9 a.m. Is that okay?": ["Dr. Lee is free at 9 a.m.", "Is that okay?"],
        "It is 9.30 euros. Fine?! Yes... maybe.": ["It is 9.30 euros.", "Fine?!", "Yes... maybe."],
        'He said "no." Then he left': ['He said "no."', "Then he left"],
        "first line\nsecond line\n\n": ["first line", "second line"], "At 9 a.m. on Friday": ["At 9 a.m. on Friday"],
        "J. Smith called. so did I. Then": ["J. Smith called.", "so did I.", "Then"],
        "\u3044\u3044\u3067\u3059\u304b\uff1f\u306f\u3044\u3002": ["\u3044\u3044\u3067\u3059\u304b\uff1f", "\u306f\u3044\u3002"],
        "": [], "  ": [],
    }.items():
        assert text.sentences(whole) == parts, whole
    rng = random.Random(7)
    for _ in range(300):                                    # splitting never loses or invents a character
        whole = " ".join(rng.choice(["Yes.", "no", "Mr.", "a.m.", "Why?", "3.5", "wait...", "I.", '"Ok!"', "\n"])
                         for _ in range(rng.randrange(12)))
        assert "".join("".join(text.sentences(whole)).split()) == "".join(whole.split())

    question = text.trailing_question
    assert question("Two are free. Which one?") == "Which one?" and question("Which one? Tell me.") is None
    assert question("It is free. Shall I book it") == "Shall I book it"      # a transcript without punctuation
    assert question("Shall I book it", UNKNOWN) is None and question("\u00bfLe va bien?", "es") == "\u00bfLe va bien?"
    assert question("Is it (this one?)") == "Is it (this one?)" and question("") is None and question("You can go") is None
    assert question("\u0395\u03b9\u03bd\u03b1\u03b9 \u03ba\u03b1\u03bb\u03cc;", "el") is not None and question("That is all;") is None


def test_token_estimate_is_conservative() -> None:
    """Against token counts of common BPE vocabularies, noted by hand: no tokenizer is installed. The rest are the hard
    lower bounds of any vocabulary that keeps digits, punctuation and rare text apart."""
    for sample, tokens in {"Hello, world!": 4, "antidisestablishmentarianism": 6, "The quick brown fox": 4, "a b c d": 4,
                           "don't": 2, "1234567": 7, "7 8 9": 5, "?!?!": 4, "\n\n\n": 3, "XKQZV": 5, "xkqzv": 5,
                           "a7f3-9bc2": 9, "\U0001f600": 4, "\u660e\u65e5": 6, "\u041f\u0440\u0438\u0432\u0435\u0442": 6}.items():
        assert text.estimate_tokens(sample) >= tokens, sample
    assert text.estimate_tokens("") == 0
    prose = "The next free appointment is on Friday at three in the afternoon, and it takes about half an hour."
    assert len(prose.split()) < text.estimate_tokens(prose) < 2.5 * len(prose.split())        # still usable
    rng = random.Random(3)
    for _ in range(300):
        sample = "".join(rng.choice("aeizkT 7,-\n\u00e9\u4e88") for _ in range(rng.randrange(30)))
        assert sum(char in "7,-" for char in sample) <= text.estimate_tokens(sample) <= len(sample.encode())
        assert text.estimate_tokens(sample + "7") == text.estimate_tokens(sample) + 1


def test_word_error_rate() -> None:
    assert text.wer("Say exactly this.", "say exactly this") == 0.0
    assert text.wer("one two three four", "one three four five") == pytest.approx(0.5)
    assert (text.wer("", ""), text.wer("", "hello"), text.wer("hello", "")) == (0.0, 1.0, 1.0)


def test_strip_tag() -> None:
    for raw, clean in {"[app 7f3a] hello": "hello", "so [app 7f3a stage] go": "so go", " Friday": " Friday",
                       "[APP 7F3A note r7] x": "x", "[app [app 7f3a] 7f3a] x": "x", "app 7f3a now": "now",
                       "[app 9999] x": "[app 9999] x", "7f3a": "7f3a"}.items():
        assert text.strip_tag(raw, "7f3a") == clean, raw
    assert text.strip_tag("[app ] x", "") == "[app ] x"


def test_language_names_and_missing_table_fallback() -> None:
    assert text.LANGUAGE_NAMES["en"] == "English" and len(text.LANGUAGE_NAMES) == 28
    assert text.has_table("en") and text.has_table("en-GB") and text.has_table("EN_us")
    assert not any(text.has_table(language) for language in {*text.LANGUAGE_NAMES, UNKNOWN, ""} - {"en"})
    assert text.yes_no("yes", "de") == "unclear" and text.stop_phrase("stop", "de") == "none"
    assert not text.is_backchannel("mm-hm", "de", voice_audible=True) and not text.status_question("is it done yet", "de")
    assert text.promise_phrase("let me check", "de") is None and text.claim_phrase("i've booked it", "de") is None
    assert not text.correction_marker("actually", "de") and not text.farewell("goodbye", "de")
    assert text.has_content_word("hallo", "de") and not text.has_content_word("...", "de")    # no word is known to be empty
    assert text.key_words("wir haben ungefähr 3 davon", "de") == ["3"]


def test_did_you_mean() -> None:
    assert text.did_you_mean("grteeting", ["greeting", "model"]) == "greeting" and text.did_you_mean("zzz", ["model"]) is None


def test_expect_builders() -> None:
    clip = d.Clip("Calls are recorded, twenty four hours a day.", b"")
    assert d.mentions("3 pm", "three").match("Shall we say 3 p.m.?") and not d.mentions("3 pm").match("At 13 pm")
    assert d.matches(r"order \d+").match("it is order 42 now") and not d.matches(r"order \d+").match("it is order two")
    conveys = d.conveys("Your order 42 arrives on Tuesday.")
    assert conveys.match("That is order forty-two, coming Tuesday.") and not conveys.match("It is on its way today.")
    assert d.conveys("All sorted.").match("It is done") and not d.conveys("All sorted.").match("Done now")
    carries = d.carries(["42", "4,999", "Dana Reyes"])
    assert carries.match("Refund 4999 cents on order forty two for Dana Reyes?")
    assert not carries.match("Refund on order 42 for Dana Reyes?")          # every value is required
    assert not carries.match("Refund 4999 cents on order 421 for Dana Reyes?")
    assert d.any_speech().match("Hello, Bright Dental") and not d.any_speech().match("Hello there")
    assert d.words_of(clip).match("calls are recorded 24 hours a day")
    assert not d.words_of(clip).match("calls are recorded all day") and d.words_of(clip, max_wer=0.6).match("calls are recorded all day")
    for told in ["That is Dana's.", "It's at Macy's on 5th.", "Ask for Mr. O'Neil, room twenty-one.", "The U.S. office, 3p.m.",
                 "Your total is 4,999 cents; that one is Reyes-Lopez's."]:
        assert text.key_words(told) and d.conveys(told).match(told), told          # said word for word, it is conveyed
        assert d.carries(text.key_words(told)).match(told), told
    rng = random.Random(3)
    pieces = ["Dana's", "Dana", "order", "42", "forty-two", "twenty one", "Tuesday.", "U.S.", "3p.m.", "4,999", "O'Neil,", "Dr.",
              "Reyes-Lopez's", "that one", "ONE", "\"Quoted\"", "(Bracket)", "well-known", "I", "it's", "$5.50", "v2.1", "caf\u00e9",
              "\u4e88\u7d04", "the", "your", "booking", "1st", "seventy-", "-one", "twenty\u2011one", "don't", "rock'n'roll"]
    for _ in range(1_000):                                  # whatever the text, each of its keys is one of its words
        told = " ".join(rng.choice(pieces) for _ in range(rng.randrange(1, 9)))
        assert not text.key_words(told) or d.carries(text.key_words(told)).match(told), told
    refund = d.never(d.mentions("refund"))
    assert refund.polarity == "must_not" and refund.match("a refund is due") and not refund.match("nothing is due")


def test_replies_fail_closed() -> None:
    """A yes that was not meant is the expensive mistake: it runs a write. A missed yes is asked again."""
    for case in ["make sure it's the right card", "I am sure it was Friday", "definitely Friday", "of course it was Friday",
                 "correct that to Friday", "sure, Friday is fine", "yes which one", "right now", "that one", "Friday is fine"]:
        assert text.yes_no(case) == "unclear", case
    for case in ["it hasn't been confirmed", "I didn't say yes", "yes I haven't changed my mind", "definitely not",
                 "of course not", "no why would I", "yes, cancel that", "that isn't right", "yeah no"]:
        assert text.yes_no(case) == "no", case
    for case in ["do it", "Do it.", "yes I'm sure", "I'm sure", "sure thing", "sounds great", "that works for me",
                 "go for it", "ok then", "Sure, that works", "of course", "correct", "Absolutely, go ahead."]:
        assert text.yes_no(case) == "yes", case

    table = text._TABLES["en"]
    rng = random.Random(5)
    plain = ["friday", "the", "card", "two", "morning", "my", "order"]
    for _ in range(2_000):
        words = [rng.choice([*table.yes, *table.yes_alone, *table.yes_fillers, *plain]) for _ in range(rng.randrange(1, 5))]
        spoiler = rng.choice([*table.no, *table.stop, *table.reservations, "hasn't", "wouldn't", "?", "long", ""])
        if spoiler == "long":
            words += ["friday"] * 9                         # more than eight words
        elif spoiler:
            words.insert(rng.randrange(len(words) + 1) if spoiler != "?" else len(words), spoiler)
        reply = " ".join(words).replace(" ?", "?")
        verdict = text.yes_no(reply)
        if spoiler:
            assert verdict != "yes", reply
        elif set(words) <= {*table.yes, *table.yes_alone} and len(reply.split()) <= 8:
            assert verdict == "yes", reply                  # and a plain yes stays a yes
        if verdict == "yes":
            assert text.stop_phrase(reply) != "only" and text.yes_no(reply + "?") != "yes", reply


def test_stop_only_when_nothing_else_is_said() -> None:
    table = text._TABLES["en"]
    rng = random.Random(9)
    for _ in range(1_000):
        stop = rng.choice(table.stop)
        before = [rng.choice(table.stop_fillers) for _ in range(rng.randrange(3))]
        after = [rng.choice(table.stop_fillers) for _ in range(rng.randrange(3))]
        said = " ".join([*before, stop, *after])
        assert text.stop_phrase(said) == "only", said
        assert text.stop_phrase(f"{said} the delivery on Friday") in ("begins", "none"), said      # more words: not a stop
        assert text.stop_phrase(" ".join([*before, stop, "by the shop"])) == "begins", said
        assert text.stop_phrase(f"don't {stop}") == "none" and text.stop_phrase(f"never {stop} me") == "none", said
        for cut in range(1, len(said.split()) + 1):         # a partial transcript never reads "only" and then "none"
            partial = " ".join(said.split()[:cut])
            if text.stop_phrase(partial) == "only":
                assert text.stop_phrase(said) != "none", (partial, said)
    for pause in table.pause:                               # a pause word silences the voice and never stops work
        assert text.stop_phrase(pause) == "begins" and text.stop_phrase(f"no {pause} please") == "begins", pause
    assert text.stop_phrase("shut up") == "begins" and text.stop_phrase("stop " * 30) == "only"


def test_detectors_on_ordinary_speech() -> None:
    question = text.trailing_question
    for said in ["Do it", "do that please", "Have it sent", "do the booking", "have a nice day", "will do", "is fine"]:
        assert question(said) is None, said                 # an order or a statement, not a question
    for said in ["Do you want that", "have you got it", "Is the booking done", "Okay and what day", "Can I get your name please"]:
        assert question(said) == said, said
    for said in ["I'll take a look.", "Let me have a quick look", "Okay, booking that now.", "Sure thing, looking that up.",
                 "No problem, I'll check that.", "Not a problem, let me check."]:
        assert text.promise_phrase(said) is not None, said
    for said in ["Let me get this straight.", "I don't think I'll book that.", "I'm looking forward to it.",
                 "Can you tell me if I'll check?", "I can't promise I'll send it."]:
        assert text.promise_phrase(said) is None, said
    for said in ["Your appointment is booked.", "The booking is confirmed.", "That's been cancelled.", "I booked it.",
                 "I went ahead and cancelled it.", "Your order was placed.", "Done.", "Okay, booked!", "Your card was charged."]:
        assert text.claim_phrase(said) is not None, said
    for said in ["That slot is already booked.", "I can't say it's booked.", "Can you confirm it's booked?", "Well done!",
                 "Is your order placed?", "It isn't that I've booked it.", "Has it been booked?", "It will be booked."]:
        assert text.claim_phrase(said) is None, said        # "taken", negated, asked or still to come
    for said in ["still working?", "you still there", "will it take long", "is this going to take long?", "Do you have an update?"]:
        assert text.status_question(said), said
    for said in ["there", "still", "will it take long to fly there", "you working on Friday"]:
        assert not text.status_question(said), said
    for said in ["nope, Friday", "I said Friday", "that's wrong", "that's not what I said", "hold on, the other card"]:
        assert text.correction_marker(said), said
    for said in ["no need", "no, I'm good", "no it's fine", "no way", "not yet", "I have no idea"]:
        assert not text.correction_marker(said), said
    for said in ["go ahead", "sounds good", "I think so", "sorry?", "excuse me", "you too", "I see", "I know"]:
        assert not text.has_content_word(said), said        # fillers do not revise a running task
    for said in ["the second one", "book it", "can you help me", "why"]:
        assert text.has_content_word(said), said
    assert text.farewell("see ya") and text.farewell("See you Friday!") and not text.farewell("I see you are busy")
    words = text.number_words_to_digits                     # "that one" is a pronoun: no "1" has to be heard for it
    assert words("Shall I cancel that one? No one else, the one two.") == "Shall I cancel that one? No one else, the one 2."
    assert words("one of them, just one") == "1 of them, just 1" and text.key_words("That One or This One") == []
    assert not text.is_backchannel("M") and text.is_backchannel("mm")       # a spelled letter is speech


def test_a_language_is_one_table_entry(monkeypatch: pytest.MonkeyPatch) -> None:
    """The table format of _Table, used for a language that is not shipped: no detector has English in its code."""
    spanish = text._Table(
        numbers={"uno": 1, "dos": 2, "veinte y uno": 21}, stop_words=frozenset({"entonces"}),
        small_words=frozenset({"hola", "gracias", "s\u00ed", "no", "mi", "el"}), stop=("para", "olv\u00eddalo"),
        pause=("espera",), stop_fillers=("no", "por favor"), yes=("s\u00ed", "claro"), yes_alone=("vale",),
        yes_fillers=("gracias",), no=("no", "nunca"), negation_re=r"tampoco", reservations=("pero",), unsure=("no s\u00e9",),
        question_re=r"(?:puedo|quiere) \w+", pronoun_one_re=r"\b(ese|este) uno\b", backchannel_re=r"mm+|aj\u00e1",
        backchannel_audible_re=r"vale|ya", status_re=r"ya est\u00e1(?: listo)?", promise_re=r"d\u00e9jeme ver|voy a \w+",
        claim_re=r"ya (?:est\u00e1|qued\u00f3) \w+", unmeant_re=r"\b(?:si|cuando)\b", unless_re=r"cuando usted\b",
        correction_re=r"mejor|perd\u00f3n", farewell_re=r"adi\u00f3s|hasta luego")
    monkeypatch.setattr(text, "_TABLES", {**text._TABLES, "es": spanish})
    assert text.has_table("es") and text.has_table("es-MX") and not text.has_table("pt")
    assert text.number_words_to_digits("veinte y uno y dos", "es") == "21 y 2"
    assert text.key_words("Entonces llega el pedido dos, ese uno.", "es") == ["llega", "pedido", "2"]
    assert [text.stop_phrase(said, "es") for said in ["\u00a1Para!", "no, para, por favor", "para el coche hoy", "espera",
                                                      "no pares"]] == ["only", "only", "begins", "begins", "none"]
    assert [text.yes_no(said, "es") for said in ["S\u00ed.", "vale, gracias", "gracias", "s\u00ed, pero ma\u00f1ana", "no",
                                                 "para", "no s\u00e9", "s\u00ed tampoco", "\u00bfs\u00ed?"]] == [
        "yes", "yes", "unclear", "unclear", "no", "no", "unclear", "no", "unclear"]
    assert text.trailing_question("Puedo reservar", "es") == "Puedo reservar" and text.trailing_question("Reservo", "es") is None
    assert text.is_backchannel("Mm, aj\u00e1.", "es") and not text.is_backchannel("vale", "es")
    assert text.is_backchannel("vale, ya", "es", voice_audible=True)
    assert text.status_question("\u00bfYa est\u00e1 listo?", "es") and not text.status_question("ya est\u00e1 listo el coche", "es")
    assert text.promise_phrase("Claro. D\u00e9jeme ver.", "es") == "d\u00e9jeme ver"
    assert text.promise_phrase("Si quiere, voy a reservar.", "es") is None
    assert text.claim_phrase("Ya qued\u00f3 reservado.", "es") == "ya qued\u00f3 reservado"
    assert text.claim_phrase("Ya qued\u00f3 reservado cuando usted llame.", "es") is None
    assert text.correction_marker("mejor el viernes", "es") and not text.correction_marker("el viernes", "es")
    assert text.farewell("\u00a1Adi\u00f3s!", "es") and not text.farewell("hola", "es")
    assert not text.has_content_word("hola, gracias", "es") and text.has_content_word("hola, mi pedido", "es")
    assert text.yes_no("yes", "es") == "unclear" and text.stop_phrase("stop", "es") == "none"      # and no English leaks in


def test_a_number_is_the_same_however_it_is_said() -> None:
    for told, said, wrong in (
            ("Your room is 204.", "Your room is two oh four.", "Your room is two oh five."),
            ("Room 1204 is ready.", "Room twelve oh four is ready.", "Room twelve four is ready."),
            ("Zip is 90210.", "Zip is nine oh two one oh.", "Zip is nine oh two one."),
            ("Your bus is at 14:05.", "Your bus is at two oh five.", "Your bus is at two fifty."),
            ("Your bus leaves 14:05.", "Your bus leaves 2 oh 5 p.m.", "Your bus leaves 2 oh 6 p.m."),
            ("Your rate is 4.25%.", "Your rate is four point two five percent.", "Your rate is four point two six percent."),
            ("The fee is 0.075.", "The fee is zero point oh seven five.", "The fee is zero point seven five."),
            ("It is on March 31, 2026.", "It is on March thirty-first, twenty twenty-six.", "It is on March thirty-first, twenty twenty-seven."),
            ("It is on March 5 at 10 AM.", "It is on March fifth ten AM.", "It is on March sixth ten AM."),
            ("Since 1985.", "Since nineteen eighty-five.", "Since nineteen fifty-eight."),
            ("Flight BA117 is late.", "Flight BA 117 is late.", "Flight BA 171 is late."),
            ("It is 5km away.", "It is five kilometers away.", "It is nine kilometers away."),
            ("Rooms cost 100 to 200 dollars.", "Rooms cost between one hundred and two hundred dollars.", "Rooms cost 102 dollars."),
            ("It costs $250.", "It costs two hundred and fifty.", "It costs two hundred and fifteen."),
            ("It costs $45.05.", "It costs forty-five dollars and five cents.", "It costs forty-five dollars and fifty cents."),
            ("It costs $49.9.", "It costs forty-nine dollars and ninety cents.", "It costs forty-nine dollars and nine cents."),
            ("It is $1.5 million.", "It is one point five million dollars.", "It is one million dollars."),
            ("The train leaves at 13:00.", "The train leaves at one.", "The train leaves at eleven."),
            ("The train leaves at one thirty.", "The train leaves at 1:30.", "The train leaves at two thirty."),
            ("Take pill one twice.", "Take pill 1 twice.", "Take pill two twice."),
            ("Be there at one.", "Be there at 1 PM.", "Be there at two."),
            ("Your table is at 9:30.", "Your table is at nine thirty.", "Your table is at nine, for thirty people.")):
        assert d.conveys(told).match(said), (told, said)
        assert not d.conveys(told).match(wrong), (told, wrong)
    for said, digits in (("two thirty minute slots", "2 30 minute slots"), ("nine, ten and eleven", "9, 10 and 11"),
                         ("Oh, four people", "Oh, 4 people"), ("ten twenty thirty", "10 20 30")):
        assert text.number_words_to_digits(said) == digits, said
    assert text.number_words_to_digits("one hundred and twenty thousand") == "120000"
    for told in ("You have one booking.", "I found one slot on Friday.", "There's one left on Friday."):
        assert "1" not in text.key_values(told) and "1" in text.key_words(told), told


def test_what_contradicts_a_line() -> None:
    for told, heard, clash in (
            ("at 3 PM", "at three AM", True), ("at 15:00", "at three in the morning", True), ("at 3 PM", "at three", False),
            ("at 15:30", "at three thirty in the afternoon", False), ("at 9:30 AM", "at 9:30 pm", True), ("at 12 PM", "at 12 AM", True),
            ("at 3 PM", "at three in the afternoon", False), ("at 4 PM", "at four in the evening", False), ("from 9 AM to 3 PM", "from nine AM until three PM", False),
            ("at 3", "at 3 AM", False), ("You have one booking.", "You have two bookings.", True),
            ("You have one booking.", "You have a booking.", False), ("You have one booking at 3.", "One booking, at three.", False),
            ("Le train part \u00e0 13:00", "Le train part \u00e0 1 AM", False)):
        assert text.clashes(told, heard, UNKNOWN if "train" in told else "en") is clash, (told, heard)


FRIDAY, DANA = "Shall I book Friday at 3 PM?", "Shall I book a haircut with Dana on Thursday at 15:30?"
CANCEL, MOVE = "Shall I cancel order 7?", "Shall I move your appointment to Tuesday morning at 9:30?"


@pytest.mark.parametrize("question, replies", [
    (FRIDAY, ["Yes.", "Yes, please schedule it.", "Yes, three o'clock.", "Yes, 3 p.m.", "Friday works for me.", "Yes, Friday works.",
              "Yes, book the appointment.", "Yes, by all means.", "Yes, please proceed.", "Yes, that suits me.", "That sounds great.",
              "Yes, excellent.", "Yes, Friday afternoon at three.", "Go ahead and book it.", "Sure, Friday at three.", "I agree.",
              "Yes, I would like that.", "Yes, make the booking.", "Of course, go ahead."]),
    ("Shall I book Friday at 15:00?", ["Yes, 3 PM.", "Yes, at three in the afternoon.", "Yes, 15:00."]),
    (DANA, ["Yes, three thirty.", "Yes, Thursday at 3:30.", "Yes, 3:30 PM.", "Yes, with Dana please."]),
    (MOVE, ["Yes, nine thirty in the morning.", "Yes, 9:30 a.m.", "Yes, change it.", "Yes, reschedule it."]),
    (CANCEL, ["Yes, cancel it.", "Yes, delete it.", "Yes, I want it cancelled.", "Yes, order number seven."]),
    ("Shall I go ahead with cancelling the order: order 7?", ["Yes, cancel it.", "yes cancel"]),
    ("Shall I go ahead with the cancellation of order 7?", ["Yes, cancel it."]), ("Shall I delete order 7?", ["Yes, cancel it."]),
    ("Shall I stop the subscription?", ["Yes, cancel it.", "Yes, stop it.", "Yes, end it."]),
    ("Shall I book a table for 4 people on Friday at 7 PM?", ["Yes, for four at seven.", "Yes, 4 people.", "Yes, 7 PM."]),
    ("Shall I change your flight to March 5th?", ["Yes, the fifth.", "Yes, March 5."]),
])
def test_a_yes_in_the_callers_own_words(question: str, replies: list[str]) -> None:
    for reply in replies:
        assert text.reply_to(question, reply) == "yes", reply
        assert text.reply_to(question, reply.rstrip(".").lower().replace(",", "")) == "yes", reply      # as some transcripts write


@pytest.mark.parametrize("question, replies", [
    (FRIDAY, ["Yes, let me ask my wife.", "Yes, I'll call you back.", "Yes, just a moment.", "Yes, too late.", "Yes, skip it.",
              "Yes, Friday at noon.", "Yes, the week after.", "Yes, 3 AM.", "yes with tom", "Yes, the third.", "Yes, for three.",
              "Yes, Friday morning.", "Yes, Friday evening.", "Yes, before three.", "Yes, any Friday.", "Yes, leave it.", "Yes, hello.",
              "Yes, it's me.", "Yes, Friday at three thirty.", "yes can you repeat that", "Yes, Friday and Saturday.", "Friday"]),
    ("Shall I book Thursday at 15:30?", ["Yes, Thursday at three.", "Yes, at 15:00.", "Yes, 3:30 AM."]),
    (MOVE, ["Yes, at nine.", "Yes, 9:30 PM.", "Yes, Tuesday afternoon.", "Yes, change it to 10."]),
    (CANCEL, ["Yes, keep it.", "Yes, keep the order.", "Yes, cancel all of them.", "Yes, cancel the call.", "Cancel it.",
              "Yes, order 70.", "Yes, half the order."]),
    ("Shall I book a table for 4 people on Friday at 7 PM?", ["Yes, for 7.", "Yes, at four.", "Yes, 7 people.", "Yes, 4 PM."]),
    ("Shall I transfer $250 to Dana?", ["Yes, 250 euros.", "Yes, $25.", "Yes, 250 each.", "Yes, to her."]),
])
def test_a_yes_that_says_anything_else_is_unclear(question: str, replies: list[str]) -> None:
    for reply in replies:
        assert text.reply_to(question, reply) == "unclear", reply
        assert text.reply_to(question, reply.rstrip(".").lower().replace(",", "")) == "unclear", reply
