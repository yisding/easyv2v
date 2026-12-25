"""Text matching: normalising, key words, sentence splitting and the per-language phrase detectors. All pure."""

from __future__ import annotations

import difflib
import functools
import itertools
import re
import unicodedata
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal

LANGUAGE_NAMES: Mapping[str, str] = {
    "ar": "Arabic", "cs": "Czech", "da": "Danish", "de": "German", "el": "Greek", "en": "English", "es": "Spanish",
    "fi": "Finnish", "fr": "French", "he": "Hebrew", "hi": "Hindi", "hu": "Hungarian", "id": "Indonesian",
    "it": "Italian", "ja": "Japanese", "ko": "Korean", "nl": "Dutch", "no": "Norwegian", "pl": "Polish",
    "pt": "Portuguese", "ro": "Romanian", "ru": "Russian", "sv": "Swedish", "th": "Thai", "tr": "Turkish",
    "uk": "Ukrainian", "vi": "Vietnamese", "zh": "Chinese",
}


@dataclass(frozen=True, slots=True, kw_only=True)
class _Table:
    """The phrases of one language. To add a language, add one entry to `_TABLES`; no code changes.

    Tuples and sets hold plain phrases as normalise() writes them: lower case, no punctuation, a space for a hyphen.
    A field named `*_re` is a regular expression over normalised text, matched on whole words. An empty field switches
    its detector off. Every detector errs towards the harmless mistake, which its comment names."""
    numbers: Mapping[str, int] = field(default_factory=dict)       # every number word 0-99: {"twenty one": 21}
    signs: Mapping[str, str] = field(default_factory=dict)         # {"$": "dollars"}: "$45" is said "45 dollars"
    scales: tuple[tuple[str, int], ...] = ()      # small first; group 1 is how many: "2 hundred and 50" is 250
    figures: tuple[tuple[str, str], ...] = ()     # other spellings of a number, once its words are digits: "5th" is 5
    pieces_re: str = ""                           # group 1 is one number said in pieces: "20 26". Other matches stay
    time_re: str = ""                             # groups 1 and 2 are the hour and the minutes: "3 30". The same
    article_one_re: str = ""                      # group 1 comes before a "one" that only means "a": "have one booking"
    halves: Mapping[str, range] = field(default_factory=dict)      # part of the day -> its hours: {"am": range(12)}
    halves_re: str = ""                           # a time with such a word: group 1 is the time, group 2 the word
    day_re: str = ""                              # a day of the month, which is not the same as a number: "the third"
    stop_words: frozenset[str] = frozenset()      # words of five letters or more that say nothing about the content
    small_words: frozenset[str] = frozenset()     # fillers, greetings, thanks, pronouns: an utterance of these is empty
    stop: tuple[str, ...] = ()                    # stops the voice and the work
    pause: tuple[str, ...] = ()                   # stops the voice; alone it never stops work
    stop_fillers: tuple[str, ...] = ()            # ignored around a stop phrase: "no", "please"
    yes: tuple[str, ...] = ()                     # yes, also inside a longer reply
    yes_alone: tuple[str, ...] = ()               # yes only when nothing else is said. A missed yes is asked again
    yes_answers: tuple[str, ...] = ()             # the same, and also no yes next to words of the question: "it is"
    yes_fillers: tuple[str, ...] = ()             # ignored around a yes_alone phrase; never a yes themselves: "thanks"
    plain: tuple[str, ...] = ()                   # adds nothing to a yes. Any other word that the question lacked does
    binds: tuple[str, ...] = ()                   # gives a number another meaning: "for 3" is not "at 3"
    same_act: tuple[frozenset[str], ...] = ()     # words for one act: whoever asks with one is answered with any
    endings_re: str = ""                          # what a question and its answer differ in: "cancelling", "cancelled"
    no: tuple[str, ...] = ()
    calls_off: tuple[str, ...] = ()               # a no, as every stop phrase is, unless the question used the word
    negation_re: str = ""                         # every other word that negates: "hasn't". In a reply it is a no
    reservations: tuple[str, ...] = ()            # "but", "instead", "which": a yes with one of these is unclear
    picks: tuple[str, ...] = ()                   # "next", "other": the same, unless the question used the word
    unsure: tuple[str, ...] = ()                  # "i don't know", "not a problem": unclear although it contains a no
    question_re: str = ""                         # how a question starts, for text without punctuation
    pronoun_one_re: str = ""                      # where a number word is no number: "that one"
    backchannel_re: str = ""                      # listening noises, whoever is speaking
    backchannel_audible_re: str = ""              # words that are a backchannel only while the voice is audible
    status_re: str = ""                           # the WHOLE utterance asks how the work is going
    promise_re: str = ""                          # the voice says it is about to do work
    claim_re: str = ""                            # the voice says work is finished
    unmeant_re: str = ""                          # before a promise or a claim: "if", "never"
    unless_re: str = ""                           # after a promise or a claim: "once you ..."
    correction_re: str = ""                       # an extra match only revises a task with the words it already has
    farewell_re: str = ""


_UNITS = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen " \
         "seventeen eighteen nineteen".split()
_TENS = "twenty thirty forty fifty sixty seventy eighty ninety".split()
_ORDINALS = "third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth thirteenth fourteenth fifteenth " \
            "sixteenth seventeenth eighteenth nineteenth".split()        # "first", "second" only in a date: "one second"
_MONTHS = "january|february|march|april|june|july|august|september|october|november|december"           # "you may first ..."
_DAY = rf"(?:(?:twenty|thirty)[ -])?(?:first|second|{'|'.join(_ORDINALS)})|(?:twent|thirt)ieth|\d{{1,2}}(?:st|nd|rd|th)"
_UNIT = r"(?:minute|hour|day|night|week|month|year|dollar|euro|pound|cent|pence|people|person)"
# No number in pieces: the day of a month and what follows it, or a longer row of numbers. Its alternatives go on
_ROW = rf"\b(?:may|{_MONTHS}) (?:the )?\d{{1,2}}\b|(?<![\w.,:])(?:(?:\d{{1,2}} ){{2,}}\d{{1,2}}(?![\w.,:])"
_WORK = r"(?:check|look(?! forward)|see(?! you)|find|book|rebook|cancel|change|move|update|reschedule|schedule|arrange|sort|pull|" \
        r"verify|send|order|refund|transfer|connect|process|fix|set|add|search|fetch|submit|reserve|issue|remove|pass|" \
        r"take care|(?:take|have) a (?:quick )?look|ask(?! you)|get(?! your| this straight)|put(?! it this)|make(?! sure you))"
_DONE = r"(?:booked|rebooked|cancelled|canceled|changed|moved|updated|rescheduled|scheduled|arranged|refunded|sent|" \
        r"ordered|transferred|processed|submitted|reserved|issued|removed|added|placed|paid|charged|confirmed|fixed|sorted|" \
        r"taken care of|completed)"
_DOING = r"(?:checking|looking|booking|cancelling|canceling|searching|pulling|updating|changing|moving|working)"

_TABLES: Mapping[str, _Table] = {"en": _Table(
    numbers={**{word: value for value, word in enumerate(_UNITS)},
             **{word: 10 * value for value, word in enumerate(_TENS, 2)},
             **{f"{tens} {unit}": 10 * value + _UNITS.index(unit)
                for value, tens in enumerate(_TENS, 2) for unit in _UNITS[1:10]},
             **{word: value for value, word in enumerate(_ORDINALS, 3)},
             **{f"{tens[:-1]}ieth": 10 * value for value, tens in enumerate(_TENS, 2)},
             **{f"{tens} {place}": 10 * value + unit for value, tens in enumerate(_TENS, 2)
                for unit, place in enumerate(["first", "second", *_ORDINALS[:7]], 1)}},
    signs={"$": "dollars", "\u20ac": "euros", "\u00a3": "pounds", "%": "percent"},
    scales=((r"(?:(\d+)|a) hundred", 100), (r"(?:(\d+)|a) thousand", 1000)),
    figures=((r"\b(\d+)(?:st|nd|rd|th)\b", r"\1"),
             (r"\b((?:at|by|until|till|from|to|before|after|around|about) \d\d?) oh? (\d)\b(?! \d)", r"\1:0\2"),        # "at 2 oh 5"
             (r"\b(\d\d?) oh? (\d)(?= [ap]\.?m\b)", r"\1:0\2"),
             (r"\b(\d\d) oh? (?=\d\b)", r"\g<1>0"), (r"(?:(?<=\b\d )|(?<=point ))oh?(?= \d\b)", "0"),       # "2 oh 4", "10 oh 5"
             (r"\boh?(?= \d \d\b)|(?<=\b\d \d )oh?\b", "0"), (r"\b(\d+) point (\d+)\b", r"\1.\2"),
             (r"\((\d{3})\) ?(?=\d{3}\b)", r"\1 "),                   # "(555) 123-4567"
             (r"\b0(\d)(?=:\d\d\b)", r"\1"), *((rf"\b{hour}(?=:\d\d\b)", str(hour - 12)) for hour in range(13, 24)),   # "15:30"
             *((rf"\b{word}(?= of (?:may|{_MONTHS})\b)|(?P<month>\b(?:{_MONTHS}) (?:the )?){word}\b", rf"\g<month>{day}")
               for word, day in (("first", 1), ("second", 2))),
             (r"\b(\d{1,2}):00\b", r"\1"), (r"\.00?(?= (?:dollar|euro|pound))", ""),
             (r"(\.\d)(?= (?:dollar|euro|pound)s?\b(?! (?:thousand|million|billion)))", r"\g<1>0"),
             (r"\b(\d+) (dollar|euro|pound)s? and (\d) (?:cents?|pence)\b", r"\1.0\3 \2s"),
             (r"\b(\d+) (dollar|euro|pound)s? and (\d\d) (?:cents|pence)\b", r"\1.\3 \2s")),
    pieces_re=rf"{_ROW}|(\d+\.\d(?: \d\b)+|(?:1[3-9]|[2-9]\d) [1-9]\d)(?!\w|[.,:]\d|[ -]{_UNIT}))",      # "20 26", "4.2 5"
    time_re=rf"{_ROW}|(\d|1[0-2]) ([0-5]\d)(?!\w|[.,:]\d|[ -]{_UNIT}))",
    article_one_re=r"((?:^|[.!?] |\b(?:have|has|had|is|was|got|find|found|see|with|and|only|just|also|still) |there's ))one"
                   rf"(?= (?!(?:{'|'.join([*_UNITS, *_TENS, *_ORDINALS])}|hundred|thousand|million|point|oh?|or|and|to|through|by|"
                   r"am|pm|a\.m|p\.m|o'clock|twice)\b)[a-z])",
    halves={"am": range(12), "morning": range(12), "pm": range(12, 24), "afternoon": range(12, 18), "evening": range(16, 24)},
    halves_re=r"(\d+)(?: o'clock)?(?: in the| this| on \w+| \w+day)? (am|pm|morning|afternoon|evening)",
    day_re=rf"\b(?:{_DAY}|(?:may|{_MONTHS}) \d{{1,2}}|\d{{1,2}} (?:of )?(?:may|{_MONTHS}))\b",
    stop_words=frozenset(
        "about above actually after again against almost along already alright also although always another anyone "
        "anything around because become becomes been before behind being below between beyond both cannot certainly "
        "could couldn't currently definitely didn't doesn't doing during either enough especially every everyone "
        "everything exactly first found further getting given giving goes going great happy haven't having hello "
        "herself himself however indeed instead itself just later least let's little maybe might moment myself "
        "neither never nothing often other others otherwise ourselves perfect perhaps please possible probably quite "
        "rather ready really right shall should shouldn't simply since someone something sometimes sorry sorted still such "
        "sure thank thanks that their theirs them themselves then there these they thing things think those though "
        "through today together toward towards under unless until upon using very wants wasn't welcome were weren't "
        "whatever when where whether which while whole whose will with within without won't would wouldn't your yours "
        "yourself".split()),
    small_words=frozenset(
        "a ah all alright am an and are as at be been bit bye can can't could did didn't do does doesn't don't evening "
        "er fine for from good goodbye got great had has have he hello her hey hi him his hm hmm i if in is isn't "
        "it just lot lovely ma'am madam me mhm mm morning much my nice no not now of oh ok okay on or our perfect "
        "please right she should sir so some sure thank thanks that the their them then there they this those to uh "
        "um up us very was we welcome well were what will with won't would yeah yep yes you your "
        "afternoon day nope cool appreciate cheers "
        "ahead excuse go guess know pardon see sorry sounds think too yup".split()),          # "go ahead", "i see"
    stop=("stop", "stop it", "stop that", "stop this", "stop there", "stop now", "cancel that", "cancel it",
          "never mind", "nevermind", "forget it", "forget that", "forget about it", "forget about that"),
    pause=("wait", "hold on", "hang on", "one second", "one moment", "be quiet", "shut up"),
    stop_fillers=("no", "please", "ok", "okay", "uh", "um", "oh", "hey", "just", "yeah", "thanks", "thank you"),
    yes=("yes", "yeah", "yep", "yup", "go ahead", "please do", "that's right", "that is right", "that's fine",
         "that's correct", "that is correct", "sounds good", "i confirm", "confirmed"),
    yes_alone=("sure", "sure thing", "of course", "absolutely", "definitely", "certainly", "correct", "i'm sure",
               "i am sure", "ok", "okay", "alright", "all right", "fine", "it's fine", "that works", "that works for me",
               "works for me", "do it", "do that", "book it", "go for it", "let's do it", "right", "great", "perfect",
               "exactly", "please", "good", "sounds great", "sounds perfect", "that would be great", "that'd be great",
               "that's good", "that's great", "that's perfect", "confirm", "affirmative", "that is fine", "that's okay",
               "works", "works great", "suits me", "that suits me", "that'll work", "that will work", "that'll do", "that will do",
               "sounds lovely", "sounds wonderful", "that sounds good", "that sounds great", "by all means", "for sure",
               "excellent", "wonderful", "awesome", "brilliant", "lovely", "i agree", "agreed", "indeed", "totally", "proceed",
               "lock it in", "i'm absolutely sure"),
    yes_answers=("you can", "you may", "i do", "i would", "it is"),
    yes_fillers=("uh", "um", "oh", "well", "then", "thanks", "thank you", "sir", "ma'am"),
    plain=("i am", "i think", "i think so", "i suppose so", "go ahead and", "for me", "by me", "with me", "very much", "so much",
           "a lot", "right away", "right now", "immediately", "as planned", "as soon as possible", "one",
           "that time", "that day", "that date", "that slot", "make the", "like a plan", "me in", "put me down",
           "mm hm", "mm hmm", "mhm", "uh huh", "hmm", "o'clock", "all good", "cool", "super", "fantastic", "number", "sounds",
           "it", "that", "this", "the", "a", "an", "i", "i'd", "we", "we'd", "you", "is", "be", "that's", "it's", "would", "will",
           "do", "just", "now", "please", "at", "on", "for", "in", "to", "of", "with", "my", "our", "like", "love", "want", "me", "us",
           "let's", "good", "really"),
    binds=("for", "in", "to", "with", "by"),
    same_act=(frozenset("book booking schedule scheduling reserve reservation appointment arrange slot".split()),
              frozenset("cancel cancellation delete deletion remove removal stop end terminate".split()),
              frozenset("move reschedule change shift".split()), frozenset("transfer send pay payment money".split()),
              frozenset("order buy purchase".split())),
    endings_re=r"(?<=\w\w\w)(?:ing|ed|es|s|e)$",
    no=("no", "nope", "nah", "not", "never", "cannot", "uh uh", "wrong", "incorrect", "negative", "neither"),
    calls_off=("cancel",),
    negation_re=r"\w+n't",
    reservations=("but", "except", "instead", "unless", "however", "although", "if", "rather", "actually",
                  "make it", "make that", "only", "wait", "hold on", "hang on", "one moment", "one second", "what", "which",
                  "why", "when", "where", "who", "how", "it's me", "it is me", "this is me"),
    picks=("change", "first", "later", "next", "other", "another", "different", "earlier", "morning", "evening"),
    unsure=("don't know", "do not know", "not sure", "maybe", "perhaps", "i guess", "might", "not a problem",
            "no problem", "no worries", "why not", "don't mind", "let me think", "depends", "pardon", "say again",
            "didn't hear", "didn't catch", "don't understand"),
    question_re=r"(?:(?:so|and|ok|okay) )*(?:"
                r"(?:shall|should|can|could|may|would|will|does|did|is|are|was|has) "
                r"(?:i|you|we|it|that|this|they|there|he|she|the|your|my)|(?:do|have) (?:i|you|we|they)|"      # not "do it"
                r"(?:what|which|when|where|who|how|why)(?:'s| is| are| "
                r"do| does| did| can| would| should| will| time| day| much| many| long| about| else))",
    pronoun_one_re=r"\b(?:this|that|which|another|the|any|each|every|no|other|next|last|new) one\b",
    backchannel_re=r"mm+|m+ ?h+m+|h+m+|uh huh|uh(?! uh)|u+m+|a+h+|o+h+|aha|er+m*",       # not "m", a letter
    backchannel_audible_re=r"right|ok|okay|yeah|yep|yup|sure|i see|got it|cool|great|nice|alright|all right|gotcha|perfect",
    status_re=r"(?:(?:so|and|ok|okay|hey|hello|hi|sorry|um|uh|well|yes|yeah) )*(?:"
              r"(?:is|are) (?:it|that|this|you|we|they)(?: all| nearly| almost)? (?:done|ready|finished|booked|sorted|there)"
              r"(?: yet| now| already)?|(?:is )?(?:it )?done yet|ready yet|"
              r"(?:are )?you (?:still )?(?:there|with me|working(?: on (?:it|that|this))?|looking|checking|on it)(?: still)?|"
              r"still (?:there|working|looking|checking)|how (?:much longer|long)"
              r"(?: (?:will|is|does|would) (?:it|this|that)(?: going to| gonna)? (?:take|be))?(?: now)?|"
              r"(?:is|will|does) (?:it|this|that) (?:going to |gonna )?take (?:much )?(?:long|longer)|"
              r"how(?:'s| is) (?:it|that|this) (?:going|coming(?: along)?)|(?:is there |do you have |have you )?(?:any|an|got any) "
              r"(?:news|update|updates|progress|luck)(?: yet| on that| on it)?|"
              r"what(?:'s| is) (?:happening|going on|taking so long|the (?:status|hold ?up))|"
              r"(?:did|have|has) (?:you|it|that) (?:(?:find|found) (?:it|anything|out)|finish(?:ed)?|done (?:it|that)|work(?:ed)?|"
              r"go(?:ne)? through|book(?:ed)? (?:it|that)|check(?:ed)?)(?: yet| now| already)?"
              r")(?: (?:please|then|or not))*",
    promise_re=rf"(?:i'll|i will|we'll|we will|let me|i'm going to|i am going to|i'm gonna)"
               rf"(?: (?:just|quickly|now|also|then|gladly|go ahead and|go and))* {_WORK}|"
               rf"(?:i'm|i am)(?: (?:just|now))* (?!looking forward){_DOING}|"
               r"(?:one|just a|just one) (?:moment|second|sec|minute)|bear with me|give me (?:a|one|just a) "
               rf"(?:moment|second|sec|minute)|{_DOING}(?: (?:into|on|up|for))? (?:that|it|this)",
    claim_re=rf"(?:i've|i have|we've|we have)(?: (?:just|now|already|successfully|also|gone ahead and))* {_DONE}|"
             r"(?:i've|i have|we've|we have) (?:just )?made (?:the|that|your|this|a) (?:change|booking|reservation|payment|"
             r"note|appointment)|"
             rf"(?:that's|that is|it's|it is|you're|you are|(?:has|have|that's|it's|you've) been)"
             rf"(?: (?:all|now|already|successfully))* {_DONE}|"
             rf"(?:that's|that is|it's|it is|you're|you are|we're)(?: (?:all|now|already))* (?:done|set)|all (?:done|set)|"
             rf"(?:is|are) now {_DONE}|successfully {_DONE}|i(?: (?:just|already|went ahead and))* {_DONE}|"
             rf"your (?:\w+ ){{1,2}}(?:is|are|was|were)(?: (?:now|all|already|successfully))* (?:{_DONE}|complete|done|through)|"
             r"the (?:booking|reservation|change|cancellation|refund|payment|order|transfer) (?:is|was)"
             rf"(?: (?:now|all|already|successfully))* (?:{_DONE}|made|complete|done|through)|"
             r"^(?:(?:ok|okay|alright|all right|great|perfect|and) )*(?:done|booked|cancelled|canceled|sorted)$",
    unmeant_re=r"\b(?:if|unless|until|once|when|after|before|as soon as|would you like me|nothing|never|cannot|\w+n't)\b|"
               r"^(?:can|could|would|will|do|did|does|is|are|has|have|should|shall) (?:you|i|we|it|that|they)\b",
    unless_re=r"(?:(?:once|when|after|as soon as) you(?:'ve)?|if you(?: can| could| give| tell| confirm| want| like|'d like| prefer))\b",
    correction_re=r"actually|instead|i mean|i meant|scratch that|correction|on second thoughts?|rather|sorry i|i said|"
                  r"that's (?:wrong|not right|not correct|not what i)|"
                  r"^(?:(?:oh|uh|um|no|yes|yeah|ok|okay|but|and|so|sorry|well|please) )*(?:wait(?! times?| list)|(?:hold|hang) on)|"
                  r"^(?:(?:oh|uh|um|sorry|ok|okay) )*(?:no|nope)(?= (?!thanks|thank|problem|worries|rush|need|way|idea|not yet|"
                  r"(?:that's|it's|i'm) (?:all|it|fine|ok|okay|good)))|"
                  r"(?<!can't )(?<!cannot )make (?:it|that)(?= [a-z0-9])|change (?:it|that) to",
    farewell_re=r"good ?bye|bye|farewell|take care(?! of)|good night|"
                r"see (?:you|ya)(?: (?:soon|later|then|tomorrow|around|next \w+|on \w+|\w+day)|$)|"
                r"(?:talk|speak) to you (?:soon|later|then)|"
                r"have a (?:very |really )?(?:nice|good|great|lovely|wonderful) "
                r"(?:day|one|evening|afternoon|weekend|night|rest of your day|time|trip)",
)}
_NO_TABLE = _Table()

_ABBREVIATIONS = frozenset("mr mrs ms dr prof st vs jr sr dept approx tel ext eg e.g i.e ie".split())
_HALF_ABBREVIATIONS = frozenset("a.m p.m etc inc ltd co u.s u.k".split())       # these may also end a sentence
_IDEOGRAPH = re.compile(r"([\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff])")
_END = re.compile(r"(?:[.!?\u2026\u061f\u037e]+[\"'\u2019\u201d)\]]*(?=\s|$)|[\u3002\uff01\uff1f\u0964]+[\u300d\u300f\u201d]*)\s*|\n+")
_FIGURE = r"\d+(?:[.,]\d+)*"
# Three single digits in a row, four with commas between them, or the groups of a telephone number.
_DICTATED = re.compile(r"(?<![\w.,:])(?:\d(?:,? \d){3,}|\d(?:[ -]\d){2,}|\d{2,3}(?=(?:[ -]?\d){5})(?:[ -]\d{2,})+)(?!\w|[.,:]\d)")
_QUESTION_END = re.compile(r"[?\uff1f\u061f\u037e][!?.]*[\"'\u2019\u201d)\]\u300d\u300f]*$")


def _table(language: str) -> _Table:
    return _TABLES.get(re.split(r"[-_]", language.strip().lower())[0], _NO_TABLE)


def _any_of(phrases: Iterable[str]) -> str:
    """A pattern for one of these phrases, the longest first."""
    return "|".join(re.escape(phrase) for phrase in sorted(phrases, key=len, reverse=True))


def _search(pattern: str, said: str) -> re.Match[str] | None:
    """The first match on whole words of normalised text."""
    return re.search(rf"(?<!\S)(?:{pattern})(?!\S)", said) if pattern else None


def _only(pattern: str, said: str) -> bool:
    """Is the text nothing but a sequence of matches?"""
    return bool(pattern and said) and re.fullmatch(rf"(?:(?:{pattern})(?: |$))+", said) is not None


def has_table(language: str) -> bool:
    # are phrase tables shipped for this language?
    return _table(language) is not _NO_TABLE


def normalise(text: str) -> str:
    """Lower-case words with one space between them. Kept inside a word: apostrophes and a decimal point. Hyphens become
    spaces, "4,999" becomes "4999", "3p.m." becomes "3 pm", every script's digits become 0-9, and each Chinese or Japanese character is a word."""
    text = unicodedata.normalize("NFKC", text.replace("\u2019", "'").replace("\u2018", "'")).casefold()
    text = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", text)
    text = re.sub(r"(?<![^\W\d])[^\W\d_](?:\.[^\W\d_])+(?!\w)", lambda initials: initials[0].replace(".", ""), text)
    text = re.sub(r"(?<=\d)(?=[ap]m\b)", " ", text)
    kept = "".join(
        str(unicodedata.decimal(char)) if (kind := unicodedata.category(char)) == "Nd"
        else char if kind[0] in "LMN" or char in "'." else " " for char in text)
    kept = re.sub(r"(?<!\d)\.|\.(?!\d)", " ", _IDEOGRAPH.sub(r" \1 ", kept))
    return " ".join(word for raw in kept.split() if (word := raw.strip("'")))


def number_words_to_digits(text: str, language: str = "en") -> str:
    # 0-99
    """One spelling for each number, so that text and speech can be compared. With a table also "5th", "two hundred and
    ten", "$45" ("45 dollars"), "3:00" ("3") and "twenty twenty-six" ("2026"). In every language a code
    said digit by digit ("4 7 1 9") is one number, and letters stand apart from digits ("BA 117")."""
    table = _table(language)
    if table.numbers:
        text = _number_words(language).sub(lambda found: found[0] if found["kept"] else str(
            table.numbers[" ".join(re.split(r"[\s-]+", found[0].lower()))]), text)
    for sign, name in table.signs.items():
        text = re.sub(rf"{re.escape(sign)} ?({_FIGURE})|({_FIGURE}) ?{re.escape(sign)}", rf"\1\2 {name}", text)
    for scale, size in table.scales:                       # "1 hundred and 2 hundred" are two numbers
        another = scale.replace(r"(\d+)", r"\d+")
        text = re.sub(rf"\b{scale}(?: (?:and )?(?!{another}\b)(\d+)(?!\w|[.:]\d))?\b", functools.partial(_scaled, size),
                      text, flags=re.I)
    for pattern, digits in table.figures:
        text = re.sub(pattern, digits, text, flags=re.I)
    if table.pieces_re:
        text = re.sub(table.pieces_re, lambda found: found[1].replace(" ", "") if found[1] else found[0], text, flags=re.I)
    text = _DICTATED.sub(lambda found: re.sub(r"\D", "", found[0]), text)
    return re.sub(r"(?<=[^\W\d_])(?=\d)|(?<=\d)(?=[^\W\d_])", " ", text)


def _times(text: str, language: str) -> str:
    """"3 30" as "3:30", in a text whose number words are digits."""
    pattern = _table(language).time_re
    return re.sub(pattern, lambda found: f"{found[1]}:{found[2]}" if found[1] else found[0], text, flags=re.I) if pattern else text


def _figures(text: str, language: str) -> str:
    """The normalised text with one word for each number: 3:30, three thirty and 15:30 are "330"."""
    return normalise(re.sub(r"(?<=\d):(?=\d\d(?!\d))", "", _times(number_words_to_digits(text, language), language)))


@functools.cache
def _number_words(language: str) -> re.Pattern[str]:
    table = _table(language)
    pattern = _any_of(table.numbers).replace(r"\ ", r"(?:\s+|\s*-\s*)")
    return re.compile(rf"(?P<kept>{table.pronoun_one_re or r'(?!)'})|\b(?:{pattern})\b(?!['\u2019]\w)", re.I)


def _scaled(size: int, found: re.Match[str]) -> str:
    count, rest = int(found[1] or 1) * size, found[2]
    if rest is None:
        return str(count)
    return str(count + int(rest)) if int(rest) < size else f"{count} {rest}"


def key_words(text: str, language: str = "en") -> list[str]:
    """Numbers, capitalised names, and with a table words of five letters or more that are not stop words. Each is a
    word of the normalised text ("dana's", not "dana"), or the two of a time ("3 30"), so a text said word for word carries
    every one of its keys."""
    return list(_keys(text, language))


def key_values(text: str, language: str = "en") -> list[str]:
    """The key words that no paraphrase replaces: numbers and names. "PM" is none ("in the afternoon"), nor is a "one" that
    only means "a" ("you have one booking"). clashes() finds what contradicts these two."""
    if article := _table(language).article_one_re:
        text = re.sub(article, r"\1a", text, flags=re.I)
    return [word for word, value in _keys(text, language).items() if value and word not in ("am", "pm")]


def clashes(told: str, heard: str, language: str = "en") -> bool:
    """Does `heard` contradict what key_values() leaves out: "three AM" for "3 PM", "two bookings" for "one booking"?"""
    ours, theirs = _hours(told, language), _hours(heard, language)
    if any(ours[time].isdisjoint(theirs[time]) for time in ours.keys() & theirs.keys()):
        return True
    if "1" not in set(key_words(told, language)) - set(key_values(told, language)):
        return False
    numbers, said = ({word for word in _figures(text, language).split() if word[0].isdigit()} for text in (told, heard))
    return "1" not in said and not said <= numbers


def _hours(text: str, language: str) -> dict[str, set[int]]:
    """The times in a text that name their part of the day, and the hours (0-23) they mean."""
    table = _table(language)
    found: dict[str, set[int]] = {}
    if table.halves_re:
        text = re.sub(r"\b(1[3-9]|2[0-3]):(\d\d)\b(?! ?[ap]\.?m)", lambda late: f"{int(late[1]) - 12}:{late[2]} pm", text)
        for time, word in re.findall(rf"(?<!\S){table.halves_re}(?!\S)", _figures(text, language)):
            hour = int(time[:-2] or 0 if len(time) > 2 else time) % 12
            found.setdefault(time, set()).update({hour, hour + 12} & set(table.halves[word]))
    return found


def _keys(text: str, language: str) -> dict[str, bool]:
    """Every key word, and whether it is a number or a name."""
    table = _table(language)
    found: dict[str, bool] = {}
    no_names = table.small_words | _ABBREVIATIONS | table.numbers.keys()     # "That One" has no name in it
    shouted = text.isupper()
    starts_sentence = True
    for raw in _times(number_words_to_digits(text, language), language).split():
        bare = raw.lstrip("\"'([\u2018\u201c")
        for word in [normalise(raw)] if re.search(r"\d:\d\d(?!\d)", raw) else normalise(raw).split():
            stem = word.removesuffix("'s")
            known = {word, word.split("'")[0]}
            name = bare[:1].isupper() and not (starts_sentence or shouted or known & no_names)
            value = name or any(map(str.isdigit, word))
            long = table is not _NO_TABLE and sum(map(str.isalpha, stem)) >= 5 and not known & table.stop_words
            if (value or long) and stem != "i":
                found[word] = found.get(word, False) or value
        starts_sentence = _ends_sentence(raw)
    return found


def _ends_sentence(word: str) -> bool:
    stem = word.rstrip(".\"')\u201d").lower()
    initial = len(stem) == 1 and stem.isalpha() and word[:1].isupper() and stem != "i"
    end = _END.search(word)
    return end is not None and not (word.endswith(".") and (stem in _ABBREVIATIONS or initial))


def wer(reference: str, hypothesis: str) -> float:
    """Word errors per word of the reference, after normalising. Above 1.0 when much was added."""
    wanted, said = normalise(reference).split(), normalise(hypothesis).split()
    row = list(range(len(said) + 1))
    for i, word in enumerate(wanted, 1):
        previous, row[0] = row[0], i
        for j, other in enumerate(said, 1):
            previous, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, previous + (word != other))
    return row[-1] / len(wanted) if wanted else float(bool(said))


def estimate_tokens(text: str) -> int:
    """Conservative: meant never to be below the true count, whose tokenizer the providers do not state.

    A plain word counts one token per three letters and a capitalised one (perhaps a rare name) one per two. Codes,
    digits, punctuation and spaces that no word absorbs count one each; other scripts one per letter or per byte."""
    total = 0
    for run in re.findall(r" ?[A-Za-z]+|[^A-Za-z]", text):
        word = run.strip(" ") if len(run) > 1 or run.isalpha() else run
        if not (word.isascii() and word.isalpha()):
            total += 1 if word.isalpha() and word < "\u0800" else len(word.encode("utf-8", "surrogatepass"))
        elif word[1:].lower() != word[1:] or re.search(r"[^aeiouyAEIOUY]{5}", word) or not re.search(r"[aeiouyAEIOUY]", word):
            total += len(word)
        else:
            total += (len(word) + 1) // 2 if word[0].isupper() else (len(word) + 2) // 3
    return total


def sentences(text: str) -> list[str]:
    """Split after . ! ? and their equivalents in other scripts, and at line breaks; not after "Dr." or in "9.30"."""
    parts: list[str] = []
    start = 0
    for end in _END.finditer(text):
        piece, rest = text[start:end.end()].strip(), text[end.end():]
        word = piece.rsplit(None, 1)[-1] if piece else ""
        half = word.rstrip(".").lower() in _HALF_ABBREVIATIONS or word.endswith(("...", "\u2026"))
        if rest and "\n" not in end[0] and (not _ends_sentence(word) or half and not rest[0].isupper()):
            continue
        if piece:
            parts.append(piece)
        start = end.end()
    return [*parts, tail] if (tail := text[start:].strip()) else parts


def trailing_question(text: str, language: str = "en") -> str | None:
    """The last sentence, if it is a question: by its question mark, or by its first words when nothing ends it."""
    if language.lower().startswith("el"):
        text = text.replace(";", "\u037e")        # the Greek question mark, as it is typed
    last = (sentences(text) or [""])[-1]
    if _QUESTION_END.search(last):
        return last
    opens = _table(language).question_re
    unpunctuated = bool(last) and last[-1].isalnum()
    return last if unpunctuated and opens and re.match(rf"(?:{opens})(?!\S)", normalise(last)) else None


def strip_tag(text: str, tag: str) -> str:
    """Remove "[app {tag}]", "[app {tag} stage]" and the like, with or without brackets. Other text stays as it was."""
    if not tag:
        return text
    pattern = re.compile(rf"\[\s*app\s+{re.escape(tag)}\b(?:[^\[\]]{{0,40}}\])?\s*|\bapp\s+{re.escape(tag)}\b\]?\s*", re.I)
    while (cleaned := pattern.sub("", text)) != text:      # again, because a removal can join a new tag
        text = cleaned
    return text


def did_you_mean(name: str, options: Iterable[str]) -> str | None:
    near = difflib.get_close_matches(name, list(options), n=1)
    return near[0] if near else None


# Phrase detectors, from per-language tables. With no table they return the "nothing found" value.
def is_backchannel(text: str, language: str = "en", *, voice_audible: bool = False) -> bool:
    """Only listening noises ("mm-hm"); while the voice is audible also "right", "okay". Text without a word counts too."""
    said, table = normalise(text), _table(language)
    audible = f"|{table.backchannel_audible_re}" if voice_audible and table.backchannel_audible_re else ""
    return not said or _only(table.backchannel_re + audible, said)


def stop_phrase(text: str, language: str = "en", extra: Sequence[str] | None = None) -> Literal["none", "begins", "only"]:
    """Does the utterance begin with a stop phrase, or is it nothing else? "only" ignores "no", "please" and the like and
    needs fewer than five words. A pause word ("wait") is at most "begins". `extra` replaces the built-in phrases."""
    table, whole = _table(language), normalise(text)
    stops = table.stop if extra is None else tuple(filter(None, map(normalise, extra)))
    pauses = table.pause if extra is None else ()
    if not stops:
        return "none"
    fillers = _any_of((*table.stop_fillers, *pauses)) or r"(?!)"
    core = re.sub(rf"(?<!\S)(?:{fillers})(?!\S)", " ", whole).split()
    core = [word for word, before in zip(core, ["", *core], strict=False) if word != before]        # "stop stop stop"
    if whole in stops or len(core) < 5 and _only(_any_of(stops), " ".join(core)):
        return "only"
    openings = rf"(?:(?:{_any_of(table.stop_fillers) or r'(?!)'}) )*(?:{_any_of((*stops, *pauses))})(?!\S)"
    return "begins" if re.match(openings, whole) else "none"


def status_question(text: str, language: str = "en") -> bool:
    """Is the whole utterance a question about work in progress? "Is it done yet, and add a bag" is not."""
    pattern = _table(language).status_re
    return bool(pattern) and re.fullmatch(pattern, normalise(text)) is not None


def yes_no(text: str, language: str = "en") -> Literal["yes", "no", "unclear"]:
    """Read a reply, failing closed: a yes has at most eight words, no reservation, and is not a question."""
    return reply_to("", text, language)


def reply_to(question: str, text: str, language: str = "en",
             stops: Sequence[str] | None = None) -> Literal["yes", "no", "unclear"]:
    """yes_no() for a question that was read out. A yes that says anything the question did not is unclear, unless it is one of
    the usual words of agreement. A phrase that calls something off is no denial when the question named that act: after
    "Shall I cancel order 7?" the reply "yes, cancel it" is a yes, and "cancel it" alone is unclear.
    `stops` replaces the built-in stop phrases, as for stop_phrase()."""
    said, table = normalise(text), _table(language)
    if _search(_any_of(table.unsure), said):
        return "unclear"
    if _search(_any_of(table.no), said) or _search(table.negation_re, said):
        return "no"
    asked = {_stem(word, table) for word in _figures(question, language).split()}
    known = asked | {stem for act in table.same_act if not asked.isdisjoint(stems := {_stem(word, table) for word in act})
                     for stem in stems}
    stops = table.stop if stops is None else tuple(filter(None, map(normalise, stops)))
    called_off = [phrase for phrase in (*table.calls_off, *stops) if _search(re.escape(phrase), said)]
    if any(_stem(phrase.split()[0], table) not in (known if phrase.split()[0] in table.calls_off else asked) for phrase in called_off):
        return "no"
    hours = set().union(*_hours(question, language).values()) or {
        span[len(span) // 2] for word, span in table.halves.items() if _stem(word, table) in asked}
    known |= {_stem(word, table) for word, span in table.halves.items() if not hours.isdisjoint(span)}
    picked = any(_stem(word, table) not in known and _search(re.escape(word), said) for word in table.picks)
    if len(said.split()) > 8 or picked or _search(_any_of(table.reservations), said) or trailing_question(text, language):
        return "unclear"
    agreed = (*table.yes, *table.yes_alone, *table.yes_answers, *table.yes_fillers, *called_off)
    if question and _brings_more(question, text, known, agreed, language):
        return "unclear"
    says_so = [*table.yes, *(table.yes_alone if question else ())]
    if _only(_any_of(agreed), said):
        says_so += [*table.yes_alone, *table.yes_answers]
    return "yes" if _search(_any_of(says_so), said) else "unclear"


def _brings_more(question: str, text: str, known: set[str], agreed: Sequence[str], language: str) -> bool:
    """Does a yes ask something, or say anything that the question did not? "Yes, Thursday" is no yes to "Shall I book Friday?"."""
    table, said, asked = _table(language), _figures(text, language), _figures(question, language)
    if trailing_question(re.sub(rf"^(?:(?:{_any_of(agreed)})(?: |$))+", "", said), language) or clashes(question, text, language):
        return True
    rest = re.sub(rf"(?<!\S)(?:{_any_of((*agreed, *table.plain))})(?!\S)", " ", said)
    bound = re.findall(rf"(?<!\S)(?:{_any_of(table.binds) or r'(?!)'}) \d\S*", said)
    ours, theirs = _pairs(asked), _pairs(said)
    return (any(_stem(word, table) not in known for word in rest.split()) or any(f" {pair} " not in f" {asked} " for pair in bound)
            or any(ours.get(place) and not numbers <= ours[place] for place, numbers in theirs.items())
            or not _days(text, language) <= _days(question, language))


def _pairs(said: str) -> dict[tuple[str, bool], set[str]]:
    """The numbers that stand next to each word, by side: "7 people" is no yes to "4 people at 7"."""
    found: dict[tuple[str, bool], set[str]] = {}
    for left, right in itertools.pairwise(said.split()):
        if left[0].isdigit() != right[0].isdigit():
            number, word = (left, right) if left[0].isdigit() else (right, left)
            found.setdefault((word, number is left), set()).add(number)
    return found


def _days(text: str, language: str) -> set[str]:
    """The days of a month that a text names: "the third", "March 3". The 3 of "3 PM" is none."""
    days = re.findall(_table(language).day_re or r"(?!)", text, re.I)
    return {next((word for word in _figures(day, language).split() if word.isdigit()), day.lower()) for day in days}


def _stem(word: str, table: _Table) -> str:
    """A word without its ending: "cancelling" and "cancelled" are "cancel"."""
    word = word.removesuffix("'s")
    return re.sub(r"([^\W\d_])\1$", r"\1", re.sub(table.endings_re, "", word)) if table.endings_re else word


def _stated(text: str, pattern: str, table: _Table) -> str | None:
    """The first match in a sentence that is neither negated nor conditional."""
    for sentence in sentences(text):
        said = normalise(sentence)
        found = _search(pattern, said)
        if found is None:
            continue
        unmeant = table.unmeant_re and re.search(table.unmeant_re, said[:found.start()])
        if not unmeant and not (table.unless_re and re.search(table.unless_re, said[found.end():])):
            return found[0]
    return None


def promise_phrase(text: str, language: str = "en") -> str | None:
    """The words in which the voice promises work ("let me check"), normalised."""
    table = _table(language)
    return _stated(text, table.promise_re, table)


def claim_phrase(text: str, language: str = "en") -> str | None:
    """The words in which the voice says that an action is finished ("i've booked"), normalised."""
    table = _table(language)
    return _stated(text, table.claim_re, table)


def correction_marker(text: str, language: str = "en") -> bool:
    pattern = _table(language).correction_re
    clauses = [normalise(text), *map(normalise, re.split(r"[,.;:!?\u2014]+", text))]       # "Thursday, wait, Friday"
    return any(_search(pattern, clause) for clause in clauses)


def farewell(text: str, language: str = "en") -> bool:
    return _search(_table(language).farewell_re, normalise(text)) is not None


def has_content_word(text: str, language: str = "en") -> bool:
    """Is there a word beyond fillers, greetings and thanks? Without a table no word is known to be empty."""
    small = _table(language).small_words
    return any(word not in small and word.split("'")[0] not in small for word in normalise(text).split())
