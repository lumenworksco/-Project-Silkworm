"""Prompts that ask for more than an explanation: coding, maths, writing, advice, planning.

TASKS maps category -> topic -> prompts. ANSWERS holds the numeric result of every
maths prompt, computed here, so answers can be checked without a judge model.
"""
import math
import re

_CODING = {
    "merging intervals": "merges overlapping intervals in a list",
    "balanced brackets": "checks whether the brackets in a string are balanced",
    "LRU cache": "implements a least-recently-used cache with a fixed capacity",
    "binary search": "finds the first position of a value in a sorted list that may contain duplicates",
    "word frequency": "returns the ten most common words in a text, ignoring case and punctuation",
    "flattening nested lists": "flattens a list nested to any depth",
    "retry with backoff": "retries a failing operation with exponential backoff and jitter",
    "rate limiting": "limits calls to a given number per second",
    "CSV parsing": "parses one line of CSV, including quoted fields with commas",
    "Roman numerals": "converts between integers and Roman numerals in both directions",
    "anagram grouping": "groups a list of words into sets of anagrams",
    "topological sorting": "orders tasks by their dependencies and reports cycles",
    "shortest path in a grid": "finds the shortest path through a grid with walls",
    "date ranges": "counts the working days between two dates",
    "debouncing": "delays a call until input has stopped for a given time",
    "deep comparison": "compares two nested data structures and lists the differences",
    "password strength": "scores the strength of a password and explains the score",
    "matrix rotation": "rotates a square matrix by 90 degrees in place",
    "text wrapping": "wraps text to a maximum line width without breaking words",
    "moving average": "computes a moving average over a stream of numbers",
    "pagination": "collects all results from a paginated API",
    "URL parsing": "extracts and decodes the query parameters of a URL",
    "run-length encoding": "compresses and decompresses a string with run-length encoding",
    "duplicate files": "finds duplicate files in a folder by content",
    "event emitter": "implements a small event emitter with subscribe and unsubscribe",
    "prefix trees": "implements a trie with insert, search and autocomplete",
    "money rounding": "splits an amount of money evenly without losing cents",
    "longest common subsequence": "finds the longest common subsequence of two strings",
    "config merging": "merges default settings with user settings recursively",
    "email validation": "does a sensible basic check of an email address",
}
_CODING_FORMS = [
    "Write a Python function that {x}. Explain the approach and its time complexity.",
    "Write a JavaScript function that {x}, and show how you would test it.",
    "I need code that {x}. Which edge cases should I handle? Show a solution in Python.",
    "Show a simple but naive Python solution that {x}, then improve it and explain why it is better.",
]
_WRITING = {
    "asking for a deadline extension": "asking a manager for two more days on a report",
    "declining a meeting": "declining a recurring meeting that is no longer useful",
    "complaining about a late delivery": "complaining to a shop about a parcel that is two weeks late",
    "apologizing to a customer": "apologizing to a customer who was charged twice",
    "asking for a raise": "asking for a raise after a successful year",
    "resigning politely": "resigning from a job while staying on good terms",
    "thanking a mentor": "thanking a mentor who helped you change careers",
    "following up after an interview": "following up a week after a job interview",
    "giving difficult feedback": "telling a colleague that their work often contains mistakes",
    "inviting neighbors": "inviting the neighbors to a street party",
    "reminding about an unpaid invoice": "reminding a client about an invoice that is 30 days overdue",
    "asking a landlord for repairs": "asking a landlord to fix a broken heater",
    "announcing a delay": "telling customers that a product launch is postponed by a month",
    "requesting a reference": "asking a former boss for a reference",
    "introducing a new team member": "introducing a new team member to the company",
    "turning down a job offer": "turning down a job offer without closing the door",
    "a volunteer appeal": "asking parents to volunteer at a school event",
    "a noise complaint": "asking an upstairs neighbor to be quieter at night",
    "a lost item notice": "asking for help finding a lost backpack",
    "condolences": "offering condolences to a colleague",
}
_WRITING_FORMS = [
    "Write a short, friendly email {x}.",
    "Write a formal letter {x}. Then explain the choices you made.",
    "Help me find the right words for a message {x}. Give me two versions with a different tone.",
]
_ADVICE = {
    "sharing chores": "my roommate never does their share of the cleaning",
    "burning out at work": "I am exhausted by work but cannot afford to quit",
    "choosing between two jobs": "I have two job offers, one better paid and one more interesting",
    "learning after forty": "I am 45 and want to learn programming, but I feel too old",
    "a friend who cancels": "a close friend keeps cancelling our plans at the last minute",
    "phone habits": "I spend four hours a day on my phone and want to cut down",
    "moving to a new city": "I am moving to a city where I know nobody",
    "fear of public speaking": "I have to give a presentation next week and I am terrified",
    "saving on a low income": "I earn little and never manage to save anything",
    "picky eaters": "my six-year-old refuses to eat vegetables",
    "a messy home": "my home is so cluttered that I do not know where to start",
    "sleeping badly": "I lie awake for an hour every night before I fall asleep",
    "taking criticism": "I get defensive whenever someone criticizes my work",
    "a first marathon": "I can run five kilometers and want to run a marathon someday",
    "lending money": "a relative wants to borrow a large sum from me",
    "remote work isolation": "I work from home and feel lonely",
    "a difficult boss": "my boss checks every small thing I do",
    "procrastination": "I keep putting off my thesis until the last minute",
    "buying a used car": "I want to buy a used car and know nothing about cars",
    "adopting a dog": "I want a dog but I work full time",
}
_ADVICE_FORMS = [
    "What should I do? Here is my situation: {x}.",
    "I need practical advice: {x}. What are my options, and what are the downsides of each?",
    "Here is my problem: {x}. Give me a concrete plan for the next two weeks.",
]
_PLANNING = {
    "a weekend trip": "a two-day city trip for a family with two young children and a small budget",
    "a study schedule": "a four-week study schedule for three exams alongside a part-time job",
    "a weekly menu": "a week of cheap vegetarian dinners that take under 30 minutes",
    "a small wedding": "a wedding for 40 guests with six months to prepare",
    "a website launch": "the launch of a small online shop in eight weeks",
    "a home office": "a home office in a small bedroom for under 500 euros",
    "a community garden": "a community garden on an unused plot, starting with ten volunteers",
    "a strength program": "a beginner strength program for three days a week without a gym",
    "a house move": "a house move that has to happen within one month",
    "a surprise party": "a surprise birthday party for 25 people in a small apartment",
    "a book club": "a monthly book club that people keep attending",
    "a workshop": "a one-day workshop on teamwork for 15 people",
    "a database migration": "the migration of a company database with no more than an hour of downtime",
    "an emergency kit": "an emergency kit for a family of four",
    "a reading habit": "a habit of reading twenty books a year",
}
_PLANNING_FORMS = [
    "Make a plan for {x}.",
    "Plan {x}. What is most likely to go wrong, and how do I prevent it?",
    "I am organizing {x}. What should I decide first, and what can wait?",
]


def _expand(items: dict[str, str], forms: list[str]) -> dict[str, list[str]]:
    return {topic: [form.format(x=x) for form in forms] for topic, x in items.items()}


def _maths() -> dict[str, dict[str, float]]:
    """topic -> prompt -> correct answer."""
    tasks = {
        "compound interest": {
            f"How much does ${p:,} grow to in {y} years at {r}% interest per year, compounded yearly? "
            "Show each step and round to the cent.": round(p * (1 + r / 100) ** y, 2)
            for p, r, y in [(2000, 4, 5), (3500, 3, 7), (12000, 6, 4), (750, 8, 6)]
        },
        "arithmetic series": {
            f"What is the sum of all multiples of {k} from {k} to {k * n}? Explain a method that avoids adding them one by one.":
            k * n * (n + 1) // 2
            for k, n in [(7, 83), (6, 118), (13, 57), (9, 146)]
        },
        "discounts and tax": {
            f"A jacket costs ${p}. It is discounted by {d}%, and then {t}% sales tax is added. What do I pay? "
            "Show the steps and round to the cent.": round(p * (100 - d) * (100 + t) / 10000, 2)
            for p, d, t in [(180, 35, 8), (249, 20, 6), (96, 15, 9), (320, 45, 7)]
        },
        "arrangements of letters": {
            f"In how many different ways can the letters of the word {w} be arranged? Explain why.":
            math.factorial(len(w)) // math.prod(math.factorial(w.count(c)) for c in set(w))
            for w in ["BANANAS", "LETTER", "COMMITTEE", "PEPPERONI"]
        },
        "choosing a committee": {
            f"A club has {w} women and {m} men. How many committees of {a} women and {b} men can it form? Explain your reasoning.":
            math.comb(w, a) * math.comb(m, b)
            for w, m, a, b in [(9, 7, 3, 2), (8, 11, 2, 4), (12, 6, 4, 3), (10, 10, 3, 3)]
        },
        "average speed": {
            f"I drive {d} km at {u} km/h and return the same way at {v} km/h. What is my average speed for the whole trip, "
            "to one decimal? Explain why it is not simply the average of the two speeds.": round(2 * u * v / (u + v), 1)
            for d, u, v in [(120, 80, 50), (90, 100, 60), (150, 110, 70), (60, 90, 40)]
        },
        "exponential decay": {
            f"A {a} mg dose has a half-life of {h} hours. How many mg are left after {t} hours? "
            "Explain the steps and round to two decimals.": round(a * 0.5 ** (t / h), 2)
            for a, h, t in [(400, 6, 15), (250, 8, 20), (600, 5, 12), (90, 4, 14)]
        },
        "greatest common divisor": {
            f"What is the least common multiple of {a} and {b}? Use the Euclidean algorithm and show each step.":
            math.lcm(a, b)
            for a, b in [(252, 198), (924, 360), (1071, 462), (585, 273)]
        },
        "remainders": {
            f"What is the remainder when {a} to the power of {e} is divided by {n}? Show how to find it by hand.": pow(a, e, n)
            for a, e, n in [(7, 110, 143), (3, 200, 187), (5, 117, 221), (11, 90, 323)]
        },
        "inclusion and exclusion": {
            f"How many whole numbers from 1 to {n:,} are divisible by {a} or {b}? Explain how to avoid counting any twice.":
            n // a + n // b - n // math.lcm(a, b)
            for n, a, b in [(1000, 6, 8), (2500, 9, 12), (5000, 10, 14), (3000, 4, 15)]
        },
    }
    return tasks


_MATHS = _maths()
ANSWERS = {prompt: answer for prompts in _MATHS.values() for prompt, answer in prompts.items()}

TASKS = {
    "coding": _expand(_CODING, _CODING_FORMS),
    "maths problems": {topic: list(prompts) for topic, prompts in _MATHS.items()},
    "writing": _expand(_WRITING, _WRITING_FORMS),
    "advice": _expand(_ADVICE, _ADVICE_FORMS),
    "planning": _expand(_PLANNING, _PLANNING_FORMS),
}


def is_correct(prompt: str, text: str) -> bool | None:
    """Whether the known answer appears in the text, or None if there is none."""
    if prompt not in ANSWERS:
        return None
    text = re.sub(r"(?<=\d)(?:,|\{,\}|\\,|\u202f|\u00a0)(?=\d{3})", "", text)
    return any(
        abs(float(number) - ANSWERS[prompt]) < 1e-6
        for number in re.findall(r"\d+(?:\.\d+)?", text)
    )
