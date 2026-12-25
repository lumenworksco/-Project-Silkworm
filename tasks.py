"""Prompts that ask for more than an explanation, such as coding, maths, writing and advice.

TASKS maps category -> topic -> prompts. ANSWERS holds the numeric result of every
maths prompt, computed here, so answers can be checked without a judge model.
"""
import itertools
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
    "bank account class": "models a bank account with deposits, withdrawals and a transaction history",
    "tic-tac-toe winner": "decides who has won a game of tic-tac-toe on a board of any size",
    "Sudoku checking": "checks whether a completed Sudoku grid is valid",
    "Caesar cipher": "encrypts and decrypts text with a Caesar cipher",
    "prime sieve": "lists all prime numbers below a limit efficiently",
    "large file reading": "counts matching lines in a file too large to fit in memory",
    "log analysis": "finds the most frequent errors in a server log",
    "temperature conversion": "converts between Celsius, Fahrenheit and Kelvin and rejects impossible values",
    "time zone conversion": "converts a meeting time between time zones, including daylight saving time",
    "slug generation": "turns an article title into a clean URL slug",
    "template filling": "replaces placeholders such as {name} in a text with given values",
    "undo and redo": "supports undo and redo for a simple text editor",
    "priority queue": "implements a priority queue with a binary heap",
    "linked list reversal": "reverses a singly linked list",
    "cycle detection": "detects whether a linked list contains a cycle",
    "tree traversal": "visits a binary tree in level order",
    "tree balance": "checks whether a binary tree is balanced",
    "knapsack": "solves the 0/1 knapsack problem",
    "coin change": "finds the smallest number of coins that make up an amount",
    "edit distance": "computes the edit distance between two words",
    "permutations": "generates all permutations of a list without using a library",
    "bracketed expressions": "evaluates an arithmetic expression with brackets and operator precedence",
    "simple tokenizer": "splits the source code of a small language into tokens",
    "union-find": "groups connected items with a union-find structure",
    "weighted random choice": "picks a random item with given weights",
    "list shuffling": "shuffles a list fairly",
    "median of a stream": "keeps track of the median of a growing stream of numbers",
    "file size formatting": "formats a number of bytes as a readable size such as 1.4 MB",
    "relative time": "describes a timestamp as text such as 3 hours ago",
    "color conversion": "converts colors between hex and RGB",
    "command-line arguments": "parses command-line flags and values without a library",
    "caching results": "caches the results of a slow operation for a limited time",
    "parallel downloads": "downloads many files at once with a limit on parallel requests",
    "input sanitizing": "makes user input safe to show on a web page",
    "password storage": "stores and verifies passwords safely",
    "shopping cart": "calculates the total of a shopping cart with discounts and shipping",
    "seat booking": "prevents the same seat from being booked twice at the same moment",
    "inventory tracking": "tracks stock levels and warns when an item runs low",
    "game of life": "simulates Conway's Game of Life",
    "maze generation": "generates a random maze that always has a solution",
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
    "asking for a refund": "asking a hotel for a refund after a cancelled stay",
    "disputing a bill": "disputing a phone bill that is much too high",
    "contacting a teacher": "asking a teacher to discuss a child's falling grades",
    "asking for flexible hours": "asking an employer for flexible working hours",
    "cancelling a subscription": "cancelling a gym membership before the contract ends",
    "a job application": "applying for a junior marketing job without direct experience",
    "contacting a potential mentor": "asking an experienced engineer you do not know for advice",
    "congratulating a colleague": "congratulating a colleague on a promotion you also wanted",
    "correcting a mistake": "correcting wrong figures you sent to a client yesterday",
    "announcing a price increase": "telling loyal customers that prices will go up by 10 percent",
    "welcoming new customers": "welcoming new customers of a small bakery with an online shop",
    "asking for sponsorship": "asking a local business to sponsor a youth football team",
    "declining a wedding invitation": "declining a wedding invitation from a cousin",
    "a request to city hall": "asking the city to make a dangerous crossing safer",
    "chasing a reply": "reminding a busy colleague who has not replied to two emails",
    "admitting a missed deadline": "admitting to a client that a deadline will be missed",
    "asking for feedback": "asking customers for honest feedback after a purchase",
    "thanking volunteers": "thanking volunteers after a charity run",
    "leaving a shared project": "leaving a volunteer project without letting the team down",
    "a neighbor's tree": "asking a neighbor to trim a tree that blocks your light",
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
    "a colleague taking credit": "a colleague presents my ideas as their own",
    "a long-distance friendship": "my best friend moved abroad and we are drifting apart",
    "an empty nest": "my youngest child moved out and the house feels empty",
    "a career gap": "I have a three-year gap in my resume and an interview on Friday",
    "changing careers": "I am a teacher and want to move into software",
    "being promoted over friends": "I was promoted and now manage my former teammates",
    "a noisy open office": "I cannot concentrate in our open office",
    "credit card debt": "I have debt on three credit cards and do not know which to pay first",
    "a first apartment": "I am renting my first apartment and do not know what to check",
    "negotiating rent": "my landlord wants to raise the rent by 15 percent",
    "screen time for children": "my ten-year-old wants a smartphone because everyone has one",
    "sibling fights": "my two children fight every evening",
    "homework battles": "homework ends in tears at our house almost every day",
    "caring for a parent": "my father needs more help at home and lives two hours away",
    "splitting bills": "my partner earns twice as much as I do and we split everything equally",
    "different holiday wishes": "my partner wants an active vacation and I want to rest",
    "making friends as an adult": "I am in my thirties and find it hard to make new friends",
    "saying no": "I say yes to everyone and have no time left for myself",
    "a gift on a budget": "I need a meaningful gift for my sister but have only 20 euros",
    "an unused gym membership": "I pay for a gym and have not gone in four months",
    "starting to cook": "I live on takeout and want to learn to cook",
    "eating at a desk": "I snack all day while working from home",
    "back pain from sitting": "my back feels stiff after sitting at a desk all day",
    "studying with distractions": "I open my books and end up on my phone within minutes",
    "failing an exam": "I failed an important exam and have one more chance in six weeks",
    "choosing a degree": "I like both biology and design and have to pick a degree",
    "group work": "one member of my project group does nothing",
    "imposter feelings": "I feel like a fraud in my new job",
    "unwanted advice": "my mother-in-law comments on how we raise our children",
    "a broken promise": "I promised to help a friend move but now I have to work",
    "neighbors and parking": "my neighbor keeps parking in my spot",
    "a cat that scratches": "my cat scratches the sofa and ignores the scratching post",
    "dying houseplants": "all my houseplants die within a few months",
    "energy bills": "my heating bill doubled this winter",
    "an old laptop": "my laptop is slow and I am not sure whether to repair or replace it",
    "online scams": "my grandmother almost sent money to a scammer",
    "digital clutter": "I have 20,000 photos and cannot find anything",
    "traveling alone": "I want to travel alone for the first time but I am nervous",
    "learning an instrument": "I want to learn the piano but have only 20 minutes a day",
    "freelancing": "I want to freelance next to my job and do not know what to charge",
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
    "a road trip": "a ten-day road trip with an electric car",
    "a camping weekend": "a first camping weekend for four adults who have never camped",
    "a garage sale": "a garage sale together with five neighbors",
    "a school play": "a school play with 25 children and three months of rehearsals",
    "a charity run": "a charity run for 200 people in a city park",
    "a language learning plan": "six months of learning Spanish before a trip to Mexico",
    "a vegetable garden": "a first vegetable garden on a sunny balcony",
    "a kitchen renovation": "a kitchen renovation while living in the house",
    "a monthly budget": "a monthly budget for a couple saving for a house",
    "a job search": "a job search of three months alongside a full-time job",
    "onboarding": "the first two weeks of a new employee in a small team",
    "a product survey": "a customer survey that people will actually finish",
    "a podcast": "the first five episodes of a podcast about local history",
    "a photo project": "a year-long photo project with one photo a week",
    "a newsletter": "a monthly newsletter for a neighborhood association",
    "a family reunion": "a reunion for 60 relatives from four countries",
    "a children's birthday": "a birthday party for twelve eight-year-olds in the rain",
    "a science fair": "a science fair at a primary school",
    "a digital detox": "a weekend without screens for a family with teenagers",
    "a backup strategy": "backups of all photos and documents of a household",
    "an app prototype": "a first prototype of a habit-tracking app in four weeks",
    "a team offsite": "a two-day offsite for a remote team of twelve",
    "a pop-up cafe": "a pop-up cafe that is open for one month",
    "a 10K training plan": "a ten-week training plan for a first 10K run",
    "a move abroad": "a move to another country for a job that starts in three months",
}
_PLANNING_FORMS = [
    "Make a plan for {x}.",
    "Plan {x}. What is most likely to go wrong, and how do I prevent it?",
    "I am organizing {x}. What should I decide first, and what can wait?",
]


_SQL = {
    "top customers": "the ten customers who spent the most last year, from the tables customers(id, name) and orders(id, customer_id, total, created_at)",
    "customers without orders": "all customers who never placed an order, from customers(id, name) and orders(id, customer_id)",
    "monthly revenue": "revenue per month and the change from the month before, from orders(id, total, created_at)",
    "duplicate emails": "email addresses that occur more than once, from users(id, email), ignoring case",
    "second-highest salary": "the second-highest salary in each department, from employees(id, name, department, salary)",
    "running totals": "a running total of payments per account, from payments(id, account_id, amount, paid_at)",
    "latest status": "the latest status of every parcel, from parcel_events(parcel_id, status, happened_at)",
    "login streaks": "the longest streak of daily logins per user, from logins(user_id, login_date)",
    "average rating": "products with an average rating above 4 and at least ten reviews, from products(id, name) and reviews(product_id, rating)",
    "manager hierarchy": "everyone who reports to a given manager, directly or indirectly, from employees(id, name, manager_id)",
    "overlapping bookings": "pairs of bookings that overlap in the same room, from bookings(id, room_id, starts_at, ends_at)",
    "customer retention": "the share of customers who ordered again within 30 days of their first order, from orders(id, customer_id, created_at)",
    "products bought together": "the pairs of products most often bought in the same order, from order_items(order_id, product_id)",
    "inactive users": "users who were active last year but not this year, from sessions(user_id, started_at)",
    "stock levels": "the current stock of every product, from stock_movements(product_id, quantity, moved_at), where outgoing quantities are negative",
}
_SQL_FORMS = [
    "Write an SQL query that returns {x}. Explain how it works.",
    "I need {x}. Write the SQL query, and tell me which indexes would make it fast.",
]
# Each snippet runs or parses, but has the bug its name describes.
_BUGS = {
    "a mutable default argument": """def add_item(item, items=[]):
    items.append(item)
    return items""",
    "changing a list while looping": """def remove_negatives(numbers):
    for n in numbers:
        if n < 0:
            numbers.remove(n)
    return numbers""",
    "an off-by-one error": """def last_n(items, n):
    return [items[i] for i in range(len(items) - n, len(items) - 1)]""",
    "comparing floats": """def is_paid(paid, due):
    return sum(paid) == due

print(is_paid([0.1, 0.2], 0.3))""",
    "late binding in closures": """buttons = []
for i in range(3):
    buttons.append(lambda: print("Button", i))
for press in buttons:
    press()""",
    "a shared inner list": """grid = [[0] * 3] * 3
grid[0][0] = 1
print(grid)""",
    "a missing return": """def factorial(n):
    if n <= 1:
        return 1
    n * factorial(n - 1)""",
    "an endless binary search": """def search(items, target):
    low, high = 0, len(items) - 1
    while low <= high:
        mid = (low + high) // 2
        if items[mid] < target:
            low = mid
        elif items[mid] > target:
            high = mid
        else:
            return mid
    return -1""",
    "a swallowed exception": """def load_config(path):
    try:
        return json.load(open(path))
    except:
        pass""",
    "an SQL injection": """def find_user(cursor, name):
    cursor.execute(f"SELECT * FROM users WHERE name = '{name}'")
    return cursor.fetchone()""",
    "an exhausted generator": """def stats(numbers):
    return max(numbers), min(numbers)

print(stats(n * 2 for n in range(5)))""",
    "a wrong truth check": """def describe(count=None):
    if not count:
        return "unknown"
    return f"{count} items"

print(describe(0))""",
    "a lost update": """balance = 0

def deposit(amount):
    global balance
    current = balance
    time.sleep(0.01)
    balance = current + amount

threads = [threading.Thread(target=deposit, args=(10,)) for _ in range(5)]
for t in threads: t.start()
for t in threads: t.join()
print(balance)""",
    "a sort that returns nothing": """def top_three(scores):
    ordered = scores.sort(reverse=True)
    return ordered[:3]""",
    "a class-level list": """class Team:
    members = []

    def add(self, name):
        self.members.append(name)""",
    "text and numbers mixed": """ages = input("Ages, separated by commas: ").split(",")
print("Oldest:", max(ages))""",
    "a slow membership test": """def common(a, b):
    result = []
    for x in a:
        if x in b and x not in result:
            result.append(x)
    return result  # takes minutes for two lists of 100,000 items""",
    "a shallow copy": """import copy

template = {"name": "", "tags": []}
first = copy.copy(template)
first["tags"].append("new")
print(template)""",
}
_BUG_FORMS = [
    "This Python code does not do what I want. What is wrong, and how do I fix it?\n\n```python\n{x}\n```",
    "Review this Python code as if I were a junior colleague. Explain the problem and how to avoid it in future.\n\n```python\n{x}\n```",
]
_TEXTS = {
    "a legal clause": "The tenant shall be liable for any and all damages to the premises, howsoever caused, save where such damage arises from the negligence of the landlord or from ordinary wear and tear.",
    "corporate jargon": "Going forward, we will leverage cross-functional synergies to operationalize our key learnings and drive impactful outcomes across the value chain.",
    "a medical leaflet": "Concomitant administration with anticoagulants may potentiate the risk of haemorrhage; patients should be monitored and dosage adjusted where clinically indicated.",
    "an angry message": "I have asked you three times now. If you can't even manage to send one simple file, maybe you shouldn't be on this project at all.",
    "a rambling update": "So basically what happened is that we were going to launch on Monday, but then Tom found a thing with the payments, not a huge thing, but still, so we thought maybe Wednesday, although Lisa is away then, so it is probably Thursday, unless testing finds something else.",
    "a scientific abstract": "Participants who slept fewer than six hours showed a marked decline in sustained attention relative to controls, although no significant difference was observed in measures of long-term recall.",
    "a dull product text": "This is a water bottle. It is made of steel. It holds 750 ml. It keeps drinks cold for 24 hours. It comes in four colors. It does not leak.",
    "a message full of errors": "Their is alot of reasons why me and him was late, the train didnt came and than we losed our tickets so we has to buyed new one's.",
    "a policy change": "Effective from the first day of the forthcoming month, employees are required to submit requests for annual leave no fewer than twenty working days in advance of the intended commencement thereof.",
    "a passive report": "It was decided that the budget would be reduced. Mistakes were made in the planning phase, and the deadline was missed. Steps are being taken so that this is not repeated.",
    "a recipe in one block": "Chop two onions and fry them in butter until golden, add 300 g of rice and stir, then pour in a liter of hot stock bit by bit while stirring for about 18 minutes, take it off the heat, stir in 80 g of parmesan and season it.",
    "a technical explanation": "The client opens a TCP connection, negotiates TLS, sends an HTTP request with a bearer token, and the gateway validates the token before forwarding the request to the upstream service.",
}
_TEXT_FORMS = [
    "Rewrite this so that a twelve-year-old understands it, then list what you changed:\n\n\"{x}\"",
    "Make this shorter and clearer without losing any information. Explain your main edits:\n\n\"{x}\"",
    "Rewrite this in a warm, friendly tone, and then in a strictly professional one:\n\n\"{x}\"",
    "What is good and what is bad about the way this is written? Suggest an improved version:\n\n\"{x}\"",
]
_STORIES = {
    "a lighthouse keeper": "a lighthouse keeper who receives a letter addressed to someone who died a century ago",
    "the last library": "the last library in a city where nobody reads anymore",
    "a robot gardener": "a robot that is told to keep one plant alive",
    "a missed train": "two strangers who miss the same last train",
    "a found key": "a child who finds a key that fits every door in town",
    "a retired detective": "a retired detective whose neighbor's cat keeps bringing home clues",
    "a village without sound": "a village that wakes up one morning without any sound",
    "a letter to the future": "someone who writes to themselves ten years from now",
    "the clockmaker": "a clockmaker who can repair time but not relationships",
    "a snowed-in cafe": "five guests who are snowed in at a cafe overnight",
    "an honest thief": "a thief who only steals things that were already stolen",
    "a map with an error": "a mapmaker who invents an island and then receives a postcard from it",
    "the night shift": "a night nurse and a patient who cannot sleep",
    "an inherited recipe": "a woman who inherits a recipe with one missing ingredient",
    "a dragon with a job": "a dragon who works at a tax office",
}
_STORY_FORMS = [
    "Write a short story of about 300 words about {x}.",
    "Write the opening scene of a novel about {x}. Then explain how you tried to create tension.",
    "Write a poem about {x}, and describe the choices you made about form and rhythm.",
]
_DECISIONS = {
    "renting or buying": "rent or buy a home if I may move again in four years",
    "a new or used car": "buy a new small car or a three-year-old larger one",
    "cash or investing": "keep my savings in cash or invest them for ten years",
    "paying off a mortgage": "pay off my mortgage early or invest the money",
    "a laptop or a desktop": "buy a laptop or a desktop for video editing at home",
    "an electric or gas stove": "replace my gas stove with an induction one",
    "a master's degree": "do a master's degree or start working right away",
    "a startup or a large company": "take my first job at a startup or at a large company",
    "a cat or a dog": "get a cat or a dog as a single person with an office job",
    "train or plane": "take the train or a plane for a trip of 900 kilometers",
    "running or cycling": "start running or cycling to get fitter with bad knees",
    "meal kits or groceries": "use a meal kit service or plan my own groceries for two people",
    "a website builder or custom site": "use a website builder or hire a developer for my hairdressing salon",
    "PostgreSQL or MongoDB": "use PostgreSQL or MongoDB for a booking system",
    "a monolith or microservices": "build a monolith or microservices with a team of four",
    "Python or JavaScript first": "learn Python or JavaScript as my first programming language",
    "native or cross-platform": "build a native or a cross-platform app with a small budget",
    "paper or digital notes": "take notes on paper or on a tablet at university",
    "a gym or home workouts": "join a gym or work out at home as a beginner",
    "city or countryside": "raise young children in the city or in the countryside",
}
_DECISION_FORMS = [
    "Should I {x}? Give me a clear recommendation and explain when you would advise the opposite.",
    "Help me decide whether to {x}. Which questions should I ask myself first?",
]


def _expand(items: dict[str, str], forms: list[str]) -> dict[str, list[str]]:
    return {topic: [form.replace("{x}", x) for form in forms] for topic, x in items.items()}


def _count_divisors(n: int) -> int:
    count, p = 1, 2
    while n > 1:
        power = 0
        while n % p == 0:
            n //= p
            power += 1
        count *= power + 1
        p += 1
    return count


def _grid_paths(width: int, height: int, blocked: tuple[int, int]) -> int:
    paths = {(0, 0): 1}
    for x in range(width + 1):
        for y in range(height + 1):
            if (x, y) == blocked:
                paths[x, y] = 0
            elif (x, y) != (0, 0):
                paths[x, y] = paths.get((x - 1, y), 0) + paths.get((x, y - 1), 0)
    return paths[width, height]


def _maths() -> dict[str, dict[str, float]]:
    """topic -> prompt -> correct answer."""
    tasks = {
        "compound interest": {
            f"How much does ${p:,} grow to in {y} years at {r}% interest per year, compounded yearly? "
            "Show each step and round to the cent.": round(p * (1 + r / 100) ** y, 2)
            for p, r, y in [(2000, 4, 5), (3500, 3, 7), (12000, 6, 4), (750, 8, 6),
                            (5200, 5, 8), (1800, 7, 9), (26000, 2, 11), (640, 9, 3)]
        },
        "arithmetic series": {
            f"What is the sum of all multiples of {k} from {k} to {k * n}? Explain a method that avoids adding them one by one.":
            k * n * (n + 1) // 2
            for k, n in [(7, 83), (6, 118), (13, 57), (9, 146), (8, 77), (11, 95), (14, 63), (17, 41)]
        },
        "discounts and tax": {
            f"A jacket costs ${p}. It is discounted by {d}%, and then {t}% sales tax is added. What do I pay? "
            "Show the steps and round to the cent.": round(p * (100 - d) * (100 + t) / 10000, 2)
            for p, d, t in [(180, 35, 8), (249, 20, 6), (96, 15, 9), (320, 45, 7), (85, 30, 6), (139, 25, 8), (560, 15, 6), (418, 40, 9)]
        },
        "arrangements of letters": {
            f"In how many different ways can the letters of the word {w} be arranged? Explain why.":
            math.factorial(len(w)) // math.prod(math.factorial(w.count(c)) for c in set(w))
            for w in ["BANANAS", "LETTER", "COMMITTEE", "PEPPERONI",
                      "STATISTICS", "ASSESSES", "BALLOON", "ENGINEER"]
        },
        "choosing a committee": {
            f"A club has {w} women and {m} men. How many committees of {a} women and {b} men can it form? Explain your reasoning.":
            math.comb(w, a) * math.comb(m, b)
            for w, m, a, b in [(9, 7, 3, 2), (8, 11, 2, 4), (12, 6, 4, 3), (10, 10, 3, 3),
                               (7, 9, 2, 5), (11, 8, 5, 2), (6, 13, 3, 4), (14, 5, 4, 2)]
        },
        "average speed": {
            f"I drive {d} km at {u} km/h and return the same way at {v} km/h. What is my average speed for the whole trip, "
            "to one decimal? Explain why it is not simply the average of the two speeds.": round(2 * u * v / (u + v), 1)
            for d, u, v in [(120, 80, 50), (90, 100, 60), (150, 110, 70), (60, 90, 40), (200, 120, 85), (45, 50, 35), (300, 130, 95), (75, 70, 45)]
        },
        "exponential decay": {
            f"A {a} mg dose has a half-life of {h} hours. How many mg are left after {t} hours? "
            "Explain the steps and round to two decimals.": round(a * 0.5 ** (t / h), 2)
            for a, h, t in [(400, 6, 15), (250, 8, 20), (600, 5, 12), (90, 4, 14), (350, 7, 24), (120, 3, 10), (800, 9, 30), (500, 12, 31)]
        },
        "greatest common divisor": {
            f"What is the least common multiple of {a} and {b}? Use the Euclidean algorithm and show each step.":
            math.lcm(a, b)
            for a, b in [(252, 198), (924, 360), (1071, 462), (585, 273), (840, 396), (1155, 735), (672, 420), (1430, 858)]
        },
        "remainders": {
            f"What is the remainder when {a} to the power of {e} is divided by {n}? Show how to find it by hand.": pow(a, e, n)
            for a, e, n in [(7, 110, 143), (3, 200, 187), (5, 117, 221), (11, 90, 323), (2, 150, 209), (13, 75, 247), (6, 88, 253), (17, 64, 299)]
        },
        "inclusion and exclusion": {
            f"How many whole numbers from 1 to {n:,} are divisible by {a} or {b}? Explain how to avoid counting any twice.":
            n // a + n // b - n // math.lcm(a, b)
            for n, a, b in [(1000, 6, 8), (2500, 9, 12), (5000, 10, 14), (3000, 4, 15), (4200, 8, 18), (1500, 6, 21), (7000, 12, 20), (8800, 15, 35)]
        },
        "loan payments": {
            f"I borrow ${p:,} at {r}% interest per year and repay it in {n} equal monthly payments. How much is each payment? "
            "Use a monthly rate of one twelfth of the yearly rate, show the formula and round to the cent.":
            round(p * (r / 1200) / (1 - (1 + r / 1200) ** -n), 2)
            for p, r, n in [(12000, 6, 36), (25000, 4.5, 60), (8000, 9, 24), (180000, 3.6, 240), (15000, 7.2, 48), (5000, 12, 18)]
        },
        "geometric series": {
            f"What is the sum {a} + {a * q} + {a * q * q} + ... with {n} terms, where each term is {q} times the one before? Derive the formula you use.":
            a * (q ** n - 1) // (q - 1)
            for a, q, n in [(5, 2, 11), (4, 3, 8), (7, 2, 13), (2, 5, 7), (3, 4, 9), (11, 3, 7)]
        },
        "working together": {
            f"One pump empties a pool in {a} hours and another in {b} hours. How many minutes do they need together? "
            "Explain your approach and round to one decimal.": round(60 * a * b / (a + b), 1)
            for a, b in [(5, 8), (7, 4), (9, 6.5), (11, 7), (3, 10), (12, 5)]
        },
        "right triangles": {
            f"A ladder of {c} m leans against a wall with its foot {a} m from the wall. How high does it reach? "
            "Show the steps and round to two decimals.": round(math.sqrt(c * c - a * a), 2)
            for c, a in [(5.5, 1.4), (8, 2.1), (6.2, 1.8), (10, 2.7), (7.3, 2.2), (4.8, 1.3)]
        },
        "chance of at least one": {
            f"I roll a fair die {n} times. What is the probability of at least one six, as a percentage with one decimal? "
            "Explain why working with the opposite event is easier.": round(100 * (1 - (5 / 6) ** n), 1)
            for n in [3, 5, 7, 8, 11, 14]
        },
        "drawing without replacement": {
            f"A bag holds {r} red and {b} blue marbles. I draw two without putting the first back. What is the probability "
            "that both are red, as a percentage with one decimal? Explain each step.":
            round(100 * r * (r - 1) / ((r + b) * (r + b - 1)), 1)
            for r, b in [(7, 5), (9, 4), (7, 11), (13, 8), (8, 15), (5, 6)]
        },
        "weighted averages": {
            f"A course has a midterm worth {w}% and a final worth {100 - w}%. I scored {m} on the midterm. "
            f"What do I need on the final for an average of {t}? Show the equation and round to one decimal.":
            round((t - w * m / 100) / (1 - w / 100), 1)
            for w, m, t in [(35, 62, 75), (40, 71, 80), (30, 58, 70), (45, 66, 74), (25, 83, 86), (55, 69, 72)]
        },
        "number bases": {
            f"Convert the binary number {n:b} to decimal and explain the method.": n
            for n in [1453, 2741, 879, 3626, 1979, 5237]
        },
        "growth in reverse": {
            f"After a {r}% price increase, a machine costs ${p:,}. What did it cost before? "
            f"Explain why subtracting {r}% gives the wrong answer, and round to the cent.": round(p / (1 + r / 100), 2)
            for r, p in [(15, 2900), (8, 1250), (12, 4700), (22, 860), (6, 13400), (35, 5600)]
        },
        "mixing solutions": {
            f"How many liters of a {h}% salt solution must I add to {v} liters of a {l}% solution to get a {t}% solution? "
            "Set up the equation and round to two decimals.": round(v * (t - l) / (h - t), 2)
            for h, l, t, v in [(30, 5, 12, 16), (45, 10, 21, 13), (25, 3, 9, 22), (50, 8, 19, 17), (40, 6, 17, 27), (35, 4, 13, 19)]
        },
        "handshakes": {
            f"At a meeting, everyone shakes hands with everyone else once, and there are {n * (n - 1) // 2} handshakes. "
            "How many people are there? Show how to solve it as an equation.": n
            for n in [23, 34, 17, 41, 28, 52]
        },
        "circle areas": {
            f"A round table has a circumference of {c} cm. What is its area in square meters? "
            "Show the steps and round to two decimals.": round((c / 100) ** 2 / (4 * math.pi), 2)
            for c in [380, 455, 290, 512, 340, 420]
        },
        # Harder problems, mostly counted directly by code instead of with a formula.
        "digit sums": {
            f"How many whole numbers from 1 to {n:,} have digits that add up to {d}? Explain your method.":
            sum(sum(map(int, str(k))) == d for k in range(1, n + 1))
            for n, d in [(9999, 15), (99999, 11), (5000, 13), (30000, 19)]
        },
        "strings without a run": {
            f"How many strings of {n} zeros and ones never contain three ones in a row? Derive a recurrence.":
            sum("111" not in f"{k:0{n}b}" for k in range(2 ** n))
            for n in [10, 12, 13, 11]
        },
        "sums of dice": {
            f"I roll {n} fair dice. What is the probability that they add up to exactly {t}, as a percentage with two decimals? "
            "Show how you count the outcomes.":
            round(100 * sum(sum(roll) == t for roll in itertools.product(range(1, 7), repeat=n)) / 6 ** n, 2)
            for n, t in [(4, 17), (5, 21), (4, 11), (5, 13)]
        },
        "collecting all types": {
            f"Each cereal box holds one of {n} toys at random, all equally likely. How many boxes do I need on average "
            "to collect every toy? Explain why, and round to two decimals.": round(sum(n / k for k in range(1, n + 1)), 2)
            for n in [7, 9, 13, 11]
        },
        "bounded sums": {
            f"How many solutions does x + y + z = {n} have in whole numbers from 0 to {m}? Show your reasoning.":
            sum(0 <= n - x - y <= m for x in range(m + 1) for y in range(m + 1))
            for n, m in [(23, 11), (31, 14), (19, 9), (37, 16)]
        },
        "clocks and remainders": {
            f"What is the smallest positive whole number that leaves remainder {a} when divided by {p}, {b} when divided by {q} "
            f"and {c} when divided by {r}? Show each step.":
            next(k for k in itertools.count(1) if (k % p, k % q, k % r) == (a, b, c))
            for (a, p), (b, q), (c, r) in [((5, 7), (8, 11), (4, 13)), ((3, 8), (7, 9), (12, 17)),
                                           ((6, 11), (2, 15), (9, 19)), ((4, 9), (10, 13), (13, 16))]
        },
        "divisors of factorials": {
            f"How many positive divisors does {n}! have? Explain how you find them without computing the factorial.":
            _count_divisors(math.factorial(n))
            for n in [12, 15, 17, 20]
        },
        "blocked grid paths": {
            f"A robot walks from the top-left to the bottom-right corner of a grid, {w} steps right and {h} steps down in any "
            f"order. How many routes avoid the crossing that is {x} right and {y} down from the start? Explain your method.":
            _grid_paths(w, h, (x, y))
            for w, h, x, y in [(8, 6, 3, 4), (9, 7, 5, 2), (7, 7, 4, 3), (10, 5, 6, 3)]
        },
        "last digits of powers": {
            f"What are the last three digits of {a} to the power of {e}? Show how to find them by hand.": pow(a, e, 1000)
            for a, e in [(7, 222), (13, 145), (3, 518), (17, 93)]
        },
        "seating with a condition": {
            f"In how many ways can {n} people sit in a row if Ann and Ben must not sit next to each other and Carl must not "
            "sit at either end? Explain your reasoning.":
            sum(abs(p.index(0) - p.index(1)) > 1 and p[0] != 2 != p[-1] for p in itertools.permutations(range(n)))
            for n in [6, 7, 8, 5]
        },
    }
    return tasks


_MATHS = _maths()
ANSWERS = {prompt: answer for prompts in _MATHS.values() for prompt, answer in prompts.items()}

TASKS = {
    "coding": _expand(_CODING, _CODING_FORMS),
    "maths problems": {topic: list(prompts) for topic, prompts in _MATHS.items()},
    "databases": _expand(_SQL, _SQL_FORMS),
    "debugging": _expand(_BUGS, _BUG_FORMS),
    "writing": _expand(_WRITING, _WRITING_FORMS),
    "rewriting": _expand(_TEXTS, _TEXT_FORMS),
    "creative writing": _expand(_STORIES, _STORY_FORMS),
    "advice": _expand(_ADVICE, _ADVICE_FORMS),
    "planning": _expand(_PLANNING, _PLANNING_FORMS),
    "decisions": _expand(_DECISIONS, _DECISION_FORMS),
}


def is_correct(prompt: str, text: str) -> bool | None:
    """Whether the known answer appears in the text, or None if there is none."""
    if prompt not in ANSWERS:
        return None
    # Join digit groups, written as 10,752 or in LaTeX as 10{,}752, 10,\!752 or 10\,752.
    text = re.sub(r"(?<=\d)(?:\{?,\}?(?:\\!)?|\\[,;: ]|\u202f|\u00a0|\u2009)(?=\d{3}(?!\d))", "", text)
    return any(
        abs(float(number) - ANSWERS[prompt]) < 1e-6
        for number in re.findall(r"\d+(?:\.\d+)?", text)
    )
