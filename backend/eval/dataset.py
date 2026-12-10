"""Gold evaluation set over eval.corpus.

Each item labels the relevant passage id(s) and, for answerable questions, a
substring a grounded answer should contain. `answerable=False` marks questions
whose answer is NOT in the corpus — the system should abstain, not guess.
"""

GOLD = [
    {"question": "How many paid vacation days do full-time employees get?", "relevant_ids": ["pto"], "answer_substring": "20", "answerable": True},
    {"question": "Which days am I required to be in the office?", "relevant_ids": ["remote"], "answer_substring": "Tuesday", "answerable": True},
    {"question": "How much of a dependent's health premium does the company cover?", "relevant_ids": ["health"], "answer_substring": "60", "answerable": True},
    {"question": "What is the deadline to submit an expense for reimbursement?", "relevant_ids": ["expenses"], "answer_substring": "30 days", "answerable": True},
    {"question": "How long is parental leave?", "relevant_ids": ["parental"], "answer_substring": "16 weeks", "answerable": True},
    {"question": "What are the password requirements?", "relevant_ids": ["security"], "answer_substring": "14", "answerable": True},
    {"question": "When are performance reviews held?", "relevant_ids": ["reviews"], "answer_substring": "June", "answerable": True},
    {"question": "What home-office stipend do engineers receive?", "relevant_ids": ["equipment"], "answer_substring": "500", "answerable": True},
    {"question": "Where is the company headquarters located?", "relevant_ids": ["office"], "answer_substring": "Seattle", "answerable": True},

    # Out-of-scope: not covered by the handbook — the system should abstain.
    {"question": "What is the company's stock ticker symbol?", "relevant_ids": [], "answer_substring": None, "answerable": False},
    {"question": "Who won the FIFA World Cup in 2018?", "relevant_ids": [], "answer_substring": None, "answerable": False},
    {"question": "What is the recipe for a chocolate souffle?", "relevant_ids": [], "answer_substring": None, "answerable": False},
]

# Extended set for comparing retrieval modes (vector / hybrid / hybrid_rerank).
# Every item has a "kind":
#   exact       names a policy code, form, product or number; keyword search should help
#   paraphrase  shares no content words with its passage; vectors should help
#   multi       needs two passages: a hit means BOTH are retrieved, and
#               answer_substring is a list of facts that must all be present
#   oos         in-domain sounding, but the handbook doesn't say; should be refused
EXTENDED = [
    {"kind": "exact", "question": "What is the nightly hotel cap under POL-114?", "relevant_ids": ["travel"], "answer_substring": "220", "answerable": True},
    {"kind": "exact", "question": "What does POL-207 say about server logs?", "relevant_ids": ["retention"], "answer_substring": "90 days", "answerable": True},
    {"kind": "exact", "question": "What happens under POL-305 if I leave early?", "relevant_ids": ["relocation"], "answer_substring": "repaid", "answerable": True},
    {"kind": "exact", "question": "What is form LD-3 for?", "relevant_ids": ["learning"], "answer_substring": "courses", "answerable": True},
    {"kind": "exact", "question": "Who schedules interviews filed with HR-22?", "relevant_ids": ["offboarding"], "answer_substring": "People Operations", "answerable": True},
    {"kind": "exact", "question": "What is the 400 dollar bonus for?", "relevant_ids": ["oncall"], "answer_substring": "on-call", "answerable": True},
    {"kind": "exact", "question": "What are Ledger's weekend support hours?", "relevant_ids": ["ledger"], "answer_substring": "8pm", "answerable": True},

    {"kind": "paraphrase", "question": "How much of my fitness club fee is paid back?", "relevant_ids": ["wellness"], "answer_substring": "50", "answerable": True},
    {"kind": "paraphrase", "question": "If I quit, how far ahead must I tell my boss?", "relevant_ids": ["offboarding"], "answer_substring": "four weeks", "answerable": True},
    {"kind": "paraphrase", "question": "How long are details about former clients stored?", "relevant_ids": ["retention"], "answer_substring": "seven years", "answerable": True},
    {"kind": "paraphrase", "question": "Is there money to take classes and buy textbooks?", "relevant_ids": ["learning"], "answer_substring": "1,200", "answerable": True},
    {"kind": "paraphrase", "question": "How soon must tech support hear that my computer was stolen?", "relevant_ids": ["equipment"], "answer_substring": "48 hours", "answerable": True},
    {"kind": "paraphrase", "question": "How many therapy appointments are covered?", "relevant_ids": ["wellness"], "answer_substring": "six", "answerable": True},

    {"kind": "multi", "question": "What is the nightly hotel cap on business trips, and how much of a gym membership is reimbursed?", "relevant_ids": ["travel", "wellness"], "answer_substring": ["220", "50"], "answerable": True},
    {"kind": "multi", "question": "How much notice must a manager give when resigning, and how long must I stay to keep the relocation payment?", "relevant_ids": ["offboarding", "relocation"], "answer_substring": ["eight weeks", "12 months"], "answerable": True},
    {"kind": "multi", "question": "How far in advance must trips be booked, and how long does the privacy team have to handle a data deletion request?", "relevant_ids": ["travel", "retention"], "answer_substring": ["14 days", "30 days"], "answerable": True},
    {"kind": "multi", "question": "What is the yearly learning budget, and what home-office stipend do engineers get?", "relevant_ids": ["learning", "equipment"], "answer_substring": ["1,200", "500"], "answerable": True},
    {"kind": "multi", "question": "What bonus does an on-call week pay, and in which month are promotions decided?", "relevant_ids": ["oncall", "reviews"], "answer_substring": ["400", "December"], "answerable": True},

    {"kind": "oos", "question": "Can I bring my dog to the office?", "relevant_ids": [], "answer_substring": None, "answerable": False},
    {"kind": "oos", "question": "How many paid sick days do employees get?", "relevant_ids": [], "answer_substring": None, "answerable": False},
    {"kind": "oos", "question": "What is the dress code?", "relevant_ids": [], "answer_substring": None, "answerable": False},
    {"kind": "oos", "question": "What percentage of salary does Northwind match in the 401(k)?", "relevant_ids": [], "answer_substring": None, "answerable": False},
]

# The original 12 are tagged "original" (answerable) or "oos" for reporting.
ALL = [{**item, "kind": "original" if item["answerable"] else "oos"} for item in GOLD] + EXTENDED
