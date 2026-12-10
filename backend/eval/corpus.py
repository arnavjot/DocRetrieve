"""Synthetic evaluation corpus — a fictional company handbook.

Self-contained so the retrieval eval needs no external PDF. Each passage covers
exactly one topic, which lets us label which passage is relevant to each
question in eval.dataset.
"""

CORPUS = [
    {"id": "pto", "text": "Paid Time Off. Full-time employees at Northwind Software accrue 20 days of paid vacation per year, on top of 10 company holidays. Vacation begins accruing on the first day of employment, and unused days roll over up to a maximum of 30 days."},
    {"id": "remote", "text": "Remote Work. Northwind runs a hybrid model. Employees may work remotely up to three days a week but must be in the office on Tuesdays and Thursdays for team collaboration. Fully-remote arrangements require director approval."},
    {"id": "health", "text": "Health Insurance. The company covers 100% of the employee medical and dental premium and 60% of the premium for dependents. Coverage starts on the first of the month following your start date. Open enrollment is each November."},
    {"id": "expenses", "text": "Expense Reimbursement. To be reimbursed, submit receipts through the Expensify portal within 30 days of the purchase. Any expense over 75 dollars needs manager approval. Reimbursements are paid on the next payroll cycle."},
    {"id": "conduct", "text": "Code of Conduct. Employees are expected to treat colleagues, customers, and partners with respect. Harassment, discrimination, and retaliation are strictly prohibited and may lead to termination. Concerns can be reported anonymously to the ethics hotline."},
    {"id": "security", "text": "Information Security. Passwords must be at least 14 characters long and combine letters, numbers, and symbols. Multi-factor authentication is mandatory on all company systems. Never share credentials or store them in plaintext."},
    {"id": "parental", "text": "Parental Leave. Northwind offers 16 weeks of fully-paid parental leave to every new parent, regardless of gender, after the birth or adoption of a child. Leave can be taken any time within the first year and may be split into two blocks."},
    {"id": "reviews", "text": "Performance Reviews. Formal performance reviews happen twice a year, in June and December. Each review includes a self-assessment, peer feedback, and a manager evaluation. Promotion decisions are made during the December cycle."},
    {"id": "equipment", "text": "Equipment. Every engineer receives a company laptop, an external monitor, and a 500 dollar home-office stipend. Hardware is refreshed every three years. Lost or damaged equipment must be reported to IT within 48 hours."},
    {"id": "office", "text": "Office and Hours. Headquarters is at 500 Harbor Street in Seattle. Core working hours are 10am to 4pm Pacific, during which employees are expected to be reachable. The office has 24/7 badge access."},

    # Added for the extended retrieval eval: policy codes, form and product
    # names and specific numbers (where keyword search should help), with
    # vocabulary that overlaps other passages ("30 days", Seattle, forms, dollars).
    {"id": "travel", "text": "Business Travel (POL-114). Flights longer than 6 hours may be booked in premium economy. Hotels are capped at 220 dollars per night in most cities. Every trip must be booked through the TravelDesk tool at least 14 days in advance."},
    {"id": "retention", "text": "Data Retention (POL-207). Customer records are kept for seven years after an account closes and are then deleted. Server logs are kept for 90 days. Requests to delete personal data are handled by the privacy team within 30 days."},
    {"id": "learning", "text": "Learning Budget. Each employee has 1,200 dollars a year for courses, books, and conferences. Requests are filed on form LD-3 and approved by your manager. Unused budget does not carry over to the next year."},
    {"id": "oncall", "text": "On-Call Rotation. Engineers on the Ledger team join the on-call rotation one week in eight. Each on-call week pays a flat 400 dollar bonus, and a page outside working hours earns a day off in lieu. Incidents are tracked in PagerDuty."},
    {"id": "offboarding", "text": "Leaving Northwind. Resignations require four weeks of notice for staff and eight weeks for managers. Return your laptop and badge on your last day. Exit interviews are scheduled by People Operations using form HR-22."},
    {"id": "relocation", "text": "Relocation (POL-305). Employees who move to Seattle for a role receive a one-time relocation payment of 8,000 dollars. If you leave within 12 months of moving, the payment must be repaid in full."},
    {"id": "wellness", "text": "Wellness. Northwind reimburses gym memberships up to 50 dollars a month and offers free counselling through the employee assistance programme, up to six sessions a year."},
    {"id": "ledger", "text": "Northwind Ledger. Ledger is the company's flagship accounting product. Version 5 shipped in March. Customer support for Ledger runs 24 hours a day on weekdays and from 8am to 8pm on weekends."},
]
