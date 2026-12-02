# NLP-Based Classification of Financial Transactions
 
DSC 180A Capstone, Section D12 (Prism Data)
Aiden Lai, Vanessa Feng, Kerim Orucevic, Katie Hannigan. Mentor: Goutham Valeti.
 
This project classifies raw bank-transaction memos into 20 spending categories. We compare a TF-IDF baseline, a fastText classifier, and a hybrid classifier that combines ordered regular-expression rules with fastText. We also build account-month income and subscription features that we use in Quarter 2 to study financial distress.
 
## Repository layout
 
```
.
├── README.md
├── requirements.txt
├── pytest.ini                 runs the tests in test/ with src/ on the path
├── data/                      small labeled memo samples (see "Data" below)
├── src/
│   ├── classify/rules.py      hybrid classifier rules (v3.6), text cleaning, category list
│   └── subrec/                subscription recurrence features (classifiers, recurrence rules, metrics, plots)
├── notebooks/
│   ├── aiden/                 PA5 fastText tuning, PA7 subscription feature
│   ├── katie/                 TF-IDF baseline
│   ├── kerim/                 PA5 label expansion, rule batches (score, then revise)
│   ├── shared/                PA7 income feature
│   └── vanessa/               PA4 labeling, subscription recurrence analysis
├── test/                      pytest tests for src/subrec (synthetic data only)
├── docs/                      METHODS.md, TESTING.md, AI_USAGE.md, subrec_README.md
└── scripts/check_publication_ready.py   checks that no restricted data is about to be committed
```
 
## Data
 
### Full transaction data (restricted)
 
The full dataset was provided by Prism Data under a data-sharing agreement and is **not included in this repository**. It is available only to team members on UCSD's DSMLP / DataHub servers.
 
- 15 Parquet files, `ucsd_transactions_part_01_of_15.parquet` to `ucsd_transactions_part_15_of_15.parquet`, about 2.0 billion transactions across about 1.05 million accounts. Columns: `account_key`, `amount`, `credit_or_debit` (1 = money in, 2 = money out), `posted_date`, `memo`.
- One account balance file. Columns: `account_key`, `balance`, `balance_date`, `iso_currency_code`.
On DSMLP the files live in the team share:
 
```
~/teams/d12/UCSD - Data Share/
```
 
To use them, leave the files where they are and set the path variable at the top of each notebook (`BASE`, `DATA` or `HOME`, depending on the notebook) to that folder. Do not copy the Parquet files into this repository.
 
### Labeled samples in `data/`
 
| File | Rows | What it is |
|---|---|---|
| `label100.csv` | 100 | First hand-labeled memos (PA4) |
| `extra900memos.csv` | 900 | Additional memos drawn for PA5, with rule and fastText suggestions |
| `labels_v2_blank.csv` | 1,000 | Combined label sheet with train / validation / test split assignments |
| `memos_5000.csv` | 5,000 | Memo sample used for the income and subscription features |
 
## Setup
 
Python 3.11 is recommended (the code was tested on 3.11.5).
 
```bash
git clone https://github.com/kerimorucevic/DSC180A-D12-Capstone-Final-Project.git
cd DSC180A-D12-Capstone-Final-Project
 
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```
 
On DSMLP you can skip the virtual environment and run `pip install --user -r requirements.txt` instead.
 
## Running the code
 
### Tests (no data needed, a few seconds)
 
```bash
python -m pytest -q
```
 
These tests use synthetic data to check the subscription recurrence code.
 
### Notebooks (needs DSMLP data access)
 
Set the data path at the top of each notebook as described above, then run each one top to bottom, in this order:
 
1. `notebooks/vanessa/Vanessa_PA4.ipynb`
2. `notebooks/katie/khannigan_p2_tfidf.ipynb`
3. `notebooks/aiden/pa5_fasttext_1000.ipynb`
4. `notebooks/kerim/PA5_Kerim.ipynb`
5. `notebooks/kerim/Kerim_Rule_Batches.ipynb`
6. `notebooks/shared/income_feature.ipynb`
7. `notebooks/aiden/pa7_subscriptions.ipynb`
8. `notebooks/vanessa/subscription_recurrence_analysis.ipynb`
Outputs are written to `outputs_*` folders or to `~/private/`, which are git-ignored because they may contain memo text.

## Categories:

Transfers
- Zelle to friend, Venmo transfer, moving money between checking and savings, ACH transfer between own accounts
  
Food & Drink
- Dining. Starbucks, Chipotle, McDonald's, DoorDash, restaurants, boba shops, bars.
  
Shopping
- Amazon, Target, Zara, Sephora, Nike, Best Buy, etc
  
Groceries
- Trader Joe's, Whole Foods, Ralphs, Costco groceries, Walmart groceries
  
Subscriptions & Entertainment
- Netflix, Spotify, Hulu, movie theaters, concerts, video games, amusement parks
  
Miscellaneous
- Unrecognizable merchant, unclear transaction description, purchases that do not fit other categories
  
Gas
- Shell, Chevron, ExxonMobil, Mobil, Arco
  
Income/Deposits
- Payroll from employer, direct deposit, tax refund, interest earned, cash deposit
  
Cash Out (ATM)
- ATM withdrawal, cash withdrawal at bank, cash-back withdrawal at checkout
  
Fees & Adjustments
- Overdraft fee, ATM fee, late fee, account maintenance fee, bank correction
  
Professional Services
- Lawyer, accountant, tax preparation, consulting services, notary
  
Debit / Credit Payments
- Chase credit card payment, Amex bill payment, student loan payment, personal loan repayment
  
Finance & Investments
- Brokerage contribution, stock purchase, ETF purchase, mutual fund investment, Crypto
  
Automotive
- Car repair, oil change, tire replacement, car wash, vehicle registration
  
Travel
- Delta Airlines, Marriott, Airbnb, Uber, Lyft, rental cars
  
Bills & Utilities
- Electricity, water, internet, phone bill, rent, gas utility bill
  
Health & Wellness
- Doctor visits, CVS prescription, dental cleaning, therapy, gym membership
  
Gifts & Donations
- Charitable donations, GoFundMe contributions, birthday gifts, nonprofit donations
  
Education
- Tuition, Textbooks, School Supplies
  
Uncertain
- Anything that’s vague where we cannot determine what the transaction was on falls here.

## AI Notice:

We used Claude to assist with this project as advised by our mentor and TA. It was extremely helpful when trying to use new libraries and models such as fastText and complex TFIDF algorithms. Although we were unfamiliar with how to use them and how they worked, Claude allowed us to apply them without fully understanding them, which shows how AI can be extremely advantageous when tasked with something you may not be fully equipped to complete. We were careful not to upload any of the private data that Prism provided us with, as that could potentially be leaked to outside sources!
