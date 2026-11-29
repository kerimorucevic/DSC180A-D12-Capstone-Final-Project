# Kerim memo rules v3.6 (2026-11-29): v3.5 + fixes from batch-4 errors. Frozen for the batch-5 confirmation run.
# Kerim memo rules v3.5 (2026-11-29): v3.4 + fixes from batch-3 errors.
# Kerim memo rules v3.4 (2026-11-29): v3.3 + fixes from batch-2 errors.
# v3.3 header kept below for history.
# Kerim memo rules v3.3 (2026-11-29): v3.2 + batch-1 conventions and fixes.
# Conventions decided by Kerim after batch 1:
#   * Brigit / Cleo / Empower memberships and small app fees are Subscriptions & Entertainment (Brigit 'Protection' stays debt)
#   * GrubHub / Lyft credits are refunds (unchanged rule behaviour)
#   * Sam's Club is Groceries; Klarna*Temu is Shopping (unchanged rule behaviour)
#   * every purchase at a gas-station brand is Gas (7-Eleven, Speedway, Circle K, Kwik ... included)
#   * Baytree is gambling (unchanged rule behaviour)
import re
import numpy as np
import pandas as pd

CATEGORIES = [
    "Transfers", "Food & Drink", "Shopping", "Groceries", "Subscriptions & Entertainment",
    "Miscellaneous", "Gas", "Income / Deposits", "Cash Out (ATM)", "Fees & Adjustments",
    "Professional Services", "Debt / Credit Payments", "Finance & Investments", "Automotive",
    "Travel", "Bills & Utilities", "Health & Wellness", "Gifts & Donations", "Education", "Uncertain",
]

def text_lower(s):
    return re.sub(r"\s+", " ", str(s).lower()).strip()

def _mask_token(m):
    tok = m.group(0)
    digits = sum(ch.isdigit() for ch in tok)
    return " <num> " if digits >= 4 or (len(tok) >= 8 and digits >= 2) else tok

def text_norm(s):
    s = str(s).lower().replace("[name]", " <name> ")
    s = re.sub(r"https?://\S+|www\.\S+", " <url> ", s)
    s = re.sub(r"\b\d{1,2}/\d{1,2}(/\d{2,4})?\b", " <date> ", s)
    s = re.sub(r"\bx{3,}[0-9x]*", " <mask> ", s)
    s = re.sub(r"[a-z0-9]*\d[a-z0-9]*", _mask_token, s)
    s = re.sub(r"[^a-z0-9<>&' ]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()

_BOILER = re.compile(r"^(?:(?:purchase authorized on|money transfer authorized on|recurring payment authorized on|"
                     r"visa debit purchase|debit card purchase|debit purchase|pos purchase|pos db|pos debit|"
                     r"checkcard|purchase|withdrawal pos|withdrawal|mobile purchase|business to business ach|"
                     r"pos adjustment|point of sale)\s*)+")
_DROP = {"card", "on", "the", "to", "from", "for", "of", "payment", "<date>", "<num>", "<mask>", "<url>", "<name>", "ach", "web", "ppd", "id", "co"}

def memo_pattern(norm):
    t = _BOILER.sub("", norm)
    toks = [w for w in t.split() if w not in _DROP and not w.isdigit()][:3]
    return " ".join(toks) if toks else "(empty)"

_DIR = {"1": "credit", "2": "debit", "c": "credit", "d": "debit", "cr": "credit", "dr": "debit", "credit": "credit", "debit": "debit"}
def to_direction(v):
    return _DIR.get(re.sub(r"\.0$", "", str(v).strip().lower()), "unknown")

def std_frame(df):
    """Parquet rows → account_key, date, amount (unsigned), direction, memo_raw. credit_or_debit: 1 = credit, 2 = debit."""
    df = df.copy()
    df["memo_raw"] = df.pop("memo").map(lambda b: b.decode("utf-8", "replace") if isinstance(b, (bytes, bytearray)) else ("" if b is None else str(b)))
    df["account_key"] = df["account_key"].astype(str).str.replace(r"\.0$", "", regex=True)
    df["date"] = pd.to_datetime(df["posted_date"], errors="coerce")
    df["amount"] = pd.to_numeric(df["amount"], errors="coerce").astype(float)
    df["direction"] = df["credit_or_debit"].map(to_direction)
    return df[["account_key", "date", "amount", "direction", "memo_raw"]]

def add_text_cols(df):
    df["text_lower"] = df["memo_raw"].map(text_lower)
    df["text_norm"] = df["memo_raw"].map(text_norm)
    df["pattern"] = df["text_norm"].map(memo_pattern)
    return df

# ---- PA7 rules v3: ordered regex rules (first match wins) ----------------------------------------
# (rule_id, category, regex, confidence, direction-required-or-None)
# Changes vs PA5 are driven by the 293 train+validation rows the PA5 rules missed or got wrong:
#   * city / word collisions removed ("falls CHURCH va", "nail BAR", "METRO mart", "boston COLLEGE dining")
#   * direction is used: income rules fire on credits only; a credit at a merchant is a refund
#   * new families: gambling, convenience/vending/liquor, regional gas + grocery chains, lease/BNPL/mortgage,
#     bank-specific transfer wording (tfr-to, save as you go, money transfer authorized ...)
PRETAG_RULES = [
    # 0. memo carries no merchant information at all
    ("no_info",      "Uncertain",          r"^\s*(withdrawal|date|debit|credit|pos|purchase|card)?\s*[\d/ :.#*x-]*\s*$|^\s*\[name\]\s*$", "high", None),

    # 1. refunds / reversals / adjustments (before every merchant rule)
    ("p2p_adj",      "Transfers",          r"pos adjustment.*(zelle|cash app|venmo|visa direct)", "high", None),
    ("refund_kw",    "Fees & Adjustments", r"\b(purchase return|debit card return|merchandise return|return authorized|refund|pos adjustment|"
                                           r"adjustment|correction|reversal|provisional credit|chargeback|rebate|dispute credit|returned withdrawal|return posted check)\b", "high", None),
    ("gym_early",    "Health & Wellness",  r"\b(planet fit\w*|iclub|pf [a-z ]+ type|24 hour fitness|la fitness|anytime fitness|"
                                           r"equinox|crunch fit\w*|orangetheory|ymca|gold'?s gym)", "high", "debit"),
    ("ewa_fee_named", "Subscriptions & Entertainment", r"(davesubfee|dave sub ?fee|albert genius|\bvola\b(?!.*(repay|advance|loan)))", "high", "debit"),
    ("ewa_member",   "Subscriptions & Entertainment", r"\b(dave|brigit|cleo|empower|floatme|klover|albert|moneylion)\b.{0,25}\b(membership|subscription)\b", "high", "debit"),
    ("fee",          "Fees & Adjustments", r"\b(overdraft|nsf|insufficient funds|returned item|service charge|maintenance fee|monthly fee|"
                                           r"late fee|atm fee|intl txn fee|foreign transaction|interest charge|finance charge|"
                                           r"wire fee|paper statement|overdrawn|handling chg|fees?)\b", "high", None),

    # 1b. named gambling operators, before P2P / deposit wording (v3.3: "PrizePicks Visa Direct", "Prizepicks Deposit")
    ("gambling_named", "Subscriptions & Entertainment", r"(prizepicks|dabble|underdog|draftkings|fanduel|fd sptsbk|sptsbk|sportsbook|betmgm|mcluck|chumba|"
                                                        r"luckyland|pulsz|wow ?vegas|fliff|baytree|crown ?coins|sidepot|hard rock bet|bet365|betrivers|"
                                                        r"espn bet|kalshi|polymarket|baca game)", "high", None),

    ("bnpl_early",   "Debt / Credit Payments", r"(sp aff\b|pypl ?payin ?4|paypal pay ?in ?4|\bpay ?in ?4\b|\bpay later\b)", "high", "debit"),
    # 1c. a merchant sold through a platform keeps the merchant's category
    ("shop_early",   "Shopping",           r"(tiktok shop|palmstreet|alipay|adore me|mercari|fireworks)", "high", "debit"),

    # 2. own-savings sweeps (before earned-wage-access names such as "earnin svngs", "albert savings")
    ("savings",      "Transfers",          r"\b(savings|svngs|save as you go|save your change|round[- ]?up|keep ?the ?change|to checking|from checking)\b", "high", None),

    # 3. income (credits only)
    ("payroll",      "Income / Deposits",  r"\b(payroll|adhoc dd|pepsico|direct dep|dir dep|salary|salar|paycheck|ppd payroll|adp\b|gusto|paychex|wages|"
                                           r"workday|intuit payroll|trinet|paycom|paylocity|ceridian|dayforce|dfas|homebase|direct deposit|staffing)", "high", "credit"),
    ("gov_income",   "Income / Deposits",  r"\b(irs treas|tax ref|tax refund|ssa treas|ssi\b|soc sec|social security|xxsupp sec|treas 310|"
                                           r"unemployment|\bui (benefit|payment)|edd\b|va benefit|vacp treas|child benefit|"
                                           r"canada (child|pension|workers)|child sup\w*|province of|prov of|state of \w+ refund)", "high", "credit"),
    ("interest",     "Income / Deposits",  r"\b(interest (paid|earned|payment|credit)|dividend)\b", "high", "credit"),
    ("gig_payout",   "Income / Deposits",  r"\b(stripe transfer|spark driver|doordash.*(dasher|payout|pay)|dasher|uber.*(driver|payout|partner)|"
                                           r"lyft.*(driver|payout)|instacart.*(shopper|payout|payment)|shipt.*pay|amazon flex|roadie|"
                                           r"uber pro card|from gopuff|grubhub.*(driver|pay)|rasier|received rtp square|square inc.*(payout|deposit))", "high", "credit"),
    ("invest",       "Finance & Investments", r"\b(robinhood|webull|fidelity|vanguard|schwab(?!'?s\b)|etrade|e\*trade|acorns|stash|betterment|wealthfront|"
                                              r"m1 finance|public\.com|coinbase\w*|binance|kraken|gemini|crypto|brokerage|meetdapper\S*|dapper labs|nflallday\S*|nba ?top ?shot|opensea|nft)\b", "high", None),
    ("ewa_named",    "Income / Deposits",  r"(brigit|earnin|moneylion|instacash|klover|float ?me|branch messenger|grid\b|mypay advance|cash adv\w*|salary adv\w*|dave inc|cleo|"
                                           r"bright money|credit ?genie|possible finance|solo funds|vola|dailypay|oneblinc|bree technologies|true finance|grant money|nyble|keeper instant)", "high", "credit"),
    ("maplebear_cr", "Fees & Adjustments", r"maplebear", "high", "credit"),
    ("evergreen",    "Finance & Investments", r"evergreen servic\w*", "high", "debit"),
    ("mort_early",   "Debt / Credit Payments", r"\b(mortgage|mtg)\b", "high", "debit"),
    ("loan_cr",      "Debt / Credit Payments", r"\b(loan express|funding loan|loan proceeds|loan disb\w*|speedy cash|cashnetusa|check ?n ?go)", "high", "credit"),
    ("paypal_in",    "Transfers",          r"(from paypal|paypal.{0,20}(cashout|cash out|transfer))", "high", "credit"),
    ("p2p",          "Transfers",          r"\b(authorized pmt paypal|zelle|venmo|cash ?app|cash\s*/\s*app\*|square cash|apple cash|interac e-?transfer|e-?transfer|"
                                           r"p2p|moneygram|western union|remitly|rmtly|xoom|payper inc|visa money transfer|visa direct|e-?tfr|etrnsfr|"
                                           r"third pa?rty|ath movil|ria financial|wuvisa\w*|money app|zel\b|bossrev|moneytransfe\w*|internet banking (fulfill|request|internet)|vault)", "high", None),
    ("deposit",      "Income / Deposits",  r"\b(cash deposit|atm deposit|mobile deposit|check deposit|remote deposit|branch deposit|"
                                           r"edeposit|counter deposit|atm check deposit|atm dep)\b", "high", "credit"),
    ("superpay",     "Debt / Credit Payments", r"super ?pay", "high", "debit"),
    ("own_xfer",     "Transfers",          r"\b(online transfer|internet transfer|mobile banking transfer|funds transfer|money transfer|"
                                           r"transfer (to|from)|internal transfer|tfr-?(to|fr)|tfr|frmsavings|frmchecking|transfer|xfer)\b(?!.*paypal)", "high", None),
    ("ewa_credit",   "Income / Deposits",  r"\b(mypay advance|cash adv\w*|advance|dave\b|earnin|brigit|cleo|klover|moneylion|floatme|empower|albert\b)", "low", "credit"),
    ("deposit_gen",  "Income / Deposits",  r"\bdeposit\b", "low", "credit"),

    # 4. cash
    ("atm",          "Cash Out (ATM)",     r"\b(atm|abm|cash withdrawal|withdrawal at|withdrawal made in a branch|non-?chase atm)\b|^(?!.*purchase).*\b(cash ?back)\b", "high", "debit"),

    # 5. debt, credit, lease, BNPL
    ("card_pmt",     "Debt / Credit Payments", r"\b(card payment|credit card|credit crd|crd pmt|crd autopay|crd epay|card autopay|cc pmt|payment thank you|"
                                               r"capital one|discover|amex|american express|credit one|citi card|"
                                               r"chase card|synchrony|barclaycard|amazon (store )?card|applecard|apple card)\b", "high", None),
    ("loans",        "Debt / Credit Payments", r"\b(loan|navient|nelnet|mohela|aidvantage|sallie mae|great lakes|upstart|lendingclub|avant|oportun|"
                                               r"onemain|repayment|creditninja|credit ninja|flex finance|getflex|true finance|grid payment|getgrid|"
                                               r"progressive ?leas\w*|rent[- ]a[- ]center|acima|snap finance|katapult|aaron'?s|lease p\w*|bright money|"
                                               r"credit ?genie|possible finance|oppfinanc\w*|atlas ?financial|concora credit|solo funds|oneblinc|"
                                               r"instacash repay\w*|paywithfour|vola|autopay|honda pmt|ally paymt|midland credit|first investors|"
                                               r"authorized pmt|cnac|beem app|trybeem\S*|tilt\.com|bree technologies|paycheck settlement|\bmdg\b|possible wa|credit ?fresh|security-?fin\w*|speedy cash|advance america|lendmark|transform credit|check ?n ?go|ace cash|giggle finance|glass ?mtn ?cap\w*|glass mountain capital|credit acceptance|world finance|mariner finance|regional finance|tower loan)", "high", None),
    ("bnpl",         "Debt / Credit Payments", r"^(?!.*klarna\s*\*).*\bklarna\b|\b(affirm|afterpay|sezzle(?!\s*\*\s*premium)|zip pay|zip ?co\b|zip\*|quadpay)", "high", None),
    ("ewa_sub",      "Subscriptions & Entertainment", r"\b(brigit|cleo|empower|albert|klover|dave|moneylion|floatme)\b.*\b(membership|subscription|monthly fee|premium)\b|"
                                                      r"\b(membership|subscription)\b.*\b(brigit|cleo|empower)\b|\bcleo ai\b(?!.*(advance|repay|express))", "high", "debit"),
    ("ewa_debit",    "Debt / Credit Payments", r"\b(dave\b|earnin|brigit|cleo|klover|moneylion|floatme|empower|mypay|albert\b)", "low", "debit"),

    # 7. bills: insurance before automotive (insurers were being tagged Automotive)
    ("insurance",    "Bills & Utilities",  r"geico|\b(insurance|progressive(?! ?leas)|state farm|allstate|liberty mutual|natl gen|national general|"
                                           r"farmers ins|usaa p&c|lemonade|\w+ ins\b|ins prem)", "high", "debit"),
    ("utilities",    "Bills & Utilities",  r"\b(electric|energy|southwest gas|power co|pg&e|pge|sdg&e|sdge|edison|duke energy|socalgas|gas co\b|"
                                           r"national grid|entergy|l2g |link2gov|sanitation|water (bill|dept|district)|city water|county water|sewer|waste management|"
                                           r"republic services|utility|utilities|con ed\b|pwr\b|residential pmts)", "high", None),
    ("telecom",      "Bills & Utilities",  r"(\bcomcast|\bxfinity|\bspectrum|\bverizon|\bat&t|\batt\*|\bt-mobile|\bsprint\b|\bcricket wireless|"
                                           r"\bmetro by t|\bboost mobile|\bmetro ?pcs|\btmobile|\batt\b|\boptimum\b|\bvzw\w*|\btelus\b|\bmint mobile|\bding\b|\bgtl\b|inmate|securus|\bfido\b|^ach/boost|\bboost mobile|\bvisible\b|\bcox comm|\bfrontier comm|"
                                           r"\bcable\b|\bwireless\b|\binternet svc)", "high", None),
    ("tax_pmt",      "Bills & Utilities",  r"usataxpymt|irs (tax|pmt|payment)|state tax pmt", "high", "debit"),
    ("rent",         "Bills & Utilities",  r"\b(rent(?![- ]?a[- ]?c)|property management|apartments|leasing office|landlord)\b", "low", "debit"),

    # 8. gambling / adult / streaming (before food so "seaworld-food" stays food but "draftkings" is not shopping)
    ("gambling",     "Subscriptions & Entertainment", r"(prizepicks|underdog|draftkings|fanduel|jbox|\bgames?\b|crown ?coins|sidepot|wow ?vegas|starfish|lucky horseshoe|coolplay|moonactive|tripeaks|imvu|tapon|golden ?nugge\w*|aviagames|hard rock|modo gold|gold coins|fanatics sportsb\w*|\btvg\b|golden ?nugget|fd sptsbk|sptsbk|sportsbook|betmgm|\bmgm\b|caesars|"
                                                      r"bet365|betrivers|espn bet|hard rock bet|casino|lottery|\bolg\b|chumba|luckyland|pulsz|"
                                                      r"wow vegas|mcluck|fliff|powerplay|c-?rewar\w*|ilixium|baytree|bingo|\bslots?\b|kalshi|polymarket)", "high", None),
    ("streaming",    "Subscriptions & Entertainment", r"(amazon digital|uber pass|uber one|netflix|spotify|hulu|disney ?(\+|plus)|\bhbo|max\.com|peacock|paramount|youtube|"
                                                      r"apple\.? ?com[/ ]bill|itunes|google|prime video|amazon prime|audible|sirius|pandora|tiktok|"
                                                      r"patreon|roku|zoom\.?us|zoom us|\baol\b|one apple par\w*|^\s*apple\s*$|scentbird|chaturbill|onlyfans|probiller|\bof london\b|crunchyroll|twitch)", "high", None),

    ("pets",         "Shopping",           r"\b(pet supermarket|petco|petsmart|pet supplies|pet food|chewy)", "high", "debit"),

    # 9. groceries before food ("whole FOODS", "food lion", "key foods")
    ("grocer",       "Groceries",          r"\b(trader joe|whole foods|wholefds|ralphs|vons|albertsons|safeway|kroger|aldi|publix|h-?e-?b\b|"
                                           r"food ?4 ?less|sprouts|smart & final|stater bros|winco|wegmans|meijer|food lion|stop & shop|"
                                           r"hy-?vee|piggly|freshco|99 ranch|h mart|supermarket|grocery|groceries|farmers market|"
                                           r"harris te\w*|key foods?|lidl|giant \d|giant food|instacart|bjs wholesale|bj's|nesters market|"
                                           r"shoprite|save-?a-?lot|food city|fresh market|winn-?dixie|ingles|jewel|costco whse|sam'?s ?club|maplebear|super f\w*|supermark\w*|fine fair|giant eagle|c ?town|star osco|shaws|cost less|fresh stop|carniceria|meat market|meat sup\w*|halal (meat|market|grocer\w*)|carnes|primo water|mercado|schnucks|morton williams|weis markets|price chopper|tops markets|hannaford|fiesta mart|el super|vallarta|cardenas|fry'?s food|king soopers|dillons|mariano'?s|foods|foo-\d+)", "high", "debit"),

    # 10. personal care before the food rule's "bar"
    ("salon",        "Health & Wellness",  r"\b(nails?|salon|barber|spa)\b", "low", "debit"),
    ("beauty_shop",  "Shopping",           r"\b(beauty (mart|supply)|sally beauty)", "high", "debit"),

    # 11. food & drink (restaurants, delivery, convenience, vending, liquor)
    ("delivery",     "Food & Drink",       r"(uber\s*\*?\s*eats|doordash|grubhub|postmates|caviar|seamless)", "high", None),
    ("gas_brand",    "Gas",                r"\b(7-?eleven|seven eleven|speedway|circle k|wawa|sheetz|quik ?trip|qt \d+|racetrac\w*|raceway|kwik ?(trip|star|stop|fill|sak)|"
                                           r"casey'?s|murphy ?(usa|express)|love'?s travel|flying j|pilot travel|maverik|buc-?ee'?s|cumberland farms|stripes|"
                                           r"thorntons|get ?go|royal farms|kum ?& ?go|holiday station\w*|enmarket|pic n pump|shell|chevron|exxon\w*|mobil|"
                                           r"valero|marathon|sunoco|texaco|citgo|arco|bp#?|union 76|phillips 66|conoco|sinclair|amoco\S*|"
                                           r"supercharger|ev charg\w*|chargepoint|electrify america|automated petroleum|tiger mart|south boston q|super stop|se\*0601|bizee)\b", "high", "debit"),
    ("restaurants",  "Food & Drink",       r"(\b(starbucks|dunkin|peet'?s?|dutch bros|mcdonald'?s?|chipotle|taco|chick-?fil|wendy'?s?|burger\w*|"
                                           r"in-n-out|in n out|panda express|domino'?s?|pizza|papa john'?s?|kfc|popeye'?s?|jack in the box|"
                                           r"panera|subway|sonic drive|five guys|shake shack|boba|tea house|cafe|coffee|restaura\w*|grill|"
                                           r"bistro|kitchen|sushi|ramen|taqueria|brewery|pub|bars?|365 market|chicken|waffle|bbq|diner|deli|"
                                           r"bakery|donuts?|dining|pollo|wings|zaxby'?s?|jersey mike'?s?|jimmy john'?s?|smoothie|swig\b|cpi\*|alitas|snow ?cones?|arcoiris|heavenly treats|raising cane'?s?|tim hortons|"
                                           r"aramark|snack|cookie\w*|food|pantry|7-?eleven|vending|vend|canteen|liquor|liqu|wine|spirits|"
                                           r"beer|conc|concessions?|pint|market@work|ioasis|whataburger|arby'?s|dairy queen|ihop|denny'?s|"
                                           r"applebee'?s|steaks?|philly|sonic|hardee'?s|burritos?|tortilleria|tacos|noodles?|tavern|lounge|fried|cafeteria|auntie anne'?s?|braum'?s|"
                                           r"drive-? ?in|pastry|dessert|chili'?\s?s|crab|jalapeno|carreta|cantina|mariscos|dd ?/ ?br|filiberto'?s?|dd br|seven eleven|go ?puff|beverage|mexican\w*|wing\w*|eatery|creamery|ice cream|abc stor\w*|olive garden|little caesars|wingstop|culver'?s|bojangles|cook ?out|sheetz mto)\b"
                                           r"|tst\*|sq \*.*(cafe|coffee|kitchen))", "high", None),

    # 12. gas
    ("gas",          "Gas",                r"\b(shell|chevron|exxon\w*|mobil|arco|valero|circle k|union 76|76 (fuel|gas)|speedway|marathon|sunoco|"
                                           r"wawa|texaco|citgo|bp#?|sinclair|phillips 66|conoco|costco gas|gas station|fuel|kwik trip|"
                                           r"quik ?trip|qt \d+|racetrac|raceway|amoco\S*|pemex|enmarket|parkers|pic n pump|pump|gas|sheetz|"
                                           r"casey'?s|murphy ?(usa|express)|love'?s|pilot|flying j|maverik|buc-?ee'?s|cumberland farms|"
                                           r"holiday station\w*|stripes|thorntons|getgo|royal farms|kwik star|kum ?& ?go|scotchman|united dairy farmers|get ?go|ustop|gasoline|oil|petro\w*|fast track)\b", "low", "debit"),

    # 13. donations before medical ("world VISION")
    ("donations",    "Gifts & Donations",  r"\b(gofundme|donation|donate|charity|red cross|unicef|tithe|salvation army|st jude|nonprofit|"
                                           r"foundation|world vision|ministr\w*)", "high", "debit"),
    ("medical",      "Health & Wellness",  r"\b(dental|dds|dentist|medical|clinic|hospital|kaiser|urgent care|optometr|vision|therapy|"
                                           r"counseling|labcorp|quest diag|physician|pediatric|health|presbyterian|md pa)", "high", "debit"),
    ("gym",          "Health & Wellness",  r"\b(gym|fitness|yoga|pilates)\b", "high", "debit"),
    ("pharmacy",     "Health & Wellness",  r"\b(cvs|walgreens|rite aid|pharmacy|pharm\w*|drugs?)\b", "low", "debit"),

    ("education",    "Education",          r"\b(tuition|university|college|ucsd\b|uc san diego|school|bookstore|chegg|coursera|udemy|pearson|"
                                           r"mcgraw|textbook|student fee|library|liber|preschool)", "high", "debit"),
    ("professional", "Professional Services", r"\b(cpa|accounting|accountant|tax prep|h&r block|hr block|jackson hewitt|turbotax|law office|"
                                              r"attorney|legal|notary|consulting|removal)", "high", "debit"),
    ("laundry",      "Miscellaneous",      r"\b(payrange|laundr\w*|csc service\w*|coin ?op|smoke\w*|vape\w*|cbd|cig\w*|tobacco|always lit)", "low", "debit"),
    ("auto",         "Automotive",         r"\b(autozone|o'?reilly|advance auto|napa auto|jiffy lube|valvoline|firestone|pep boys|discount tire|"
                                           r"les schwab|midas|meineke|car ?wash|laser wash|dmv|vehicle registration|smog|auto repair|"
                                           r"automotive|motors|tires?|parking|toll|tags|tag office|fastrak|e-?zpass|sunpass|auto\b)", "high", "debit"),

    ("rideshare",    "Travel",             r"\b(uber|ubr\*|lyft)", "high", None),
    ("travel",       "Travel",             r"\b(delta air|united air|united\.com|american air|southwest|jetblue|alaska air|spirit air|frontier air|marriott|"
                                           r"hilton|hyatt|holiday inn|airbnb|vrbo|expedia|booking\.com|hotels\.com|priceline|hertz|avis|"
                                           r"enterprise rent|budget rent|turo|amtrak|greyhound|airline|hotels?|motel|suites|inn|transit|waymo|dart go pass|njt|"
                                           r"metrocard|mts|bart|mta|masabi)\b", "high", "debit"),

    ("games_events", "Subscriptions & Entertainment", r"\b(xbox|playstation|nintendo|steam|amc|regal|cinemark|fandango|ticketmaster|stubhub|"
                                                      r"eventbrite|live nation|six flags|disneyland|universal studios|seaworld|dave & buster|"
                                                      r"bowl|arcade|round1|comics|fest|cinema|theatre|theater|arlo|museum|science cent\w*|natural scien\w*|zoo|aquarium|kids paradise|trampoline|play ?place|indoor play|replay|second life|linden lab)", "high", None),
    ("shop_named",   "Shopping",           r"\bpalmstreet", "high", "debit"),
    ("subs_generic", "Subscriptions & Entertainment", r"\b(subscription|membership|premium|recurring|microsoft|msft|rocket money)\b", "low", None),

    ("shopping",     "Shopping",           r"\b(value village|goodwill|thrift|amazon|amzn|target|zara|sephora|ulta|nike|best buy|apple store|ebay|etsy|shein|temu|h&m|old navy|"
                                           r"gap|t ?j ?maxx|dollar ge\w*|dollarama|bath and body|bath & body|variety|marshalls|ross|kohl|macy|nordstrom|home depot|lowe'?s|ikea|dollar ?tree|dollar general|"
                                           r"family dollar|five belo\w*|michaels|wal-?mart|wm supercenter|jcpenney|burlington|closet|outlet|"
                                           r"winners|audiobooks|hotmart|stevenmadde\w*|steve madden|costco|family do\w*|dollartre\w*|petco|petsmart|hibbett|barnes ?noble|wm superc\w*|army & air|tools|appliance|walgreens\.com|cvs\.com|palmstreet|foot ?locker|finish line|champs sports|dick'?s sporting|academy sports)", "high", "debit"),
    ("mcc_grocery",  "Groceries",          r"mcc:? ?5411", "high", "debit"),
    ("mcc_gas",      "Gas",                r"mcc:? ?554[12]", "high", "debit"),
    ("mcc_food",     "Food & Drink",       r"mcc:? ?581[234]", "high", "debit"),
    ("mcc_shop",     "Shopping",           r"mcc:? ?(53[13]\d|539\d|56\d\d|57\d\d|59[4-9]\d)", "high", "debit"),
    ("mcc_digital",  "Subscriptions & Entertainment", r"mcc:? ?(7372|581[5-8])", "high", "debit"),
    ("convenience",  "Food & Drink",       r"\b(mart|market|mini ?mart|mini\d+)\b", "low", "debit"),
    ("paypal",       "Transfers",          r"\bpaypal\b", "low", None),
    ("withdrawal",   "Uncertain",          r"\b(electronic withdrawal|withdrawal)\b", "low", "debit"),
]
_COMPILED = [(rid, cat, re.compile(p, re.I), conf, d) for rid, cat, p, conf, d in PRETAG_RULES]

# A credit that lands on a *spending* rule is money coming back from a merchant: a refund, not income.
SPENDING = {"Food & Drink", "Shopping", "Groceries", "Gas", "Health & Wellness", "Automotive", "Travel", "Bills & Utilities",
            "Education", "Professional Services", "Gifts & Donations", "Subscriptions & Entertainment", "Cash Out (ATM)"}

def pretag(memo, direction=None, amount=None):
    """(category, confidence, rule_id, quoted cue) or (None, None, None, None). First matching rule wins."""
    text = str(memo).lower()
    direction = str(direction).lower().strip() if direction is not None else None
    for rid, cat, rx, conf, need_dir in _COMPILED:
        if need_dir and direction != need_dir:
            continue
        m = rx.search(text)
        if m:
            try: amt = float(amount)
            except (TypeError, ValueError): amt = 1.0
            if direction == "credit" and cat in SPENDING and amt >= 0 and not rid.startswith("gambling"):
                return "Fees & Adjustments", "low" if conf == "low" else "high", rid + "+credit_refund", m.group(0)
            if direction == "credit" and rid in ("ewa_named", "ewa_credit") and amt < 1:
                return "Transfers", "high", "ewa_verify", m.group(0)
            if rid == "ewa_debit" and 0 <= amt < 1:
                return "Transfers", "high", "ewa_verify", m.group(0)
            if rid == "ewa_debit" and re.search(r"dave", m.group(0)) and 0 < amt <= 3:
                return "Subscriptions & Entertainment", "high", "ewa_sub_small", m.group(0)
            if rid == "ewa_debit" and re.search(r"cleo|empower|klover", m.group(0)) and 0 < amt <= 20 and not re.search(r"advance|repay|express|cash|app cas", text):
                return "Subscriptions & Entertainment", "high", "ewa_sub_small", m.group(0)
            return cat, conf, rid, m.group(0)
    return None, None, None, None

