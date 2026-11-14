"""A STAND-IN customer, seeded, with its knobs printed: the weekly mix of its eleven kinds of
document, the twenty it sends for a demo, and what it answers when, and only when, asked."""
from kinds import documents

MIX = {"email": 0.22, "label": 0.18, "letter": 0.12, "table": 0.10, "invoice": 0.09,
       "chat": 0.08, "fax": 0.06, "manifest": 0.05, "pounds": 0.04, "reply": 0.04,
       "us_label": 0.02}  # shares of a week's documents
DEMO = ("email", "label", "letter")  # the kinds the customer thinks of first


def demo():
    return documents(20, {k: 1 for k in DEMO}, "demo")


def week(n=1000, seed="week"):
    return documents(n, MIX, seed)


ANSWERS = {  # question: (what the customer says, kinds it reveals, requirement it reveals)
    "What documents do you receive?": ("E-mails, labels and letters, mostly.", DEMO, None),
    "Do any arrive scanned or by fax?":
        ("Warehouse tables are scanned; two depots fax.", ("table", "fax"), None),
    "Do partners send invoices or chat messages?":
        ("Invoices, and the drivers use chat.", ("invoice", "chat"), None),
    "Can one document hold several shipments?":
        ("Depot manifests, a line each.", ("manifest",), "every shipment of a manifest"),
    "Does anyone use other units or date orders?":
        ("The US office: pounds, month first.", ("pounds", "us_label"), "weights in kg"),
    "Do people reply on old threads?": ("All the time.", ("reply",), None),
    "What does a wrong record cost you?":
        ("A wrong weight is a re-bill; the rest a phone call.", (),
         "weight right on 0.99 of documents"),
    "Who checks the records, and how many?":
        ("Two clerks; they can check one in ten.", (), "0.90 of documents need no fix"),
}


def ask(question):
    """The customer's answer, or a shrug: it volunteers nothing it is not asked."""
    return ANSWERS.get(question, ("Not that I know of.", (), None))
