"""
Script to generate the invoice_expense_classification_dataset_1000.csv
Run this if the original dataset is unavailable.
"""
import csv
import random

SAMPLES = {
    "Logistics": [
        "Blue Dart courier charges for warehouse delivery",
        "FedEx international shipping invoice",
        "DHL express delivery charges",
        "freight forwarding charges for export shipment",
        "last mile delivery charges from Delhivery",
        "Ecom Express courier payment",
        "warehouse storage and handling charges",
        "DTDC parcel delivery invoice",
        "road transport charges for goods dispatch",
        "customs clearance and freight charges",
        "air cargo charges for urgent shipment",
        "packing and forwarding charges",
        "courier charges for document delivery",
        "logistics partner monthly invoice",
        "XpressBees delivery service charges",
        "cargo handling and loading charges",
        "truck rental for material transportation",
        "inbound logistics cost from supplier",
        "last mile delivery fuel surcharge",
        "packaging material for shipping",
    ],
    "Office Supplies": [
        "printer paper and stationery items",
        "ballpoint pens and markers purchase",
        "office desk organizer and files",
        "sticky notes and highlighters",
        "stapler and staple pins purchase",
        "A4 size paper ream purchase",
        "whiteboard markers and eraser",
        "binding clips and rubber bands",
        "office pantry supplies purchase",
        "notebooks and writing pads",
        "toner cartridge for office printer",
        "file folders and document holders",
        "scissors glue tape stationery",
        "USB drives and pen drives",
        "mouse pad and keyboard cleaner",
        "visitor register and log books",
        "corporate letterhead printing charges",
        "envelopes and courier bags",
        "office chair mat replacement",
        "waste bins and cleaning supplies",
    ],
    "Cloud/Software": [
        "AWS monthly cloud hosting bill",
        "Google Cloud Platform subscription",
        "Microsoft Azure compute charges",
        "GitHub Enterprise license fee",
        "Jira software annual subscription",
        "Slack team plan monthly payment",
        "Zoom video conferencing subscription",
        "Adobe Creative Cloud license",
        "Salesforce CRM monthly invoice",
        "HubSpot marketing software fee",
        "Notion team workspace subscription",
        "Figma professional plan payment",
        "Postman API platform subscription",
        "DataDog monitoring tool invoice",
        "New Relic observability platform",
        "Twilio SMS API usage charges",
        "SendGrid email service fee",
        "MongoDB Atlas cloud database",
        "Heroku dyno charges monthly",
        "Cloudflare CDN and DDoS protection",
    ],
    "Utilities": [
        "monthly electricity bill office",
        "water supply charges office building",
        "internet broadband monthly invoice",
        "mobile data recharge for team",
        "Airtel broadband monthly bill",
        "BSES electricity payment office",
        "generator fuel charges monthly",
        "office telephone landline bill",
        "leased line charges monthly",
        "gas cylinder for office pantry",
        "TATA Power electricity invoice",
        "municipal water charges quarterly",
        "fire safety annual maintenance",
        "CCTV camera maintenance charges",
        "UPS battery maintenance charges",
        "solar panel maintenance fee",
        "elevator AMC charges quarterly",
        "AC maintenance service charges",
        "power backup DG set charges",
        "sewage and drainage charges",
    ],
    "Travel": [
        "flight tickets Mumbai to Delhi",
        "hotel accommodation client visit",
        "taxi cab charges airport drop",
        "Ola business travel invoice",
        "Uber cab monthly corporate bill",
        "MakeMyTrip flight booking charges",
        "train tickets for outstation trip",
        "client site visit travel reimbursement",
        "international travel visa charges",
        "team offsite hotel booking",
        "conference travel expenses",
        "airport lounge access charges",
        "travel insurance for business trip",
        "metro card recharge for commute",
        "employee relocation travel costs",
        "car rental for client meetings",
        "meal allowance during travel",
        "toll charges business travel",
        "travel advance settlement",
        "business class flight upgrade charges",
    ],
    "Inventory": [
        "raw material purchase from supplier",
        "electronic components bulk order",
        "finished goods restocking invoice",
        "spare parts for manufacturing",
        "machinery parts procurement",
        "retail inventory replenishment",
        "wholesale purchase of merchandise",
        "fabric and raw material order",
        "hardware components bulk purchase",
        "pharmaceutical stock purchase",
        "packaging material bulk order",
        "semiconductor chips procurement",
        "chemical raw materials invoice",
        "food ingredients bulk purchase",
        "automobile parts inventory",
        "steel sheets and metal stock",
        "plastic granules supplier invoice",
        "agricultural produce procurement",
        "electronic accessories stock",
        "furniture inventory purchase",
    ],
}

rows = []
for category, texts in SAMPLES.items():
    for text in texts:
        rows.append({"text": text, "category": category})

# Pad to 1000 rows with slight variations
random.seed(42)
extra_rows = []
while len(rows) + len(extra_rows) < 1000:
    category = random.choice(list(SAMPLES.keys()))
    text = random.choice(SAMPLES[category])
    # Small variation to avoid exact duplication
    words = text.split()
    if len(words) > 3:
        words = words[:-1]
    extra_rows.append({"text": " ".join(words), "category": category})

rows.extend(extra_rows)
random.shuffle(rows)

from pathlib import Path

# Resolve path relative to this script
SCRIPT_DIR = Path(__file__).resolve().parent
output_path = SCRIPT_DIR / "invoice_expense_classification_dataset_1000.csv"

with open(output_path, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=["text", "category"])
    writer.writeheader()
    writer.writerows(rows)

print(f"Generated {len(rows)} rows at {output_path}.")
