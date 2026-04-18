import pandas as pd
import numpy as np
import random
from datetime import datetime, timedelta

random.seed(42)
np.random.seed(42)

NUM_USERS        = 300
NUM_TRANSACTIONS = 8000
FRAUD_RING_COUNT = 6
START_TIME       = datetime(2024, 1, 1)

CITIES = ["Delhi", "Mumbai", "Bangalore", "Hyderabad", "Pune",
          "Chennai", "Kolkata", "Bhopal", "Jaipur", "Ahmedabad"]
DEVICES = ["mobile", "web", "pos"]
UPI_APPS = ["GPay", "PhonePe", "Paytm", "BHIM", "AmazonPay"]
MERCHANT_CATS = ["food", "grocery", "fuel", "recharge", "rent",
                 "shopping", "transfer", "medical", "travel", "unknown"]

users = [f"U{str(i).zfill(4)}" for i in range(NUM_USERS)]

def random_time(base, window_minutes=43200):
    return base + timedelta(minutes=random.randint(0, window_minutes))

def normal_transaction(txn_id, t):
    sender   = random.choice(users)
    receiver = random.choice([u for u in users if u != sender])
    return {
        "txn_id":       f"T{str(txn_id).zfill(6)}",
        "sender":       sender,
        "receiver":     receiver,
        "amount":       round(random.lognormvariate(7.5, 1.2)),
        "timestamp":    random_time(START_TIME),
        "city":         random.choice(CITIES),
        "device":       random.choice(DEVICES),
        "upi_app":      random.choice(UPI_APPS),
        "merchant_cat": random.choice(MERCHANT_CATS),
        "is_fraud":     0,
        "fraud_type":   "none",
    }

def make_money_mule_ring(txn_id_start, ring_id):
    ring_users  = [f"RING{ring_id}_U{i}" for i in range(random.randint(4, 7))]
    base_amount = random.randint(50000, 200000)
    base_time   = random_time(START_TIME, 43200)
    records     = []
    for i, sender in enumerate(ring_users):
        receiver = ring_users[(i + 1) % len(ring_users)]
        records.append({
            "txn_id":       f"T{str(txn_id_start + i).zfill(6)}",
            "sender":       sender,
            "receiver":     receiver,
            "amount":       round(base_amount * (0.95 ** i)),
            "timestamp":    base_time + timedelta(minutes=random.randint(5, 30) * i),
            "city":         random.choice(CITIES),
            "device":       random.choice(DEVICES),
            "upi_app":      random.choice(UPI_APPS),
            "merchant_cat": "transfer",
            "is_fraud":     1,
            "fraud_type":   "money_mule_ring",
        })
    return records

def make_fanout_fraud(txn_id_start, ring_id):
    source     = f"FANOUT{ring_id}_SRC"
    num_mules  = random.randint(8, 15)
    mules      = [f"FANOUT{ring_id}_M{i}" for i in range(num_mules)]
    base_time  = random_time(START_TIME, 43200)
    records    = []
    for i, mule in enumerate(mules):
        records.append({
            "txn_id":       f"T{str(txn_id_start + i).zfill(6)}",
            "sender":       source,
            "receiver":     mule,
            "amount":       random.randint(5000, 20000),
            "timestamp":    base_time + timedelta(minutes=i * 2),
            "city":         "Unknown",
            "device":       "mobile",
            "upi_app":      random.choice(UPI_APPS),
            "merchant_cat": "transfer",
            "is_fraud":     1,
            "fraud_type":   "fanout_fraud",
        })
    return records

def make_velocity_fraud(txn_id_start, ring_id):
    victim  = f"VELOC{ring_id}_V"
    targets = [random.choice(users) for _ in range(random.randint(5, 10))]
    base_time = random_time(START_TIME, 43200)
    records = []
    for i, target in enumerate(targets):
        records.append({
            "txn_id":       f"T{str(txn_id_start + i).zfill(6)}",
            "sender":       victim,
            "receiver":     target,
            "amount":       random.randint(30000, 100000),
            "timestamp":    base_time + timedelta(seconds=random.randint(10, 90) * i),
            "city":         random.choice(CITIES),
            "device":       random.choice(DEVICES),
            "upi_app":      random.choice(UPI_APPS),
            "merchant_cat": "transfer",
            "is_fraud":     1,
            "fraud_type":   "velocity_fraud",
        })
    return records

all_records = []
txn_counter = 0

for i in range(NUM_TRANSACTIONS):
    all_records.append(normal_transaction(txn_counter, START_TIME))
    txn_counter += 1

for ring_id in range(FRAUD_RING_COUNT):
    choice = ring_id % 3
    if choice == 0:
        records = make_money_mule_ring(txn_counter, ring_id)
    elif choice == 1:
        records = make_fanout_fraud(txn_counter, ring_id)
    else:
        records = make_velocity_fraud(txn_counter, ring_id)
    all_records.extend(records)
    txn_counter += len(records)

df = pd.DataFrame(all_records)
df = df.sample(frac=1, random_state=42).reset_index(drop=True)
df.to_csv("transactions.csv", index=False)

fraud_count = df["is_fraud"].sum()
print(f"Dataset created: {len(df)} transactions, {fraud_count} fraud ({100*fraud_count/len(df):.1f}%)")
print(f"Fraud types: {df[df.is_fraud==1]['fraud_type'].value_counts().to_dict()}")