"""
BPCL Fraud Detection Data Generator

This script generates 1 million synthetic transactions modeling customer behavior 
across the BPCL network. It outputs 6 distinct master and transactional CSV files 
(Sales, Recharges, Petromiles, etc.) and explicitly injects known fraud typologies 
(e.g., Velocity Abuse, Account Takeovers, Registration Rings) into the data for 
evaluating and training the Fraud Rule Engine.
"""
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random
import uuid
import os

# Configuration
TOTAL_RECORDS = 1_000_000
NUM_CUSTOMERS = 50_000
NUM_ROS = 1_000
START_DATE = datetime(2023, 1, 1)
END_DATE = datetime(2023, 6, 30)
FRAUD_RATIO = 0.02  # Approximately 2% of the transactions will be anomalous

# -------------------------------------------------------------------------
# Utility Generators
# -------------------------------------------------------------------------
def random_dates(start, end, n):
    start_u = int(start.timestamp())
    end_u = int(end.timestamp())
    return pd.to_datetime(np.random.randint(start_u, end_u, n), unit='s')

def generate_ip():
    return f"{random.randint(1,255)}.{random.randint(0,255)}.{random.randint(0,255)}.{random.randint(1,255)}"

def generate_device_id():
    return str(uuid.uuid4())[:18]

# -------------------------------------------------------------------------
# 1. Generate Master Data
# -------------------------------------------------------------------------
print("Generating Master Data...")
np.random.seed(42)

# Customer Master
customer_ids = [f"CUST{str(i).zfill(6)}" for i in range(1, NUM_CUSTOMERS + 1)]
customer_dates = random_dates(START_DATE - timedelta(days=365*2), END_DATE, NUM_CUSTOMERS)
customer_devices = [generate_device_id() for _ in range(NUM_CUSTOMERS)]

df_customers = pd.DataFrame({
    'customer_id': customer_ids,
    'enrollment_date': customer_dates,
    'FA_account_number': [f"FA{str(i).zfill(8)}" for i in range(1, NUM_CUSTOMERS + 1)],
    'registered_pin_code': np.random.randint(100000, 999999, size=NUM_CUSTOMERS),
    'device_id_primary': customer_devices
})

# RO Master
ro_codes = [f"RO{str(i).zfill(4)}" for i in range(1, NUM_ROS + 1)]
df_ros = pd.DataFrame({
    'RO_code': ro_codes,
    'pin_code': np.random.randint(100000, 999999, size=NUM_ROS),
    'latitude': np.random.uniform(8.4, 37.6, NUM_ROS),   # India approx latitudes
    'longitude': np.random.uniform(68.7, 97.2, NUM_ROS), # India approx longitudes
    'city': np.random.choice(["Mumbai", "Delhi", "Bengaluru", "Hyderabad", "Chennai"], NUM_ROS)
})

# -------------------------------------------------------------------------
# 2. Generate Normal Transactions
# -------------------------------------------------------------------------
print("Generating Normal Transactions...")
num_normal = int(TOTAL_RECORDS * (1 - FRAUD_RATIO))

normal_cust_choices = np.random.choice(customer_ids, num_normal)
normal_ro_choices = np.random.choice(ro_codes, num_normal)
normal_dates = random_dates(START_DATE, END_DATE, num_normal)
normal_amounts = np.round(np.random.exponential(scale=1500, size=num_normal) + 100, 2)
normal_types = np.random.choice(["Sale", "Recharge"], num_normal, p=[0.7, 0.3])
normal_ips = [generate_ip() for _ in range(num_normal // 100)] * 100 # Rough reuse
np.random.shuffle(normal_ips)

# For performance, we pre-assign arrays
df_tx = pd.DataFrame({
    'transaction_id': [f"TX{str(i).zfill(8)}" for i in range(1, num_normal + 1)],
    'customer_id': normal_cust_choices,
    'RO_code': normal_ro_choices,
    'timestamp': normal_dates,
    'transaction_type': normal_types,
    'amount': normal_amounts,
    'ip_address': normal_ips,
    'is_fraud': 0,
    'fraud_scenario': 'None'
})

# Add base fields for specific types
df_tx['fuel_type'] = np.where(df_tx['transaction_type'] == 'Sale', np.random.choice(['Petrol', 'Diesel'], num_normal), None)
df_tx['pump_number'] = np.where(df_tx['transaction_type'] == 'Sale', np.random.randint(1, 10, num_normal), 0)
df_tx['payment_method'] = np.where(df_tx['transaction_type'] == 'Recharge', np.random.choice(['UPI', 'CC', 'NetBanking'], num_normal), None)

# Map primary device ID
cust_device_map = dict(zip(df_customers['customer_id'], df_customers['device_id_primary']))
df_tx['device_id'] = df_tx['customer_id'].map(cust_device_map)

# -------------------------------------------------------------------------
# 3. Inject Fraud Scenarios
# -------------------------------------------------------------------------
print("Injecting Fraud Scenarios...")
fraud_records = []
tx_counter = num_normal + 1

def add_fraud(records_list):
    global tx_counter
    for r in records_list:
        r['transaction_id'] = f"TX{str(tx_counter).zfill(8)}"
        r['is_fraud'] = 1
        tx_counter += 1
    fraud_records.extend(records_list)

# Scenario A: Velocity / High Volume Fraud (100 customers doing 20 txns in 1 hour)
vol_customers = np.random.choice(customer_ids, 100, replace=False)
for cust in vol_customers:
    ro = np.random.choice(ro_codes)
    base_time = pd.to_datetime(np.random.randint(START_DATE.timestamp(), END_DATE.timestamp()), unit='s')
    device = cust_device_map[cust]
    ip = generate_ip()
    records = []
    for _ in range(20):
        base_time += timedelta(minutes=random.randint(1, 3))
        records.append({
            'customer_id': cust, 'RO_code': ro, 'timestamp': base_time, 'transaction_type': 'Sale',
            'amount': round(random.uniform(5000, 10000), 2), 'ip_address': ip, 'device_id': device,
            'fuel_type': 'Diesel', 'pump_number': 3, 'payment_method': np.nan, 'fraud_scenario': 'Velocity'
        })
    add_fraud(records)

# Scenario B: Account Takeover (500 customers getting logged into from 5 different IPs/Devices in a day)
ato_customers = np.random.choice(customer_ids, 500, replace=False)
for cust in ato_customers:
    base_time = pd.to_datetime(np.random.randint(START_DATE.timestamp(), END_DATE.timestamp()), unit='s')
    records = []
    for _ in range(5):
        base_time += timedelta(hours=random.randint(1, 4))
        records.append({
            'customer_id': cust, 'RO_code': np.random.choice(ro_codes), 'timestamp': base_time,
            'transaction_type': 'Recharge', 'amount': round(random.uniform(100, 500), 2), 
            'ip_address': generate_ip(), 'device_id': generate_device_id(), # Fresh IP/Device
            'fuel_type': np.nan, 'pump_number': np.nan, 'payment_method': 'UPI', 'fraud_scenario': 'Account Takeover'
        })
    add_fraud(records)

# Scenario C: Registration / Synthetic Identity Ring (50 IPs sharing 20 accounts each)
# Creating new customers just for this to be clean
for _ in range(50):
    shared_ip = generate_ip()
    shared_device = generate_device_id()
    ring_customers = [f"FRD{str(uuid.uuid4())[:8].upper()}" for _ in range(20)]
    ro = np.random.choice(ro_codes)
    base_time = pd.to_datetime(np.random.randint(START_DATE.timestamp(), END_DATE.timestamp()), unit='s')
    
    records = []
    for cust in ring_customers:
        base_time += timedelta(minutes=random.randint(5, 15))
        records.append({
            'customer_id': cust, 'RO_code': ro, 'timestamp': base_time,
            'transaction_type': 'Recharge', 'amount': round(random.uniform(5000, 10000), 2),
            'ip_address': shared_ip, 'device_id': shared_device,
            'fuel_type': np.nan, 'pump_number': np.nan, 'payment_method': 'CC', 'fraud_scenario': 'Registration Ring'
        })
    add_fraud(records)
    
# Scenario D: Promo Abuse Structure (100 customers doing 10 txns right below 2000 INR limit)
promo_customers = np.random.choice(customer_ids, 100, replace=False)
for cust in promo_customers:
    ro = np.random.choice(ro_codes)
    base_time = pd.to_datetime(np.random.randint(START_DATE.timestamp(), END_DATE.timestamp()), unit='s')
    device = cust_device_map[cust]
    ip = generate_ip()
    records = []
    for _ in range(10):
        base_time += timedelta(hours=random.randint(1, 2))
        records.append({
            'customer_id': cust, 'RO_code': ro, 'timestamp': base_time,
            'transaction_type': 'Recharge', 'amount': 1999.00,  # Below imaginary 2000 promo trigger
            'ip_address': ip, 'device_id': device,
            'fuel_type': np.nan, 'pump_number': np.nan, 'payment_method': 'UPI', 'fraud_scenario': 'Promo Limits'
        })
    add_fraud(records)
    
# Scenario E: Merchant Collusion / Fake Refuelling (20 ROs doing 50 rapid txns on same pump)
collusion_ros = np.random.choice(ro_codes, 20, replace=False)
for ro in collusion_ros:
    pump = random.randint(1, 4)
    base_time = pd.to_datetime(np.random.randint(START_DATE.timestamp(), END_DATE.timestamp()), unit='s')
    records = []
    for _ in range(50):
        base_time += timedelta(seconds=random.randint(5, 15)) # Physically impossible speeds
        records.append({
            'customer_id': np.random.choice(customer_ids), 'RO_code': ro, 'timestamp': base_time,
            'transaction_type': 'Sale', 'amount': round(random.uniform(500, 1500), 2),
            'ip_address': generate_ip(), 'device_id': generate_device_id(),
            'fuel_type': 'Petrol', 'pump_number': pump, 'payment_method': np.nan, 'fraud_scenario': 'Merchant Collusion'
        })
    add_fraud(records)


df_fraud = pd.DataFrame(fraud_records)
df_final_tx = pd.concat([df_tx, df_fraud], ignore_index=True)

# Sort all by time
print("Sorting and formatting...")
df_final_tx = df_final_tx.sort_values(by='timestamp').reset_index(drop=True)

# -------------------------------------------------------------------------
# 4. Generate Petromiles Data
# -------------------------------------------------------------------------
print("Generating Petromiles Data...")
# Accrual: Assume 60% of Sales transactions result in Petromiles accrual (1 mile per 10 INR)
sales_tx = df_final_tx[df_final_tx['transaction_type'] == 'Sale'].copy()
accrual_mask = np.random.rand(len(sales_tx)) < 0.6
df_accruals = sales_tx[accrual_mask].copy()

df_accruals['miles_earned'] = (df_accruals['amount'] / 10).astype(int)
df_accruals['transaction_ref'] = df_accruals['transaction_id']
df_accruals['accrual_type'] = 'Standard'

# Give fraud transactions higher baseline accruals for the model to see
fraud_accrual_mask = df_accruals['is_fraud'] == 1
df_accruals.loc[fraud_accrual_mask, 'accrual_type'] = 'Promo'
df_accruals.loc[fraud_accrual_mask, 'miles_earned'] *= 2

df_pm_accruals = df_accruals[['customer_id', 'miles_earned', 'transaction_ref', 'timestamp', 'RO_code', 'accrual_type']].copy()

# Redemption: Simple random redemptions based on active customers
num_redemptions = int(TOTAL_RECORDS * 0.05) # 5% volume relative to total tx
redemption_customers = np.random.choice(customer_ids, num_redemptions)
redemption_amounts = np.random.choice([100, 200, 500, 1000], num_redemptions, p=[0.5, 0.3, 0.15, 0.05])

df_pm_redemptions = pd.DataFrame({
    'customer_id': redemption_customers,
    'miles_redeemed': redemption_amounts,
    'redemption_type': np.random.choice(['Fuel', 'Voucher', 'Partner'], num_redemptions, p=[0.7, 0.2, 0.1]),
    'timestamp': random_dates(START_DATE, END_DATE, num_redemptions),
    'RO_code': np.random.choice(ro_codes, num_redemptions),
    'voucher_code': [str(uuid.uuid4())[:8].upper() for _ in range(num_redemptions)]
})

# Sort PM tables by time
df_pm_accruals = df_pm_accruals.sort_values(by='timestamp').reset_index(drop=True)
df_pm_redemptions = df_pm_redemptions.sort_values(by='timestamp').reset_index(drop=True)

# -------------------------------------------------------------------------
# 5. Export the Data
# -------------------------------------------------------------------------
print(f"Total Transactions Generated: {len(df_final_tx)}")
print("Writing to CSVs in the current directory...")

output_dir = "/Users/apple/Desktop/Fraud Detection/Synthetic_Data"
os.makedirs(output_dir, exist_ok=True)

df_customers.to_csv(os.path.join(output_dir, "Customer_Master.csv"), index=False)
df_ros.to_csv(os.path.join(output_dir, "RO_Master.csv"), index=False)

df_sale_tx = df_final_tx[df_final_tx['transaction_type'] == 'Sale'].copy()
df_recharge_tx = df_final_tx[df_final_tx['transaction_type'] == 'Recharge'].copy()

# Drop irrelevant columns for each type if desired, or keep them with NA
df_sale_tx.to_csv(os.path.join(output_dir, "Sale_Transactions.csv"), index=False)
df_recharge_tx.to_csv(os.path.join(output_dir, "Recharge_Transactions.csv"), index=False)

df_pm_accruals.to_csv(os.path.join(output_dir, "Petromiles_Accrual.csv"), index=False)
df_pm_redemptions.to_csv(os.path.join(output_dir, "Petromiles_Redemption.csv"), index=False)

print("Done! Data generated successfully.")
