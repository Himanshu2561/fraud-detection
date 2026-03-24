"""
BPCL Fraud Detection Real-Time Simulator

This script acts as a live transaction broadcaster (mock POS system) for testing
the BPCL Fraud Rule Engine. It reads the historical transaction CSVs—combining
Sales, Recharges, and Petromiles events—sorts them chronologically, and streams
them via HTTP POST requests to the fraud engine's ingestion API to simulate real-time
production load and evaluate anomaly detection latency.
"""

import pandas as pd
import numpy as np
import time
import json
import requests
import argparse
import sys
import os

# Configuration defaults
DEFAULT_DATA_DIR = "/Users/apple/Desktop/Fraud Detection/Synthetic_Data"
WEBHOOK_URL = "http://localhost:5000/api/v1/ingest"  # Fraud engine


def parse_args():
    parser = argparse.ArgumentParser(
        description="Simulate real-time streaming of BPCL transaction data."
    )
    parser.add_argument(
        "--speed",
        type=float,
        default=1.0,
        help="Playback speed multiplier (e.g., 2.0 is 2x faster).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=1000,
        help="Number of records to simulate before stopping.",
    )
    parser.add_argument(
        "--url",
        type=str,
        default=WEBHOOK_URL,
        help="Webhook URL to POST transactions to.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Only print to console, do not send HTTP requests.",
    )
    return parser.parse_args()


def load_and_merge_data(data_dir):
    print("Loading Sales, Recharges, and Petromiles data...")
    try:
        df_sale = pd.read_csv(os.path.join(data_dir, "Sale_Transactions.csv"))
        df_rec = pd.read_csv(os.path.join(data_dir, "Recharge_Transactions.csv"))
        df_pm_acc = pd.read_csv(os.path.join(data_dir, "Petromiles_Accrual.csv"))
        df_pm_red = pd.read_csv(os.path.join(data_dir, "Petromiles_Redemption.csv"))

        # Add a helper column so we know which table the event came from
        df_sale["stream_event_type"] = "Sale"
        df_rec["stream_event_type"] = "Recharge"
        df_pm_acc["stream_event_type"] = "Petromiles_Accrual"
        df_pm_red["stream_event_type"] = "Petromiles_Redemption"
    except Exception as e:
        print(f"Error loading CSV files: {e}")
        print("Make sure you have run generate_synthetic_data.py first.")
        sys.exit(1)

    print("Merging and sorting all 4 transactional tables by timestamp...")
    df_combined = pd.concat([df_sale, df_rec, df_pm_acc, df_pm_red], ignore_index=True)
    df_combined["timestamp"] = pd.to_datetime(df_combined["timestamp"])
    df_combined = df_combined.sort_values(by="timestamp").reset_index(drop=True)

    # Optional: Fill NaN with None for cleaner JSON
    df_combined = df_combined.replace({np.nan: None})
    return df_combined


def stream_data(df, args):
    print(
        f"\nStarting simulation. Broadcasting {args.limit} records at {args.speed}x speed."
    )
    print(
        f"Target URL: {args.url}\n {'(DRY RUN MODE - Console output only)' if args.dry_run else ''}"
    )
    print("-" * 60)

    # Convert to list of dicts for easy streaming
    records = df.head(args.limit).to_dict(orient="records")

    if len(records) == 0:
        print("No records found to simulate.")
        return

    # To calculate sleep times, keep track of previous timestamp
    prev_time = records[0]["timestamp"]

    # Session for connection pooling if sending requests
    session = requests.Session()

    success_count = 0
    fail_count = 0

    try:
        for idx, row in enumerate(records):
            current_time = row["timestamp"]

            # Calculate time difference in seconds
            time_diff = (current_time - prev_time).total_seconds()

            # Apply speed multiplier and floor at 0
            sleep_time = max(0, time_diff / args.speed)

            if sleep_time > 0 and idx > 0:
                time.sleep(sleep_time)

            # Convert row back to clean dict, converting Timestamp to string
            row["timestamp"] = current_time.strftime("%Y-%m-%dT%H:%M:%SZ")
            payload = {
                k: v for k, v in row.items() if v is not None
            }  # Strip None values

            if args.dry_run:
                # Make console output aesthetic
                txn_type = payload.get("stream_event_type", "Unknown").upper()
                amt = payload.get(
                    "amount",
                    payload.get("miles_earned", payload.get("miles_redeemed", 0)),
                )
                is_fraud = (
                    "🚨 [FRAUD]" if payload.get("is_fraud") == 1 else "✅ [NORMAL]"
                )
                print(
                    f"[{payload['timestamp']}] {is_fraud} {txn_type} - {amt} - Customer: {payload.get('customer_id')}"
                )
            else:
                try:
                    response = session.post(args.url, json=payload, timeout=2)
                    if response.status_code in [200, 201, 202]:
                        success_count += 1
                        print(
                            f"-> Sent TXN: {payload.get('transaction_id')} | Status: {response.status_code}"
                        )
                    else:
                        fail_count += 1
                        print(
                            f"-> Failed TXN: {payload.get('transaction_id')} | Status: {response.status_code} | {response.text}"
                        )
                except requests.exceptions.RequestException as e:
                    fail_count += 1
                    print(
                        f"-> Connection Error on TXN: {payload.get('transaction_id')} - {e}"
                    )

            prev_time = current_time

    except KeyboardInterrupt:
        print("\nSimulation aborted by user.")

    print("\n" + "=" * 60)
    print("Simulation Complete.")
    if not args.dry_run:
        print(f"Successful Requests: {success_count}")
        print(f"Failed Requests: {fail_count}")


if __name__ == "__main__":
    args = parse_args()
    df = load_and_merge_data(DEFAULT_DATA_DIR)
    stream_data(df, args)
