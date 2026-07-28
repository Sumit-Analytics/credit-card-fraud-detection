"""
test_client.py — quick sanity check against a running instance of app.py.

Usage:
    python test_client.py [base_url]   # base_url defaults to http://127.0.0.1:8000
"""
import sys

import requests

BASE_URL = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"

SAMPLE_TRANSACTION = {
    "Time": 406.0, "V1": -2.3122, "V2": 1.9519, "V3": -1.6098, "V4": 3.9979,
    "V5": -0.5222, "V6": -1.4265, "V7": -2.5373, "V8": 1.3916, "V9": -2.7700,
    "V10": -2.7722, "V11": 3.2020, "V12": -2.8999, "V13": -0.5952, "V14": -4.2892,
    "V15": 0.3897, "V16": -1.1407, "V17": -2.8300, "V18": -0.0168, "V19": 0.4169,
    "V20": 0.1269, "V21": 0.5178, "V22": -0.0350, "V23": -0.4652, "V24": 0.3202,
    "V25": 0.0445, "V26": 0.1780, "V27": 0.2611, "V28": -0.1433, "Amount": 0.0
}

if __name__ == "__main__":
    print("GET /health")
    r = requests.get(f"{BASE_URL}/health")
    print(r.status_code, r.json())

    print("\nPOST /predict (known historical fraud example)")
    r = requests.post(f"{BASE_URL}/predict", json=SAMPLE_TRANSACTION)
    print(r.status_code, r.json())

    print("\nPOST /predict/batch")
    r = requests.post(f"{BASE_URL}/predict/batch", json={"transactions": [SAMPLE_TRANSACTION, SAMPLE_TRANSACTION]})
    print(r.status_code, r.json())
