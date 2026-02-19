from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse
import pandas as pd
import networkx as nx
from datetime import datetime, timedelta
import time
import uuid
import json

app = FastAPI(title="Money Muling Detection Engine")

# -------------------------------
# Utility Functions
# -------------------------------

def parse_timestamp(ts):
    return datetime.strptime(ts, "%Y-%m-%d %H:%M:%S")


def build_graph(df):
    G = nx.DiGraph()
    for _, row in df.iterrows():
        G.add_edge(
            row["sender_id"],
            row["receiver_id"],
            amount=row["amount"],
            timestamp=parse_timestamp(row["timestamp"]),
        )
    return G


# -------------------------------
# Cycle Detection (Length 3–5)
# -------------------------------

def detect_cycles(G):
    cycles = []
    for cycle in nx.simple_cycles(G):
        if 3 <= len(cycle) <= 5:
            cycles.append(cycle)
    return cycles


# -------------------------------
# Smurfing Detection
# -------------------------------

def detect_smurfing(df):
    suspicious_accounts = {}

    df["timestamp"] = df["timestamp"].apply(parse_timestamp)

    for account in set(df["sender_id"]).union(set(df["receiver_id"])):

        # Fan-in
        incoming = df[df["receiver_id"] == account]
        if len(incoming) >= 10:
            time_diff = incoming["timestamp"].max() - incoming["timestamp"].min()
            if time_diff <= timedelta(hours=72):
                suspicious_accounts.setdefault(account, []).append("fan_in")

        # Fan-out
        outgoing = df[df["sender_id"] == account]
        if len(outgoing) >= 10:
            time_diff = outgoing["timestamp"].max() - outgoing["timestamp"].min()
            if time_diff <= timedelta(hours=72):
                suspicious_accounts.setdefault(account, []).append("fan_out")

    return suspicious_accounts


# -------------------------------
# Shell Layer Detection
# -------------------------------

def detect_shell_networks(G):
    shell_accounts = set()

    for path in nx.all_simple_paths(G, source=None, target=None, cutoff=4):
        if len(path) >= 4:
            intermediates = path[1:-1]
            for node in intermediates:
                if G.degree(node) <= 3:
                    shell_accounts.add(node)

    return list(shell_accounts)


# -------------------------------
# Suspicion Score Calculation
# -------------------------------

def calculate_scores(cycles, smurfing, shell_accounts):
    scores = {}
    ring_map = {}
    fraud_rings = []

    ring_counter = 1

    # Cycle Rings
    for cycle in cycles:
        ring_id = f"RING_{str(ring_counter).zfill(3)}"
        ring_counter += 1

        for acc in cycle:
            scores.setdefault(acc, {"score": 0, "patterns": [], "ring_id": ring_id})
            scores[acc]["score"] += 40
            scores[acc]["patterns"].append(f"cycle_length_{len(cycle)}")
            scores[acc]["ring_id"] = ring_id

        fraud_rings.append({
            "ring_id": ring_id,
            "member_accounts": cycle,
            "pattern_type": "cycle",
            "risk_score": min(100, 40 + len(cycle)*10)
        })

    # Smurfing
    for acc, patterns in smurfing.items():
        scores.setdefault(acc, {"score": 0, "patterns": [], "ring_id": None})
        for p in patterns:
            scores[acc]["score"] += 25
            scores[acc]["patterns"].append(p)

    # Shell
    for acc in shell_accounts:
        scores.setdefault(acc, {"score": 0, "patterns": [], "ring_id": None})
        scores[acc]["score"] += 30
        scores[acc]["patterns"].append("layered_shell")

    # Normalize
    for acc in scores:
        scores[acc]["score"] = float(min(100, scores[acc]["score"]))

    return scores, fraud_rings


# -------------------------------
# Main Detection Endpoint
# -------------------------------

@app.post("/detect")
async def detect_money_muling(file: UploadFile = File(...)):

    start_time = time.time()

    df = pd.read_csv(file.file)

    required_columns = [
        "transaction_id",
        "sender_id",
        "receiver_id",
        "amount",
        "timestamp",
    ]

    if list(df.columns) != required_columns:
        return JSONResponse(
            status_code=400,
            content={"error": "CSV format does not match required specification"},
        )

    G = build_graph(df)

    cycles = detect_cycles(G)
    smurfing = detect_smurfing(df)
    shell_accounts = detect_shell_networks(G)

    scores, fraud_rings = calculate_scores(cycles, smurfing, shell_accounts)

    suspicious_accounts = []

    for acc, data in scores.items():
        suspicious_accounts.append({
            "account_id": acc,
            "suspicion_score": round(data["score"], 2),
            "detected_patterns": list(set(data["patterns"])),
            "ring_id": data["ring_id"]
        })

    suspicious_accounts = sorted(
        suspicious_accounts,
        key=lambda x: x["suspicion_score"],
        reverse=True
    )

    end_time = time.time()

    result = {
        "suspicious_accounts": suspicious_accounts,
        "fraud_rings": fraud_rings,
        "summary": {
            "total_accounts_analyzed": len(G.nodes()),
            "suspicious_accounts_flagged": len(suspicious_accounts),
            "fraud_rings_detected": len(fraud_rings),
            "processing_time_seconds": round(end_time - start_time, 2),
        },
    }

    return result
