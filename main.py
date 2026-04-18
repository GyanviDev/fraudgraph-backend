"""
main.py — FraudGraph FastAPI Backend

Endpoints:
  GET  /                      — health check
  GET  /transactions          — paginated transaction list
  GET  /graph/stats           — overall graph statistics
  GET  /fraud/rings           — detected fraud rings with members
  GET  /fraud/users           — all flagged users with risk scores
  POST /predict/user/{user_id}— predict fraud risk for one user
  POST /predict/transaction   — predict if a new transaction is suspicious
  GET  /explain/{user_id}     — SHAP explanation for a flagged user
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import pandas as pd
import numpy as np
import joblib
import networkx as nx
from collections import defaultdict
import json
from typing import Optional
import os

app = FastAPI(title="FraudGraph API", version="2.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Load artifacts ─────────────────────────────────────────────────────────────
BASE = os.path.dirname(__file__)

df_txn        = pd.read_csv(os.path.join(BASE, "transactions.csv"))
df_txn["timestamp"] = pd.to_datetime(df_txn["timestamp"])

df_features   = pd.read_csv(os.path.join(BASE, "graph_features.csv"))

model         = joblib.load(os.path.join(BASE, "fraud_model.pkl"))
feature_names = joblib.load(os.path.join(BASE, "feature_names.pkl"))

SHAP_AVAILABLE = False
try:
    import shap
    explainer     = joblib.load(os.path.join(BASE, "shap_explainer.pkl"))
    SHAP_AVAILABLE = True
except Exception:
    pass

# ── Build graph once at startup ────────────────────────────────────────────────
G = nx.DiGraph()
for _, row in df_txn.iterrows():
    s, r = row["sender"], row["receiver"]
    if G.has_edge(s, r):
        G[s][r]["weight"]   += row["amount"]
        G[s][r]["tx_count"] += 1
    else:
        G.add_edge(s, r, weight=float(row["amount"]), tx_count=1)

# Pre-compute predictions for all users
X_all   = df_features[feature_names].fillna(0)
scores  = model.predict_proba(X_all)[:, 1]   # fraud probability 0–1
df_features = df_features.copy()
df_features["fraud_score"] = (scores * 100).round(1)
df_features["predicted_fraud"] = (scores >= 0.5).astype(int)

# ── Helpers ────────────────────────────────────────────────────────────────────
def user_features(user_id: str) -> Optional[dict]:
    row = df_features[df_features["user_id"] == user_id]
    if row.empty:
        return None
    return row.iloc[0].to_dict()


def find_fraud_rings() -> list:
    """
    Find fraud rings = strongly connected components with >1 node.
    Each ring is a cluster of accounts that have sent money in a cycle.
    """
    rings = []
    for component in nx.strongly_connected_components(G):
        if len(component) > 2:
            members   = list(component)
            subgraph  = G.subgraph(members)
            total_vol = sum(d.get("weight", 0) for _, _, d in subgraph.edges(data=True))

            # Fraud ratio of members
            member_scores = []
            for uid in members:
                feat = user_features(uid)
                if feat:
                    member_scores.append(feat.get("fraud_score", 0))

            rings.append({
                "members":      members,
                "size":         len(members),
                "total_volume": round(total_vol),
                "avg_fraud_score": round(np.mean(member_scores), 1) if member_scores else 0,
                "edges":        [
                    {"from": u, "to": v, "amount": round(d.get("weight", 0))}
                    for u, v, d in subgraph.edges(data=True)
                ],
            })

    # Sort by avg fraud score descending
    rings.sort(key=lambda r: r["avg_fraud_score"], reverse=True)
    return rings


def explain_user(user_id: str) -> list:
    """
    Return SHAP-based explanation as human-readable reasons.
    Falls back to rule-based reasons if SHAP not available.
    """
    feat = user_features(user_id)
    if not feat:
        return []

    reasons = []

    if SHAP_AVAILABLE:
        x = np.array([[feat.get(f, 0) for f in feature_names]])
        shap_values = explainer.shap_values(x)
        # shap_values[1] = contribution toward "fraud" class
        if isinstance(shap_values, list):
            sv = shap_values[1][0]
        else:
            sv = shap_values[0]

        for feat_name, sv_val in sorted(zip(feature_names, sv),
                                        key=lambda x: -abs(x[1])):
            if abs(sv_val) < 0.005:
                continue
            direction = "increases" if sv_val > 0 else "decreases"
            reasons.append({
                "feature":   feat_name,
                "value":     round(feat.get(feat_name, 0), 4),
                "impact":    round(float(sv_val), 4),
                "direction": direction,
            })
    else:
        # Rule-based fallback
        if feat.get("is_in_cycle", 0):
            reasons.append({"feature": "is_in_cycle", "value": 1,
                             "impact": 0.8, "direction": "increases",
                             "note": "Account is part of a circular transaction chain"})
        if feat.get("tx_count_1hr", 0) > 5:
            reasons.append({"feature": "tx_count_1hr", "value": feat["tx_count_1hr"],
                             "impact": 0.6, "direction": "increases",
                             "note": f"{feat['tx_count_1hr']} transactions in under 1 hour"})
        if feat.get("unique_receivers", 0) > 10:
            reasons.append({"feature": "unique_receivers", "value": feat["unique_receivers"],
                             "impact": 0.5, "direction": "increases",
                             "note": f"Sent money to {feat['unique_receivers']} unique accounts"})
        if feat.get("community_fraud_ratio", 0) > 0.3:
            reasons.append({"feature": "community_fraud_ratio",
                             "value": feat["community_fraud_ratio"],
                             "impact": 0.4, "direction": "increases",
                             "note": "High proportion of connected accounts are fraudulent"})

    return reasons[:6]   # top 6 reasons


# ── Routes ─────────────────────────────────────────────────────────────────────
@app.get("/")
def health():
    return {
        "status":      "running",
        "users":       len(df_features),
        "transactions": len(df_txn),
        "fraud_users": int(df_features["predicted_fraud"].sum()),
    }


@app.get("/transactions")
def get_transactions(page: int = 1, limit: int = 50, fraud_only: bool = False):
    data = df_txn
    if fraud_only:
        data = data[data["is_fraud"] == 1]
    total = len(data)
    data  = data.iloc[(page - 1) * limit : page * limit]
    return {"total": total, "page": page, "data": data.to_dict(orient="records")}


@app.get("/graph/stats")
def graph_stats():
    return {
        "nodes":            G.number_of_nodes(),
        "edges":            G.number_of_edges(),
        "fraud_users":      int(df_features["predicted_fraud"].sum()),
        "total_volume":     int(df_txn["amount"].sum()),
        "avg_fraud_score":  round(float(df_features["fraud_score"].mean()), 1),
        "fraud_rings":      len(find_fraud_rings()),
        "cycle_users":      int(df_features["is_in_cycle"].sum()),
    }


@app.get("/fraud/rings")
def get_fraud_rings():
    rings = find_fraud_rings()
    return {"count": len(rings), "rings": rings}


@app.get("/fraud/users")
def get_fraud_users(min_score: float = 50.0):
    flagged = df_features[df_features["fraud_score"] >= min_score].copy()
    flagged = flagged.sort_values("fraud_score", ascending=False)
    result  = flagged[["user_id", "fraud_score", "is_in_cycle",
                        "tx_count_1hr", "unique_receivers",
                        "community_fraud_ratio", "label"]].to_dict(orient="records")
    return {"count": len(result), "users": result}


@app.get("/predict/user/{user_id}")
def predict_user(user_id: str):
    feat = user_features(user_id)
    if not feat:
        raise HTTPException(status_code=404, detail=f"User {user_id} not found")

    reasons = explain_user(user_id)
    return {
        "user_id":     user_id,
        "fraud_score": feat["fraud_score"],
        "is_fraud":    feat["predicted_fraud"] == 1,
        "is_in_cycle": bool(feat.get("is_in_cycle", 0)),
        "reasons":     reasons,
    }


@app.get("/explain/{user_id}")
def explain(user_id: str):
    feat = user_features(user_id)
    if not feat:
        raise HTTPException(status_code=404, detail=f"User {user_id} not found")

    reasons = explain_user(user_id)
    return {
        "user_id":     user_id,
        "fraud_score": feat["fraud_score"],
        "explanation": reasons,
        "features":    {k: feat.get(k, 0) for k in feature_names},
    }


class TransactionInput(BaseModel):
    sender:   str
    receiver: str
    amount:   float
    city:     str = "Unknown"
    device:   str = "mobile"

@app.post("/predict/transaction")
def predict_transaction(txn: TransactionInput):
    """
    Real-time prediction for a new incoming transaction.
    Uses sender's existing graph features + transaction-level signals.
    """
    feat = user_features(txn.sender)

    # Signals from THIS transaction
    high_amount    = txn.amount > 50000
    unknown_city   = txn.city.lower() in ["unknown", "other"]
    is_new_receiver = txn.receiver not in G.nodes()

    risk_score = 0.0
    reasons    = []

    if feat:
        risk_score = feat["fraud_score"]
        reasons    = explain_user(txn.sender)
    else:
        # New user — no history
        risk_score = 30.0
        reasons    = [{"feature": "new_user", "note": "No transaction history found"}]

    # Boost score for transaction-level signals
    if high_amount:
        risk_score = min(100, risk_score + 15)
        reasons.append({"feature": "amount", "value": txn.amount,
                         "note": f"Transaction amount ₹{txn.amount:,.0f} is unusually high"})
    if unknown_city:
        risk_score = min(100, risk_score + 10)
        reasons.append({"feature": "city", "value": txn.city,
                         "note": "Transaction from unknown or unusual city"})
    if is_new_receiver:
        risk_score = min(100, risk_score + 8)
        reasons.append({"feature": "receiver", "value": txn.receiver,
                         "note": "Receiver has no transaction history in the system"})

    return {
        "sender":     txn.sender,
        "receiver":   txn.receiver,
        "amount":     txn.amount,
        "fraud_score": round(risk_score, 1),
        "is_fraud":   risk_score >= 50,
        "reasons":    reasons,
    }