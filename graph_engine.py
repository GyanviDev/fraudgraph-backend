"""
graph_engine.py — FraudGraph
Builds a directed transaction graph using NetworkX.
Extracts graph-level features per user node that ML model trains on.

Features extracted (per user):
  - out_degree, in_degree
  - out_amount_total, in_amount_total, amount_ratio
  - avg_transaction_gap_seconds   (velocity indicator)
  - betweenness_centrality        (are you a hub in the network?)
  - pagerank                      (influence / reach)
  - in_community_fraud_ratio      (are your neighbors fraudsters?)
  - is_in_cycle                   (are you part of a circular flow?)
  - tx_count_1hr                  (burst detection)
  - unique_receivers               (fan-out indicator)
"""

import pandas as pd
import numpy as np
import networkx as nx
from collections import defaultdict

try:
    import community as community_louvain   # pip install python-louvain
    LOUVAIN_AVAILABLE = True
except ImportError:
    LOUVAIN_AVAILABLE = False
    print("Note: python-louvain not installed. Community detection will be skipped.")


def build_graph(df: pd.DataFrame) -> nx.DiGraph:
    """Build directed graph: nodes = users, edges = transactions."""
    G = nx.DiGraph()
    for _, row in df.iterrows():
        s, r = row["sender"], row["receiver"]
        if G.has_edge(s, r):
            G[s][r]["weight"]    += row["amount"]
            G[s][r]["tx_count"]  += 1
        else:
            G.add_edge(s, r,
                       weight=row["amount"],
                       tx_count=1,
                       first_time=row["timestamp"])
    return G


def detect_cycles(G: nx.DiGraph) -> set:
    """Return set of all nodes that participate in any directed cycle."""
    nodes_in_cycles = set()
    try:
        count = 0
        for cycle in nx.simple_cycles(G):
            nodes_in_cycles.update(cycle)
            count += 1
            if count >= 10000:   # stop after 500 cycles, enough to catch fraud rings
                break
    except Exception:
        pass
    return nodes_in_cycles


def extract_graph_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Main function: takes transaction DataFrame, returns per-user feature DataFrame.
    """
    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df_sorted = df.sort_values(["sender", "timestamp"])

    G = build_graph(df)

    # ── Basic degree features ─────────────────────────────────────────────
    out_degree    = dict(G.out_degree())
    in_degree     = dict(G.in_degree())

    # ── Amount features ───────────────────────────────────────────────────
    out_amounts = df.groupby("sender")["amount"].sum().to_dict()
    in_amounts  = df.groupby("receiver")["amount"].sum().to_dict()

    # ── Velocity: avg gap between consecutive sends ───────────────────────
    def avg_gap(group):
        times = group["timestamp"].sort_values()
        if len(times) < 2:
            return 99999.0
        gaps = times.diff().dt.total_seconds().dropna()
        return float(gaps.mean())

    avg_gaps = df.groupby("sender").apply(avg_gap).to_dict()

    # ── Burst: tx count within 1 hr of first send ─────────────────────────
    def burst_count(group):
        times = group["timestamp"].sort_values().reset_index(drop=True)
        if len(times) < 2:
            return 1
        window_end = times[0] + pd.Timedelta(hours=1)
        return int((times <= window_end).sum())

    tx_1hr = df.groupby("sender").apply(burst_count).to_dict()

    # ── Unique receivers per sender ───────────────────────────────────────
    unique_recv = df.groupby("sender")["receiver"].nunique().to_dict()

    # ── Graph centrality (can be slow on huge graphs, fine for 8k txns) ──
    print("Computing betweenness centrality...")
    try:
        betweenness = nx.betweenness_centrality(G, normalized=True, weight="weight")
    except Exception:
        betweenness = defaultdict(float)

    print("Computing PageRank...")
    try:
        pagerank = nx.pagerank(G, weight="weight", max_iter=200)
    except Exception:
        pagerank = defaultdict(float)

    # ── Cycle detection ───────────────────────────────────────────────────
    print("Detecting cycles...")
    cycle_nodes = detect_cycles(G)

    # ── Community detection (Louvain) ─────────────────────────────────────
    community_map = {}
    community_fraud_ratio = defaultdict(float)

    if LOUVAIN_AVAILABLE:
        print("Running Louvain community detection...")
        G_undirected = G.to_undirected()
        partition    = community_louvain.best_partition(G_undirected)

        # Map each community → fraud ratio using ground truth
        fraud_lookup = df.groupby("sender")["is_fraud"].max().to_dict()
        comm_fraud   = defaultdict(list)
        for node, comm in partition.items():
            comm_fraud[comm].append(fraud_lookup.get(node, 0))

        comm_ratio = {c: np.mean(v) for c, v in comm_fraud.items()}
        for node, comm in partition.items():
            community_map[node]         = comm
            community_fraud_ratio[node] = comm_ratio.get(comm, 0.0)

    # ── Assemble per-user feature DataFrame ──────────────────────────────
    all_nodes = set(df["sender"].unique()) | set(df["receiver"].unique())
    rows = []
    for node in all_nodes:
        out_amt = out_amounts.get(node, 0)
        in_amt  = in_amounts.get(node, 0)
        total   = out_amt + in_amt + 1e-9
        rows.append({
            "user_id":                  node,
            "out_degree":               out_degree.get(node, 0),
            "in_degree":                in_degree.get(node, 0),
            "out_amount_total":         out_amt,
            "in_amount_total":          in_amt,
            "amount_ratio":             out_amt / total,
            "avg_tx_gap_sec":           avg_gaps.get(node, 99999.0),
            "tx_count_1hr":             tx_1hr.get(node, 1),
            "unique_receivers":         unique_recv.get(node, 0),
            "betweenness_centrality":   betweenness.get(node, 0.0),
            "pagerank":                 pagerank.get(node, 0.0),
            "is_in_cycle":              int(node in cycle_nodes),
            "community_fraud_ratio":    community_fraud_ratio.get(node, 0.0),
        })

    features_df = pd.DataFrame(rows)

    # ── Attach ground truth label ─────────────────────────────────────────
    fraud_label = (
        df.groupby("sender")["is_fraud"]
          .max()
          .reset_index()
          .rename(columns={"sender": "user_id", "is_fraud": "label"})
    )
    features_df = features_df.merge(fraud_label, on="user_id", how="left")
    features_df["label"] = features_df["label"].fillna(0).astype(int)

    print(f"Features extracted for {len(features_df)} users.")
    print(f"Fraud users: {features_df['label'].sum()}")
    return features_df


if __name__ == "__main__":
    df = pd.read_csv("transactions.csv")
    features = extract_graph_features(df)
    features.to_csv("graph_features.csv", index=False)
    print(features.head())