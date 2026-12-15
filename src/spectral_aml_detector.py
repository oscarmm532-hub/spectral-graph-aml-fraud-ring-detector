import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from sklearn.cluster import SpectralClustering
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from transaction_graph_builder import build_synthetic_aml_transaction_network


def compute_normalized_laplacian_spectrum(G_undirected: nx.Graph, k_eigs: int = 8) -> np.ndarray:
  """Calcula los k menores autovalores del Laplaciano simétrico normalizado L_sym."""
  L_sym = nx.normalized_laplacian_matrix(G_undirected, weight="weight").toarray()
  eigvals = np.linalg.eigvalsh(L_sym)
  return np.sort(np.real(eigvals))[:k_eigs]


def run_spectral_aml_detection():
  G, agg_df, illicit_nodes = build_synthetic_aml_transaction_network(
      n_legit_accounts=85, seed=42
  )
  nodes_list = sorted(G.nodes())
  n_nodes = len(nodes_list)

  # 1. Grafo simetrizado ponderado por volumen logarítmico para Spectral Clustering
  G_undir = nx.Graph()
  for n in nodes_list:
    G_undir.add_node(n)
  for u, v, data in G.edges(data=True):
    w = float(np.log1p(data["weight"]))
    if G_undir.has_edge(u, v):
      G_undir[u][v]["weight"] += w
    else:
      G_undir.add_edge(u, v, weight=w)

  adj_matrix = nx.to_numpy_array(G_undir, nodelist=nodes_list, weight="weight")
  eigvals = compute_normalized_laplacian_spectrum(G_undir, k_eigs=10)

  n_clusters = 6
  spectral = SpectralClustering(
      n_clusters=n_clusters,
      affinity="precomputed",
      assign_labels="kmeans",
      random_state=42,
  )
  cluster_labels = spectral.fit_predict(adj_matrix + np.eye(n_nodes) * 1e-3)

  # 2. Personalized PageRank (PPR) desde semillas de alerta temprana (estructuración < $10k)
  seed_suspects = {"RING1-1": 0.5, "SMURF-HUB-IN": 0.5}
  ppr_scores = nx.pagerank(
      G, alpha=0.85, personalization=seed_suspects, weight="weight", max_iter=200
  )

  # 3. Detección estructural de ciclos cerrados y métricas de flujo por nodo
  cycles = list(nx.simple_cycles(G))
  cycle_membership = {n: 0 for n in nodes_list}
  for cyc in cycles:
    if 3 <= len(cyc) <= 8:
      for member in cyc:
        cycle_membership[member] += 1

  node_rows = []
  for idx, node in enumerate(nodes_list):
    in_vol = sum(d["weight"] for _, _, d in G.in_edges(node, data=True))
    out_vol = sum(d["weight"] for _, _, d in G.out_edges(node, data=True))
    in_deg = G.in_degree(node)
    out_deg = G.out_degree(node)
    # Simetría de paso (Pass-Through Ratio): cuentas mula transfieren casi todo lo que reciben
    pass_through = (
        min(in_vol, out_vol) / max(in_vol, out_vol) if max(in_vol, out_vol) > 0 else 0.0
    )
    node_rows.append({
        "account_id": node,
        "spectral_cluster": int(cluster_labels[idx]),
        "ppr_risk": float(ppr_scores[node]),
        "cycle_hits": int(cycle_membership[node]),
        "pass_through_ratio": float(pass_through),
        "in_degree": int(in_deg),
        "out_degree": int(out_deg),
        "total_volume_usd": float(in_vol + out_vol),
        "is_illicit": int(node in illicit_nodes),
    })

  df_nodes = pd.DataFrame(node_rows)

  # Densidad de riesgo espectral por clúster + score compuesto forense
  cluster_ppr_mean = df_nodes.groupby("spectral_cluster")["ppr_risk"].transform("mean")
  df_nodes["cluster_risk_density"] = cluster_ppr_mean / (cluster_ppr_mean.max() + 1e-9)

  ppr_norm = df_nodes["ppr_risk"] / (df_nodes["ppr_risk"].max() + 1e-9)
  cyc_norm = np.clip(df_nodes["cycle_hits"] / 2.0, 0.0, 1.0)
  df_nodes["aml_composite_score"] = (
      0.45 * ppr_norm
      + 0.25 * df_nodes["cluster_risk_density"]
      + 0.15 * cyc_norm
      + 0.15 * df_nodes["pass_through_ratio"]
  )

  roc_auc = float(roc_auc_score(df_nodes["is_illicit"], df_nodes["aml_composite_score"]))
  pr_auc = float(average_precision_score(df_nodes["is_illicit"], df_nodes["aml_composite_score"]))
  pred_flag = (df_nodes["aml_composite_score"] >= 0.36).astype(int)
  f1 = float(f1_score(df_nodes["is_illicit"], pred_flag))

  print("=== Spectral Graph & Personalized PageRank AML Fraud Ring Detector ===")
  print(f"Total Accounts Audited        : {n_nodes} (Illicit Ring Accounts: {len(illicit_nodes)})")
  print(f"Directed Edges Analyzed       : {G.number_of_edges()}")
  print(f"Closed Layering Cycles Found  : {sum(1 for c in cycles if 3 <= len(c) <= 8)}")
  print(f"AML Detection ROC-AUC         : {roc_auc:.4f}")
  print(f"AML Precision-Recall AUC      : {pr_auc:.4f}")
  print(f"F1-Score (Threshold = 0.36)   : {f1:.4f}\n")
  print("Top 12 Flagged High-Risk Accounts:")
  top_flagged = df_nodes.sort_values("aml_composite_score", ascending=False).head(12)
  print(
      top_flagged[[
          "account_id",
          "spectral_cluster",
          "ppr_risk",
          "cycle_hits",
          "pass_through_ratio",
          "aml_composite_score",
          "is_illicit",
      ]]
      .round(4)
      .to_string(index=False)
  )

  # 4. Visualización forense de 2 paneles
  fig, axes = plt.subplots(1, 2, figsize=(15.4, 6.2), dpi=150)

  # Panel 1: Topología de red coloreada por riesgo AML compuesto
  pos = nx.spring_layout(G_undir, k=0.42, iterations=80, seed=42)
  scores = df_nodes.set_index("account_id").loc[nodes_list, "aml_composite_score"].to_numpy()
  sizes = 70 + 420 * scores

  nx.draw_networkx_edges(
      G,
      pos,
      ax=axes[0],
      alpha=0.22,
      edge_color="#64748b",
      arrows=True,
      arrowsize=8,
      width=0.9,
  )
  nodes_art = nx.draw_networkx_nodes(
      G,
      pos,
      nodelist=nodes_list,
      node_color=scores,
      cmap=plt.cm.YlOrRd,
      node_size=sizes,
      edgecolors="#111827",
      linewidths=0.8,
      ax=axes[0],
  )
  # Etiquetar únicamente los nodos de anillos ilícitos detectados
  ring_labels = {
      n: n for n in nodes_list if df_nodes.set_index("account_id").loc[n, "aml_composite_score"] >= 0.38
  }
  nx.draw_networkx_labels(
      G, pos, labels=ring_labels, font_size=7.2, font_weight="bold", ax=axes[0]
  )
  cbar = plt.colorbar(nodes_art, ax=axes[0], fraction=0.046, pad=0.03)
  cbar.set_label("Composite AML Forensic Risk Score [0–1]", fontsize=8.5)
  axes[0].set_title(
      f"1. Directed Transaction Network & Detected AML Rings (ROC-AUC = {roc_auc:.3f})",
      fontsize=10.5,
      fontweight="bold",
  )
  axes[0].axis("off")

  # Panel 2: Espectro del Laplaciano Normalizado (Eigengap Analysis)
  k_idx = np.arange(1, len(eigvals) + 1)
  axes[1].plot(
      k_idx,
      eigvals,
      marker="o",
      linewidth=2.3,
      markersize=7,
      color="#2563eb",
      label="Normalized Laplacian Eigenvalues ($\\lambda_k$)",
  )
  axes[1].axvspan(5.5, 6.5, color="#10b981", alpha=0.18, label="Spectral Eigengap (k = 6 Communities)")
  axes[1].set_xticks(k_idx)
  axes[1].set_xlabel("Eigenvalue Index (k)")
  axes[1].set_ylabel("Normalized Laplacian Eigenvalue ($\\lambda_k$)")
  axes[1].set_title(
      "2. Normalized Graph Laplacian Spectrum & Community Eigengap",
      fontsize=10.5,
      fontweight="bold",
  )
  axes[1].grid(True, linestyle="--", alpha=0.35)
  axes[1].legend(fontsize=8.5, loc="upper left")

  plt.tight_layout()
  plt.savefig("spectral_aml_fraud_report.png")
  print("\nAML forensic graph report saved as: spectral_aml_fraud_report.png")


if __name__ == "__main__":
  run_spectral_aml_detection()
