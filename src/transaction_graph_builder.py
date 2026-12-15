import networkx as nx
import numpy as np
import pandas as pd


def build_synthetic_aml_transaction_network(
    n_legit_accounts: int = 85,
    seed: int = 42,
) -> tuple[nx.DiGraph, pd.DataFrame, set[str]]:
  """Construye un grafo transaccional dirigido con flujo comercial legítimo y 2 anillos AML."""
  rng = np.random.default_rng(seed)
  edges = []
  illicit_nodes: set[str] = set()

  # 1. Comunidades comerciales legítimas (proveedores, nóminas y consumo)
  legit_ids = [f"ACC-{i:03d}" for i in range(1, n_legit_accounts + 1)]
  for _ in range(260):
    src, dst = rng.choice(legit_ids, size=2, replace=False)
    # Comunidades locales con mayor densidad interna
    if abs(int(src.split("-")[1]) - int(dst.split("-")[1])) > 25 and rng.random() < 0.72:
      continue
    amount = float(np.round(rng.lognormal(mean=7.2, sigma=0.85), 2))
    edges.append({
        "src": src,
        "dst": dst,
        "amount_usd": amount,
        "tx_count": int(rng.integers(1, 6)),
        "pattern_tag": "LEGIT_COMMERCIAL",
    })

  # 2. Anillo AML #1: Estratificación circular cerrada (Layering Cycle de 6 cuentas)
  ring1_nodes = [f"RING1-{i}" for i in range(1, 7)]
  illicit_nodes.update(ring1_nodes)
  base_launder_amt = 48500.0
  for idx in range(len(ring1_nodes)):
    src = ring1_nodes[idx]
    dst = ring1_nodes[(idx + 1) % len(ring1_nodes)]
    # Retención de comisión (~2.5%) en cada salto del anillo
    hop_amt = float(np.round(base_launder_amt * (0.975 ** idx), 2))
    edges.append({
        "src": src,
        "dst": dst,
        "amount_usd": hop_amt,
        "tx_count": int(rng.integers(8, 15)),
        "pattern_tag": "AML_CIRCULAR_LAYERING",
    })
  # Puentes de entrada/salida hacia cuentas legítimas para camuflaje
  edges.append({
      "src": "ACC-012",
      "dst": ring1_nodes[0],
      "amount_usd": 50000.0,
      "tx_count": 4,
      "pattern_tag": "AML_PLACEMENT_BRIDGE",
  })
  edges.append({
      "src": ring1_nodes[-1],
      "dst": "ACC-045",
      "amount_usd": 41200.0,
      "tx_count": 3,
      "pattern_tag": "AML_INTEGRATION_BRIDGE",
  })

  # 3. Anillo AML #2: Estructura Smurfing Fan-Out -> Mulas -> Fan-In Concentrador
  smurf_master = "SMURF-HUB-IN"
  smurf_collector = "SMURF-HUB-OUT"
  mules = [f"MULE-{i}" for i in range(1, 7)]
  ring2_nodes = [smurf_master, smurf_collector] + mules
  illicit_nodes.update(ring2_nodes)

  for mule in mules:
    struct_amt = float(np.round(rng.uniform(9100.0, 9850.0), 2))  # Justo bajo umbral CTR $10k
    edges.append({
        "src": smurf_master,
        "dst": mule,
        "amount_usd": struct_amt,
        "tx_count": 6,
        "pattern_tag": "AML_SMURF_FAN_OUT",
    })
    edges.append({
        "src": mule,
        "dst": smurf_collector,
        "amount_usd": float(np.round(struct_amt * 0.96, 2)),
        "tx_count": 6,
        "pattern_tag": "AML_SMURF_FAN_IN",
    })

  tx_df = pd.DataFrame(edges)
  # Consolidar transferencias repetidas entre el mismo par (src, dst)
  agg_df = (
      tx_df.groupby(["src", "dst"], as_index=False)
      .agg(
          total_volume_usd=("amount_usd", "sum"),
          tx_count=("tx_count", "sum"),
          pattern_tag=("pattern_tag", "first"),
      )
  )

  G = nx.DiGraph()
  for _, row in agg_df.iterrows():
    G.add_edge(
        row["src"],
        row["dst"],
        weight=float(row["total_volume_usd"]),
        tx_count=int(row["tx_count"]),
        pattern_tag=row["pattern_tag"],
    )

  for node in G.nodes():
    G.nodes[node]["is_illicit_ground_truth"] = node in illicit_nodes

  return G, agg_df, illicit_nodes
