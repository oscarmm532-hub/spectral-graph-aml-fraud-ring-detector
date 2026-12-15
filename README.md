# Spectral Graph & Personalized PageRank AML Fraud Ring Detector

A modular graph data science and financial crime forensics engine built with **Python**, **NetworkX**, **Scikit-Learn**, **SciPy**, **NumPy**, **Pandas**, and **Matplotlib** that detects money laundering rings—including **closed circular layering cycles** and **structured smurfing fan-out/fan-in topologies**—using normalized graph Laplacian spectral clustering, Personalized PageRank (PPR), and pass-through flow symmetry.

## Modular Graph Forensics & Spectral Detection Architecture
```mermaid
flowchart LR
    A["Directed Transaction Ledger<br/>Commercial & Illicit Ring Flows"] --> B["Graph Topology Builder<br/>Weighted Directed & Symmetrized Graphs"]
    B --> C["Normalized Graph Laplacian<br/>Eigengap & Spectral Clustering"]
    B --> D["Personalized PageRank (PPR)<br/>Seed-Weighted Risk Propagation"]
    B --> E["Structural Cycle & Flow Audit<br/>Closed Cycles & Pass-Through Symmetry"]
    C & D & E --> F["Composite AML Risk Engine<br/>ROC-AUC / PR-AUC & Forensic Report"]
```

## Directed Network Forensics & Laplacian Spectrum Report
<img width="520" height="208" alt="image" src="https://github.com/user-attachments/assets/5cc02d48-b25f-45e8-a330-4e4c6b203f8b" />

## Project Structure
* `src/transaction_graph_builder.py` — Constructs a directed banking transaction network combining legitimate commercial communities with injected 6-node circular layering cycles (`RING1-1..6`) and structured sub-$10k smurfing fan-out/fan-in mule networks (`SMURF-HUB` & `MULE-1..6`).
* `src/spectral_aml_detector.py` — Computes the normalized symmetric graph Laplacian eigenvalue spectrum (`eigengap` community analysis), partitions accounts via `SpectralClustering`, propagates suspicion scores using volume-weighted Personalized PageRank, detects elementary directed cycles, evaluates `ROC-AUC` and `PR-AUC`, and exports `spectral_aml_fraud_report.png`.
* `requirements.txt` — Project dependencies.

## Key Technical Highlights
* **Spectral Laplacian Community Partitioning:** Extracts eigenvalues of the normalized symmetric Laplacian ($L_{\text{sym}}$) to isolate tightly coupled laundering rings masked by commercial bridge transactions.
* **Seed-Anchored Personalized PageRank:** Propagates risk along high-volume directed payment paths starting from structuring alert seeds (`< $10,000` CTR threshold patterns).
* **Pass-Through Symmetry & Cycle Forensics:** Quantifies inflow/outflow symmetry (`min(in, out) / max(in, out)`) and elementary cycle membership to pinpoint intermediary mule accounts with high precision.

## How to Run Locally
```bash
git clone [https://github.com/oscarmm532-hub/spectral-graph-aml-fraud-ring-detector.git](https://github.com/oscarmm532-hub/spectral-graph-aml-fraud-ring-detector.git)
cd spectral-graph-aml-fraud-ring-detector
pip install -r requirements.txt
python src/spectral_aml_detector.py
```

