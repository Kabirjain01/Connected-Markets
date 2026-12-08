# Connected Markets: Predicting Stock Returns with Graph Neural Networks and Supply-Chain Links

APS360 course project by Kabir Jain (University of Toronto).

Companies are linked: when a large customer has a bad quarter, its suppliers often fall days or weeks later.
This project tests whether a model that knows how 100 large U.S. companies are connected (by sector,
by correlated prices, and by supply chains disclosed in their 10-K filings) ranks next-week stock
returns better than models that look at each company alone.

## What the model does

- **Input:** the last 20 trading days of daily returns and volume changes for 100 large U.S. stocks,
  plus a company graph (sector links, last year's correlation links, and supply-chain links from SEC 10-K filings).
- **Model:** an LSTM summarizes each stock's recent history, two relational graph attention layers add
  information from linked companies, and a lag-gated supply-chain layer passes each customer's last
  4 weeks of price and volume shocks to its suppliers through a learned gate.
- **Output:** a score that ranks all 100 stocks for the coming week.
- **Baselines:** momentum and reversal rules, ridge regression (returns only, and returns + volume),
  the LSTM without a graph, and the plain GNN without supply-chain links.

## Repository contents

| File | What it is |
|---|---|
| `final_report.pdf` | Final report |
| `Connected_Markets_final.ipynb` ([open in Colab](https://colab.research.google.com/drive/1WuGMOT_T_BT-ZG3QsRFFFQWtYslyxHZn?usp=sharing)) | Final notebook: data, graphs, all models, validation, model freeze, sealed test and new-data test (with outputs) |
| `Supply_chain_edges.ipynb` | Downloads 10-K filings from SEC EDGAR and extracts major-customer disclosures |
| `data/supply_chain/` | Filings list, candidate sentences and the hand-verified supply-chain links (`verified_edges.csv`) |
| `results/` | Validation results, the frozen model record, sealed-test results and the new-week results |
| `report/final/` | LaTeX source of the final report (course template), references and figures |
| `progress_report.pdf`, `Connected_Markets_progress.ipynb`, `report/progress/` | Progress report and its notebook |

## How to run

1. Run `Supply_chain_edges.ipynb` in Google Colab to build the supply-chain links (or use `data/supply_chain/verified_edges.csv`).
2. Open `Connected_Markets_final.ipynb` in Colab, choose Runtime → Change runtime type → **T4 GPU**, then **Run all**.
3. The test sections run only after Section 13 has frozen the final model.

## Data splits

| Split | Period | Use |
|---|---|---|
| Fit | 2010 to 2018 (452 weeks) | model fitting |
| Early stopping | 2019 (50 weeks) | choosing the epoch |
| Validation | 2020 to 2021 (100 weeks) | choosing the final model |
| Sealed test | 2022 to 20 Nov 2026 (244 weeks) | run once, after the freeze |
| New data | 2 weeks after 20 Nov 2026 | run once, after the freeze |

## Final results (sealed test, 2022 to 2026)

| Model | Validation IC | Test IC | Beats GNN (weeks) |
|---|---|---|---|
| Momentum (20-day rule) | +0.016 | 0.000 | |
| Ridge, returns + volume | -0.039 | +0.007 | |
| LSTM, no graph | +0.005 | +0.002 | 45% |
| **GNN (final model, chosen on validation)** | +0.006 | **+0.008** | |
| GNN + supply-chain links (control) | +0.005 | +0.018 | 56% |
| GNN + lag gate | +0.001 | +0.010 | 50% |
| GNN + lag gate + outside customers | +0.004 | +0.007 | 47% |

IC is the average weekly rank correlation between predicted and actual returns (0 means no skill).
The graph helped modestly over the LSTM, the lag-gated supply-chain layer did not beat the plain GNN,
and no model is profitable after trading costs. See `final_report.pdf` for the full analysis.
