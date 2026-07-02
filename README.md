 README.md.Cathedral Hyperheuristic Engine (CHE)Ant ’n Doc — Founder ReleaseOverviewThe Cathedral Hyperheuristic Engine (CHE) is the first formal artifact released under the Ant ’n Doc architecture.
It is a governed reasoning environment designed to demonstrate how optimisation behaves when heuristics are not left to drift.CHE integrates multiple optimisation strategies — greedy, simulated annealing, and tabu search — under a dynamic governance layer that allocates budget, tracks lineage, and adapts behaviour based on empirical performance.This Engine is not a model.
It is not a wrapper.
It is not a toolkit.It is architecture.Founder StatementThe Cathedral Hyperheuristic Engine exists for one purpose:To show what happens when reasoning is governed instead of improvised.The field has spent years scaling models.
Ant ’n Doc spent a year stabilising reasoning.CHE is the result.Key FeaturesGoverned ReasoningHeuristics do not compete blindly.
CHE allocates time dynamically based on structural features and observed improvement rates.Lineage EvidenceEvery run is recorded.
Every improvement is traceable.
Reasoning is not a black box — it is a ledger.Adaptive Bias WeightingInitial structural features guide early heuristic weighting.
Empirical gains refine those weights as the Engine runs.Parallel RacingHeuristics run in parallel, not sequentially.
The Engine commits improvements only when they are proven.Lightweight Meta‑LearningStructural probes inform early bias.
Performance history informs later governance.Architecture PrinciplesCHE demonstrates four core principles of the Ant ’n Doc reasoning architecture:Governance over driftEvidence over intuitionStructure over scaleAltitude over complexityThese principles form the foundation of the Ant ’n Doc brand.Running the EngineCHE is written in Python and requires no external dependencies beyond the standard library.Basic UsagepythonCopyfrom engine import cathedral_hyperheuristic, make_tsp_spec

spec = make_tsp_spec(n=60, seed=123)
result = cathedral_hyperheuristic(spec, time_budget_ms=8000, slice_ms=800)

print("Best fitness:", result.best_f)
print("Lineage records:", len(result.lineage))Example ProblemThe included example uses a Traveling Salesperson Problem (TSP) with 2‑opt neighbours.
You can replace this with any problem that fits the ProblemSpec interface.Repository Structureengine.py — full Cathedral Hyperheuristic EngineREADME.md — founder‑level documentationexamples/ — optional example problems (TSP included)docs/ — optional architecture notes and lineage diagramsWhy This MattersCHE is a demonstration of reasoning governance — the layer above heuristics, above optimisation, and above scale.It shows that:reasoning can be stabilisedheuristics can be governedimprovement can be traceablearchitecture can outperform brute forceThis is the altitude Ant ’n Doc operates at.LicenseMIT License — open for research, adaptation, and extension.ContactAnt ’n Doc
Founder: Antony Lodwick
Aberdare, Wales, United Kingdom