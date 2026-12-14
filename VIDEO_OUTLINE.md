# Presentation video outline (5–8 minutes)

1. **Assignment objective (30–45 sec):** explain the goal of a skill-driven,
   multi-agent Titanic workflow and its anti-leakage requirements.
2. **Existing materials (30–45 sec):** summarize the three inspected
   repositories, what design ideas informed this project, and why the larger
   framework was not installed.
3. **Three-agent architecture (45–60 sec):** show the Data Analyst,
   ML Scientist, and Critic passing structured evidence and using limited
   deterministic tools.
4. **Runtime skills (30–45 sec):** open the four `SKILL.md` files and explain
   runtime loading and skill-content hash logging.
5. **End-to-end execution (45–60 sec):** demonstrate the documented command,
   dataset source/checksum, split manifest, EDA, and generated artifacts. Use
   only a genuine completed run; do not portray mocks as live agents.
6. **Leakage prevention (45–60 sec):** explain the stratified split, approved
   pre-outcome features, training-only EDA, in-pipeline preprocessing, and
   agent isolation from the hold-out.
7. **Baseline and metrics (45–60 sec):** show the DummyClassifier and two
   candidate pipelines, common five-fold CV, F1 selection, and all reported
   metrics.
8. **Final results and limitations (45–60 sec):** distinguish CV from
   one-time hold-out metrics; mention public-dataset familiarity and possible
   related-passenger group leakage. If no genuine run exists yet, state the
   blocker instead of presenting placeholder results.
9. **Automated validation (30–45 sec):** run `python -m pytest -q` and show
   enforcement tests for target leakage, overlap, missing baseline/metrics,
   unauthorized hold-out access, and evaluation gating.
10. **GitHub submission (20–30 sec):** show the project structure, references,
    license notices, and locally generated artifacts. Clarify that publishing
    and video recording are manual.
