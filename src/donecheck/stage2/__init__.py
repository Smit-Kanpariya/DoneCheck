"""Stage 2: a small open model trained to predict whether a submitted fix really works.

The plan is STAGE2_PLAN_DRAFT.md (private) as changed by FINISH_PLAN.md section 6. Modules:
split (the 350/150 bug split), inputs (the text a model reads), cv (cross-validation on training
runs only), bert (ModernBERT fine-tuning on this Mac's GPU) and protocol (the freeze files and the
single test).
"""
