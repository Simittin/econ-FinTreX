"""Fine-tuning data: a question bank, a scripted expert agent and the dataset builder (scripts/build_finetune_data.py).

The bank holds questions and the correct CALLS for them, never numbers: every number comes from the tools through
the harness. The expert answers inside the frozen harness, so a training example is exactly what the model sees
at inference (system prompt + function catalogue + observation) and the expert's call as the target.
"""
