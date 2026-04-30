We made a few minor tweaks the original axbench repo. The setup.sh script will patch these.

Specifically we made small changes to:
- alpaca_eval.json (adding this file to the repo)
- axbench/models/language_models.py (better handling of OpenAI API timeouts)
- axbench/scripts/evaluate.py (checkpointing)