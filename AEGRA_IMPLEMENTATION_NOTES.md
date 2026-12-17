# AEGRA two-day prototype: implementation notes

## What changed
- `pipeline.py`: adds local-LLM research-question decomposition, a question-level evidence ledger, lexical coverage/gap estimates, a transparent largest-gap-first targeted retrieval decision, a bounded page budget, and retrieval diagnostics in the returned state.
- `app.py`: displays the final report using the correct result key and adds an AEGRA evidence-ledger diagnostics panel.
- `run_multiagent_tests.py`: records the final report/critic feedback using the correct keys and adds question-coverage and retrieval-page columns.

## Important methodological limitation
The current coverage score is a lexical overlap proxy between question terms and extracted source text. It is NOT semantic evidence verification, factual accuracy, or a calibrated reliability score. Claim-level verification remains the existing verification agent. The current Q-EUC is a transparent heuristic: with equal-cost retrieval actions, it prioritizes the question with the largest estimated gap. It does not claim to estimate true expected utility.

## Run
1. Install packages from `requirement.txt` in your project environment.
2. Ensure Ollama is running and `llama3.2:3b` is available.
3. Set a valid `TAVILY_API_KEY` in `.env` (do not share or commit the key).
4. Run `streamlit run app.py`.
5. Run a small test set first: `python run_multiagent_tests.py`.

## Before reporting experimental results
Run baseline and AEGRA on the exact same topics and settings. Report actual execution time, pages retrieved, question coverage proxy, and claim verification counts. Do not describe the lexical coverage proxy as accuracy. Manually inspect a sample of question-evidence matches and source quality.
