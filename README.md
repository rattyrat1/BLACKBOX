# BLACKBOX
## The Autonomous AI Engineer

Give it a machine. No instructions. Watch it become the expert.

BLACKBOX investigates unfamiliar **simulated industrial equipment**. Grok sees anonymous controls and sensor readings, chooses experiments through restricted tools, and uses the results to infer what the controls do. The simulator calculates the measurements, and independent safety checks can block unsafe actions or restrict commissioning.

### What to try
- Generate a machine, start an investigation, and watch the live telemetry and experiment log.
- Inject a hidden cooling or drive fault and see whether the agent can gather evidence for a diagnosis and verify a simulated repair.
- After the investigation finishes, open **Evaluation** and reveal ground truth. The evaluator compares the agent’s findings with the actual control mapping and reports operating performance and safety metrics.

In my live cooling-fault test, the agent flagged inconsistent readings but did not establish the root cause. The system can report insufficient evidence rather than claim a successful diagnosis.

### Install and test (macOS)
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python main.py --smoke
python -m pytest -q
```

The smoke test and automated tests run offline without an API key. The smoke test is a simulator check, not a live Grok run.

### Run a live investigation
In a fresh clone, copy `.env.example` to `.env` and add your own xAI API key locally. Live runs may incur API charges. Never commit `.env`.

```bash
python -m streamlit run app.py
```

Open `http://localhost:8501` on the same computer. Click **Generate New Machine**, then **Start Autonomous Investigation**. For a terminal-only run: `python main.py --seed 42 --max-experiments 8`.

### Built with Grok Build
I defined the experiment rules, safety constraints, and judging metrics. I used Grok Build Desktop to implement and iterate on the simulator, agent, and dashboard, then ran live investigations and inspected the results. The finished app uses the Grok API to choose experiments at runtime.

**Simulation only.** BLACKBOX is not approved to control or commission real equipment.