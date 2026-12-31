# User Guide — SIC Neural Text Studio

This step-by-step guide walks instructors, reviewers, and users through installing, launching, and operating **SIC — Neural Text Studio** across all five workspace pages. Screenshots below were captured directly from the live Streamlit UI in [`docs/screenshots/`](screenshots/).

---

## 1. Installation & Launching Locally (Windows PowerShell)

```powershell
# From the repository root directory: D:\Text Generation(SIC)\Text-Generation-with-LSTM-GRU---SIC
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Install Streamlit UI & inference runtime dependencies:
pip install -r requirements-ui.txt

# Optional: Verify all 39 automated unit, QA & AppTest checks
python -m unittest discover -s tests -v

# Launch the web application (opens http://localhost:8501)
streamlit run app/app.py
```

---

## 2. Home / New Generation Workspace

The sidebar links all 5 views (**New Generation**, **Model Comparison**, **Evaluation & Analytics**, **About Project**, and **Conversational AI**) alongside session **Recent** history items and a green model readiness badge.

![Home New Generation Screen](screenshots/01_home_new_generation.png)

1. **Starter Prompt Chips & Overview Guide:** Pick one of the starter prompt chips or open **Project Overview & Model Version Guide (1.0 vs 2.0)** to review differences across the four versions.
2. **Selecting Model Versions:** Choose `LSTM 1.0`, `GRU 1.0`, `LSTM 2.0`, `GRU 2.0`, or `Compare Models` inside the rounded prompt composer. Notice that Version `2.0` selections automatically switch starter chips to modern English & dialogue prompts and unlock `Top-K Filter`, `Repetition Penalty`, and `Stop at sentence ending` controls.

![Project Overview & Version Guide](screenshots/02_model_selection_overview.png)

3. **Prompt Validation Rules:**
   - Windows line endings (`\r\n`) are automatically normalized to `\n`.
   - Prompts are validated strictly against each chosen model's vocabulary without silent deletion or character replacement.
   - If you run **`Compare Models`** with mixed `1.0` + `2.0` versions and enter digits/symbols supported only by `2.0` (e.g., `"In 2026"`), `2.0` models proceed cleanly while `1.0` models display a clear skip warning listing unsupported characters.
4. **Viewing & Exporting Generated Text:** Click **Generate** (`arrow_upward` button). Results appear directly on the white workspace showing the seed prompt, continuation text, character count, elapsed time, throughput (`chars/s`), context size, **`Copy`** popover, and metadata-tagged **`.txt` Download**.

![Generated Text Output](screenshots/03_generated_text_output.png)

---

## 3. Model Comparison Page

Open **Model Comparison** in the left sidebar to compare **2 to 4 model versions** simultaneously (`1.0 Pair`, `2.0 Pair`, or `All 4 Versions`) on identical input text and decoding settings:

- Displays each version's parameter count pill (`148,289`, `115,777`, `156,256`, `123,744`), isolated outputs side-by-side in balanced columns, per-model **`Copy`** & **`Download`** buttons, a **Comparison Statistics** DataFrame (`Character count`, `Word count`, `Generation time (s)`, `Characters per second`, `Unique character count`, `Word diversity (TTR)`, `3-gram repetition rate`), and a combined **`Download Combined Comparison (.txt)`** export.

![Model Comparison All Four Versions](screenshots/04_model_comparison.png)

---

## 4. Evaluation & Analytics Dashboard

Opening **Evaluation & Analytics** defaults to **All 4 Versions — Stage 4 Evaluation** (with an instant toggle back to **Baseline 1.0 Study (11 Graphs)**):

- Shows the **Fair Evaluation Notice**, 4-model KPI summary cards, within-generation (`1.0` & `2.0`) analytical takeaways, the Stage 4 comparison table, interactive **Loss / Common Leak-Free / Size / Speed / Generation Diversity** Altair charts, a **Prompt Output Sample Explorer** (inspecting all 6 Stage 4 prompts including skipped cases), **Evaluation Methodology & Limitations**, high-res PNG visuals, and **`Download Stage 4 Results CSV`** / **`Download Stage 4 Report (.md)`** buttons.

![Stage 4 Evaluation Dashboard](screenshots/05_stage4_evaluation_dashboard.png)

---

## 5. About Project & Conversational AI

- **About Project:** Presents project scope, 5-stage pipeline, all 4 model version architectures, dataset sources & verified licenses from `dataset_manifest.json`, known model/metric limitations, an editable **Team Contributions** table with `Reset Team Placeholders`, and GitHub links.

![About Project Page](screenshots/06_about_project.png)

- **Conversational AI (Experimental):** Uses **LSTM 2.0** or **GRU 2.0** locally over a `160`-character sliding context window formatted as `USER: ... \nASSISTANT: ...` with starter greeting chips, parameter tuning (`Temperature`, `Max Reply Length`, `Top-K`, `Repetition Penalty`, `Stop at sentence ending`, `Seed`), **Copy**, **Clear**, and **`Download Chat Transcript (.txt)`**. A prominent disclaimer notes that these lightweight recurrent networks do not provide Transformer or ChatGPT-equivalent reasoning.

![Conversational AI Workspace](screenshots/07_conversational_ai.png)
