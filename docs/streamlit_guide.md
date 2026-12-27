# Streamlit Application Guide — SIC Neural Text Studio

This guide documents the live **SIC — Neural Text Studio** frontend implemented in [`app/app.py`](../app/app.py), [`app/ui_helpers.py`](../app/ui_helpers.py), and [`.streamlit/config.toml`](../.streamlit/config.toml).

---

## 1. Launch Instructions

Run from the repository root (`Text-Generation-with-LSTM-GRU---SIC/`):

```bash
streamlit run app/app.py
```

The app also resolves `PROJECT_ROOT` dynamically (`Path(__file__).resolve().parent.parent`), allowing execution even when started from another working directory.

---

## 2. Visual Design & Theme

- **Light Gemini-Inspired Workspace:** Crisp `#FFFFFF` background canvas, `#F0F4F9` borderless sidebar and prompt bubbles, `#DDE3EA` hairline dividers, and `#1F1F1F` / `#444746` / `#5F6368` typography (`Inter` / `Plus Jakarta Sans` + `JetBrains Mono` tabular metrics with system fallbacks).
- **Consistent Model Identity:**
  - **LSTM (`LSTM_best.keras`):** `#0B57D0` accent (`#E8F0FE` soft pill background, `#0842A0` label text)
  - **GRU (`GRU_best.keras`):** `#0F766E` accent (`#E6F4F1` soft pill background, `#0D5D56` label text)
- **Caching:** Vocabularies (`cached_load_vocabularies`), evaluation bundles (`cached_load_evaluation_bundle`), and trained Keras checkpoints (`cached_load_model` with single-step `@tf.function` warmup) are cached so page switching and repeated generations do not reload weights from disk.

---

## 3. Global Sidebar Navigation & History

The collapsible left sidebar contains:
- **Branding:** `SIC` / `Neural Text Studio`
- **`+ New generation` button:** Resets active conversation history (`chat_history = []`, `active_turn_index = None`, `last_generation = None`) without clearing cached models or settings.
- **Workspace Navigation (`4` pages):**
  1. `New Generation`
  2. `Model Comparison`
  3. `Evaluation & Analytics`
  4. `About Project`
- **`Recent` History:** Lists prior turns from the current session with tiny blue (`LSTM`), teal (`GRU`), or dual (`Compare Both`) indicators. Clicking an entry restores that turn's prompt, model mode, length, temperature, and seed settings.
- **`Clear history` & Status Footer:** Clears session history cleanly; displays green status indicator (`Models Ready`).

---

## 4. Application Pages

### Page 1 — New Generation

1. **Empty State:** Displays centered heading (*"Generate character-level text"*) and three clickable Shakespeare starter prompt chips loaded via `get_preset_prompts()`:
   - `To be, or not to be`
   - `First Citizen: / Before we proceed`
   - `KING RICHARD: / What news`
2. **Rounded Prompt Composer:**
   - **Multiline Text Area:** Accepts custom or preset starting prompts with real-time validation status (`padding chars needed` if `< 100` chars; `trailing 100 chars used` if `> 100` chars).
   - **Model Selector (`st.radio(horizontal=True)` styled as segmented pill):** `LSTM`, `GRU`, or `Compare Both`.
   - **Parameters Popover (`Temp X · Length Y · Seed Z`):**
     - `Temperature`: `0.2` – `1.5` (step `0.1`, default `0.8`)
     - `Generation Length`: `50` – `500` chars (step `50`, default `200`)
     - `Fix random seed` checkbox + numeric `Seed` input (default `42`) + `Randomize` button
   - **Generate Button:** Disabled automatically when the prompt is empty or contains unsupported characters.
3. **Conversation Thread & Action Row:**
   - Displays right-aligned user prompt bubbles and borderless generated continuations directly on the white workspace (prompt prefix shaded to separate seed from generated text), plus inline tabular metadata (`characters · elapsed · Temp · Seed`).
   - Below each generated response, `Copy` (opening a popover with a copyable `st.code` block) and `Download` (`.txt` with metadata header) sit inside a wrapping horizontal container (`st.container(horizontal=True)` + scoped `[class*="st-key-output_actions_"]` no-wrap CSS) so buttons remain single-line at both desktop and narrow mobile widths.
   - In **`Compare Both`** mode, LSTM and GRU render side-by-side in equal columns (stacking under `900px`) alongside a combined comparison `.txt` export button.

### Page 2 — Model Comparison

- Dedicated experiment layout with starter prompt dropdown, prompt editor, temperature/length/seed sliders, `Shuffle` seed control, and **`Compare Models`** action.
- Displays balanced side-by-side LSTM vs GRU outputs, a 7-metric **Comparison Statistics** table (`Character count`, `Word count`, `Generation time (s)`, `Characters per second`, `Unique character count`, `Word diversity (TTR)`, `3-gram repetition rate`), combined `.txt` download, and a collapsible **Model architecture specifications** table.

### Page 3 — Evaluation & Analytics

- **4 KPI Cards:** Test Loss, Test Accuracy, Perplexity, and Parameters & Size.
- **Evaluation Takeaway:** Summarizes actual metrics across `110,717` unseen test sequences (`fingerprint 4497644dee827a92`) and marks training duration accurately as `Unavailable`.
- **4 Organized Tabs** housing interactive Gemini-styled Altair charts, committed temperature sample browser, diagnostics table, and all **11 static evaluation PNGs** from `results/`:
  - `Training & Convergence` (`4` PNGs + Altair loss/accuracy curves)
  - `Model Comparison` (`5` PNGs + `comparison.csv` dataframe)
  - `Diversity & Sampling` (`1` PNG + interactive Altair TTR & 3-gram repetition bar charts + sample explorer)
  - `Diagnostics & All Graphs` (`1` PNG + forward-pass & `max_abs_diff = 0.0` table + continuous 11-PNG gallery)

### Page 4 — About Project

- Narrow `~760px` documentation summary covering technology stack pills, the 5-stage pipeline, dataset/preprocessing specifications, LSTM vs GRU layer breakdown, verified strengths/tradeoffs, and team attribution.

---

## 5. Prompt Validation & Error Handling

- **Line-Ending Normalization:** Windows `\r\n` is converted cleanly to `\n`.
- **Strict 65-Character Check:** Any unsupported character (e.g., tabs, quotes `"`, digits other than `'3'`) disables generation and displays the exact offending characters without altering user input.
- **Empty / Whitespace-Only Input:** Blocked gracefully with clear validation text.
- **Missing Artifacts / Runtime Errors:** Caught in UI handlers with user-friendly messages instead of raw Python tracebacks.

---

## 6. UI Verification & Screenshot Note

- Automated end-to-end UI rendering, button flows, error handling, CSS `<style>` integrity, and all `22` Evaluation image elements are verified via `streamlit.testing.v1.AppTest` in [`tests/test_app_integration.py`](../tests/test_app_integration.py).
- All `11` evaluation comparison PNGs rendered inside Page 3 are stored in [`results/`](../results/). Dedicated interactive UI viewport screenshots (`docs/images/`) were not auto-captured because Chrome remote debugging (`DevToolsActivePort`) was unavailable in this host environment; launching `streamlit run app/app.py` opens the live app at `http://localhost:8501`.
