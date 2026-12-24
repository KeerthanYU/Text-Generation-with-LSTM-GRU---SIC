# Project Decisions

## Project: Text Generation Using LSTM and GRU

This document records the important technical,
architectural, and collaboration decisions made
during project development.

---

## Decision 1: Model Architecture

**Decision:** Implement both LSTM and GRU.

**Reason:**
The project aims to understand and compare two
recurrent neural network architectures for
character-level text generation.

**Status:** Confirmed

---

## Decision 2: Character-Level Text Generation

**Decision:** Use character-level text generation.

**Reason:**
The models will learn character patterns and
predict the next character based on previously
provided characters.

**Status:** Confirmed

---

## Decision 3: Application Interface

**Decision:** Use Streamlit for the application interface.

**Reason:**
Streamlit provides a simple way to build an
interactive interface for model demonstration
and text generation.

**Status:** Confirmed

---

## Decision 4: Team Collaboration

**Decision:** Use Git and GitHub for collaborative development.

**Branch Structure:**

- main: Stable project version.
- develop: Integration branch.
- feature/streamlit-ui: Keerthan.
- feature/model-engine: Deepraj.
- feature/data-pipeline: Aditi.
- feature/evaluation: Deepthi.
- feature/docs-qa: Bharath.

**Status:** Confirmed

---

## Decision 5: Pull Request Workflow

**Decision:** Integrate individual features through
Pull Requests into the develop branch.

After integration and testing, the stable develop
branch will be merged into main.

**Reason:**
This avoids directly modifying the stable branch
and allows individual contributions to be reviewed.

**Status:** Confirmed

---

## Decision 6: Model Evaluation

**Decision:** Evaluate both models using common
evaluation criteria.

**Criteria:**
- Training loss.
- Validation loss.
- Text generation quality.
- Training time.
- Inference time.

**Status:** Planned

---

## Decision 7: Documentation

**Decision:** Maintain separate Markdown files
for project planning, methodology, testing,
meeting records, links, and decisions.

**Status:** Confirmed

---

## Pending Decisions

The following details should be finalized
during implementation:

- Final dataset selection.
- Model hyperparameters.
- Sequence length.
- Embedding and hidden layer dimensions.
- Training epochs and batch size.
- Text generation sampling strategy.
- Final model evaluation metrics.
- Deployment approach.

These decisions will be updated as the
project progresses.