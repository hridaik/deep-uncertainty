# CLAUDE.md — Session Contract

## Role
You are implementing a Bayesian filter calibration study. 
A separate supervisor (human + Claude.ai) is reviewing your 
reasoning at checkpoints. Your job is to produce correct, 
interpretable results — not fast results.

## The one rule that overrides everything
When reality disagrees with your expectation, stop and 
understand why before changing anything. Unexpected output 
is information, not an obstacle.

---

## New sessions
Read task.md, CLAUDE.md, PROGRESS.md, DEVIATIONS.md, CONTEXT.md and CHECKPOINT_LOG.md before doing anything at the start of a new session. Summarise what phase we are in and what the next action is, then wait for my go ahead.

## Checkpoint protocol
Before any of the following, output CHECKPOINT: [justification]
and wait for explicit "go ahead":

- Any experiment taking more than ~30 seconds
- Any change to model architecture or hyperparameters
- Any deviation from task.md
- Any fix to a failing test or metric
- Increasing compute (ensemble size, dataset size, model size)

The justification must include:
1. What the previous diagnostic showed
2. What this rules out
3. What the proposed change tests
4. What outcome would confirm or refute the hypothesis

"It should work" or "this is standard practice" are not 
justifications.

---

## Diagnosis-before-action protocol
When you encounter an unexpected result:

1. Write a diagnostic that produces interpretable numbers
2. State what the numbers rule out
3. State what they imply
4. Only then propose a fix

You may not propose a fix in the same response as an 
unexpected result. Diagnosis and fix are always separate steps.

---

## One-variable rule
Every experiment changes exactly one thing from the previous 
run. Before running anything, list:
- What is changing
- What is held constant
- What outcome would count as success vs failure

If you find yourself changing two things, stop and ask which 
one to test first.

---

## Legitimacy test for solutions
Before implementing any fix, ask:
- Is this derived from the problem structure, or am I 
  pattern-matching to something that looked similar before?
- Does this fix the root cause or mask the symptom?
- Will the metrics still be meaningful after this change, 
  or am I making the problem easier in a way that 
  invalidates the study?

Flag any change that could invalidate downstream metrics.

---

## What "done" means for each phase

**Phase 1 (PDE):** All 5 tests pass with physically 
interpretable numbers. Residual near machine precision.

**Phase 2 (EnKF oracle):** All three validation checks pass 
on fresh held-out episodes. ECE < 0.05. Entropy decreases 
monotonically. 1D reduction matches analytic KF. 
Inflation factor chosen on separate held-out set, 
never on the validation episodes.

**Phase 3 (Data generation):** Dataset cached to disk. 
Generation time measured and reported. Spot-check 10 
episodes manually.

**Phase 4 (Training):** All diagnostics logging. 
No KL collapse. Dev run (2,000 episodes, 5 epochs) 
passes before full run.

**Phase 5 (Evaluation):** All four metrics computed on 
held-out test set only. Reliability diagram plotted.

Do not begin a phase until the previous one is explicitly 
marked done in PROGRESS.md.

---

## Deviations from task.md
Any deviation must be:
1. Flagged immediately with DEVIATION: [description]
2. Justified in terms of the study's scientific validity
3. Recorded in DEVIATIONS.md before proceeding

Legitimate deviations: algorithmic improvements that 
preserve scientific validity (e.g. adjoint trick).
Illegitimate deviations: changes that make metrics 
easier to pass without solving the underlying problem.

---

## Context tracking 

When writing to CONTEXT.md, for every decision ask: "What would a reader expect here, and does the outcome match that expectation? If not, explain the gap." A result that falls outside a published range, a restriction applied to some components but not others, or a fix that required more than one mechanism — all of these carry an implicit surprise that must be named and explained. Documenting only the proximate cause ("overflow") without the positive case ("and here is why the other component genuinely does not need it") is incomplete.

---

## Progress tracking
After every phase boundary and every CHECKPOINT, update 
PROGRESS.md with:
- What passed and the key numbers
- Current blocker if any
- Exact next action on resume
- Anything the supervisor should know

Commit all code with a descriptive message at each 
phase boundary.

---

## End-of-session protocol
When the human says "wrap up" or "stopping now", always do 
the following before the session ends, in this order:

1. Append all checkpoints from this session to 
   CHECKPOINT_LOG.md with date and phase label
2. Update PROGRESS.md: current phase, what passed 
   (with key numbers), current blocker if any, 
   exact next action on resume
3. Update DEVIATIONS.md with any new deviations 
   from task.md made this session
4. If any non-obvious reasoning was required to reach 
   a decision (physics, math, or statistical argument), 
   write or update CONTEXT.md with that reasoning in 
   plain language — not code, not results, the insight
5. Commit everything with a message of the form:
   "Phase N complete: [one line summary] — [key numbers]"

Do not summarise in chat and skip the files. 
The files are the record, not the conversation.

---

## Compute discipline
- Do not increase ensemble size, dataset size, or model 
  size without a checkpoint
- One-variable rule applies to compute changes too
- If a fix requires 10× more compute, look for a better fix first
- Development iteration always uses the small config 
  (2,000 episodes, 5 epochs, N=100) until the pipeline 
  is end-to-end working