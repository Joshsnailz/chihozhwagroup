# Chihozhwa Group: intelligent customer support

An evaluation-led case study. The question it answers: how far can an 8B open model on a
16 GB laptop go as a telecom customer support agent, and where does it break?

Chihozhwa Group is an invented company. Its products, prices, policies and customers are
invented for this project.

## Read in this order

1. [Design](design.md): the question, the non-goals, the targets set before the code, and how the system is built.
2. [Evaluation report](eval-report.md): what was measured, what was decided from it, and what still fails.
3. [Threat model](threat-model.md): what an attacker can try, what stops it, and what was measured.
4. [Statistical power](power.md): what size of difference the question sets can and cannot detect.
5. [Decision records](adr/index.md): one page for each decision, with the options, the evidence and the cost.
6. [What each file is](reference.md): a row for every module and script.

On the site, each page ends with links to the previous and the next one.

## How to read the figures

- Every figure comes from a saved run or output that a command in the repository
  produces, at the commit named beside it. Some commands exist only at an earlier commit,
  because the code they measured has since been removed.
- Run outputs (the `runs/...` and `labels/...` files cited as sources) are written to the
  data folder set by `CHIHOZHWA_DATA_DIR`, not to the repository.
- Where no committed command produces a figure yet, it is marked "to regenerate".
- "Pending" marks a result whose run or hand reading has not been made, or has been made
  and not yet checked.
- "Correct by rule" means scored by a rule in code, frozen before any change was decided. How far that rule agrees with
  marking by hand is measured, and reported beside the results.
