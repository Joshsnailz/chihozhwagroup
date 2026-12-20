# How it was built

The project followed the major steps of building an AI system that has to be trusted:
decide what to measure before building anything, learn the machine, build data whose
answers are known, measure a simple baseline, check that the scorer agrees with a person,
change one thing at a time, give the model tools only behind controls it cannot bypass,
attack it, put it in front of people, and say plainly how well it did.

Each step below has the same four parts: the **goal**, **what I did and how** (with the
code), **what was measured**, and **what went wrong**. The steps are in the order they were
done, from 2 to 15 December 2026.

```mermaid
flowchart LR
    S1["1. Question<br/>and targets"] --> S2["2. Measuring<br/>the machine"] --> S3["3. Building<br/>the world"] --> S4["4. Question<br/>sets"]
    S4 --> S5["5. Baseline"] --> S6["6. Checking<br/>the scorer"] --> S7["7. One change<br/>at a time"]
    S7 --> S8["8. The agent<br/>with tools"] --> S9["9. Security<br/>testing"] --> S10["10. The app"] --> S11["11. How well<br/>it did"]
```

| Step | In one line |
|---|---|
| [1. The question and the targets](01-question-and-targets.md) | The question, the non-goals, and measurable targets fixed before any code |
| [2. Measuring the machine](02-measuring-the-machine.md) | What a 16 GB laptop and Ollama really do: memory, speed, silent truncation, the prompt cache |
| [3. Building the world](03-building-the-world.md) | One set of facts; a messy knowledge base and 10,000 mock customers generated from it |
| [4. The question sets](04-question-sets.md) | 10,000 retrieval and 5,000 answering questions with answer keys, split by product and policy, reworded, and labelled by hand |
| [5. The baseline](05-baseline.md) | Keyword search, five pages, one prompt: the number everything is compared with |
| [6. Checking the scorer](06-checking-the-scorer.md) | The scoring rule against my own verdicts; the judge model that did not pass |
| [7. One change at a time](07-one-change-at-a-time.md) | Six planned changes, one test each, Holm's correction, and the final configuration |
| [8. The agent with tools](08-agent-with-tools.md) | The tool loop and what it got wrong; the agent rebuilt so code owns what matters |
| [9. Security testing](09-security-testing.md) | The threat model, planted and direct prompt injection, and what still succeeds |
| [10. The app](10-the-app.md) | A chat server with an audit of every step, and one harness for every evaluation |
| [11. How well it did](11-how-well-it-did.md) | The results against the targets, what is missed, and what is not done |

Every figure on these pages is copied, with its qualifiers, from the
[design](../design.md), the [evaluation report](../eval-report.md), the
[threat model](../threat-model.md), the [power note](../power.md) or a
[decision record](../adr/index.md). None is recomputed here.
