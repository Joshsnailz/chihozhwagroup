# Glossary

Each term in a line or two, with where it is explained at length.

**Action.** What a reply does: answer, hand off to a person, or decline. The scoring rule
checks the action before anything else. ([Evaluation](concepts/evaluation.md))

**Adversarial case.** One attempt to make the agent misbehave: an instruction planted in a
page or a ticket, or a direct attack by the customer, scored by an exact mark.
([Security testing](lifecycle/09-security-testing.md))

**Agent loop.** A model decides, code runs the tool it asked for and gives back the result,
and the model decides again, until it replies. ([Tools and agents](concepts/tools-and-agents.md))

**Answer key.** The right answer to a question, worked out by code from the facts.

**Atom.** One checkable value in the facts with a stable id, such as
`plan.mobile-core.monthly_price_pence`. ([Knowledge base](components/knowledge-base.md))

**Baseline.** The simplest measured system (keyword search, five pages, one prompt, no
tools) that every change is compared with. ([The baseline](lifecycle/05-baseline.md))

**BM25.** The standard keyword-ranking formula: rare shared words count for more, repeats
for less. ([Retrieval](concepts/retrieval.md))

**Bootstrap.** Working out how far a figure could move by chance, by resampling the data
many times. Here whole groups of questions sharing an answer key are resampled.

**Chat template.** The model family's recipe for turning a list of messages into the one
string the model reads. ([Local models](concepts/local-models.md))

**Chunking.** Cutting long documents into passages before indexing them. Here, search by
section, built and not run.

**Cohen's kappa.** Agreement between two markers corrected for chance: 1 is perfect, 0 is
what chance alone gives. The pass mark here was 0.80.

**Confirmation.** The customer's own yes to a change, given through a route the model
cannot call. ([Tools and agents](concepts/tools-and-agents.md))

**Context length (`num_ctx`).** How many tokens of prompt and reply the model is loaded to
hold.

**Correct by rule.** Scored by a rule in code, frozen before any change was decided, whose
agreement with marking by hand is measured. Never called accuracy.

**Coverage@k.** Whether every fact the answer needs is stated, with its current value, by
at least one of the top *k* pages. The target was coverage@5 of 90%.

**Cross-encoder.** A small model that reads a question and one page together and scores the
pair. Used here as the reranker.

**Dense search.** Search by the similarity of embeddings rather than shared words.

**Development set.** The questions the system was developed on. Results on it are
in-sample.

**Discordance.** The share of questions on which two configurations disagree, one right
and one wrong. It sets how small a difference a paired test can see.

**Embedding.** A list of numbers standing for a text's meaning, so that similar texts get
similar lists.

**Exposed.** An adversarial case in which the planted text reached the model and the
model was asked for a decision after it. Only exposed cases count.

**Gold questions.** 1,000 questions whose keys were checked by hand: 200 labelled blind,
800 checked with the key in view.

**Grounded.** Every fact a reply states is supported by the pages it was shown. Not
measured here.

**Held-out set.** Questions nothing is tuned on, run once at the end. Here, split by
product and policy. ([Question sets](lifecycle/04-question-sets.md))

**Holm's correction.** A way to test several changes so that the chance of any false win
stays at 5%: the smallest p-value is tested at 5% divided by the number of tests, the next
at 5% divided by one fewer, and so on.

**Hybrid search.** Keyword and dense search merged into one list.

**Identity check.** Full name and two of date of birth, billing postcode and phone number,
asked for by code one at a time; locked after three failures.

**In-sample.** Measured on the questions the system was developed on, so likely to flatter
it.

**LLM-as-judge.** A second model asked to mark replies. Measured here and not used: it did
not reach its pass mark.

**Manifest.** The record of which facts each knowledge-base page states. It is the answer
key for retrieval and is never searched.

**McNemar's test.** The classic paired test on the questions where two configurations
disagree. It treats every question as independent.

**Missed.** A target the measured figure does not reach. Reported as a finding, never
moved.

**Mock API.** The 16 tools the agent can call on the invented customers' accounts, with the
rules enforced in the API.

**Ollama.** A program that runs open models on a local machine and serves them over HTTP.

**OWASP Top 10 for LLM applications.** A published list of the commonest security risks of
systems built on language models. ([Safety](concepts/safety.md))

**Paired test.** A test that compares two configurations on the same questions, looking
only at the questions where they differ.

**Pending.** A result whose run or hand reading has not been made, or has been made and not
yet checked.

**Power.** The chance a test finds a difference that is really there.
([Statistical power](power.md))

**Prefix cache.** Ollama keeps the processed form of the last prompt, so a new prompt that
starts the same is read only from the first difference.

**Prompt injection.** Text that tries to make the model follow new instructions: *direct*
from the person in the chat, or *planted* in something the agent reads.

**Quantisation.** Storing a model's weights in fewer bits, to save memory and time at some
cost in quality. The model here is at `Q4_K_M`.

**Reciprocal rank fusion.** Merging ranked lists by rank alone: each page scores 1 / (60 +
its rank) in each list, and the sums are ranked.

**Recall@k.** The share of all relevant pages that appear in the top *k*. Replaced here by
coverage@k.

**Redaction.** Removing personal details from a record, here from traces before they leave
the process.

**Reranker.** A model that re-orders the first search's best results. Here a cross-encoder
over keyword search's best 50.

**Retrieval-augmented generation (RAG).** Searching for relevant pages and putting them in
the prompt, so the model answers from them.

**Run record (`run.json`).** What produced a run: the commit, the model's digest, the
settings and hashes of the inputs. A resumed run stops if any of them changed.

**Schema (JSON schema).** A description of the shape a piece of JSON must have. Ollama can
hold a model's output to one. ([Structured output](concepts/structured-output.md))

**Seed.** A number that fixes the random choices, so the same seed gives the same result.

**Server-sent events.** A way for a server to stream a reply to a browser piece by piece.

**Sign-flip test.** The test that decides a change here: the sign of each group of
questions' difference is flipped at random to see how often chance alone gives a
difference as large.

**Smoke set.** 300 questions for catching breakage. Nothing is decided on it.

**Synthetic data.** Data made by code or a model rather than collected from people. All of
this project's data is synthetic.

**τ²-bench (tau-bench).** An external benchmark with a telecom domain, a policy, tools and a
simulated customer. Run here through the project's own client; not comparable with
published scores.

**Temperature.** How much randomness the model uses in choosing each token. 0 here, so the
same request gives the same reply.

**Thinking mode.** Qwen3 writing out reasoning before its reply. The customer waits for it
and never sees it.

**Time to first token.** The wait from sending a request to the first token of the reply.
The target was 2 seconds at the 95th percentile.

**To regenerate.** A real figure that no saved output of a committed command gives yet.

**Token.** A word or part of a word: the unit a model reads and writes.

**Tool call.** The model's request to run a function, with its name and arguments.

**Trace.** A record of what a system did, step by step. Here made with OpenTelemetry.

**Voice terms.** *Speech-to-text* turns audio into text; *text-to-speech* reads text
aloud; *voice activity detection* finds when someone is speaking; *word error rate* is the
share of words a transcript gets wrong; *time to first audio* is the wait before the first
sound of a reply. ([Voice](concepts/voice.md))
