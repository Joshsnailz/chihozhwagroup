# Decision records

Each record is one decision: what was chosen, what else was on the table, the evidence, and what it costs. They are numbered in the order the decisions were made.

- [1. Call Ollama directly and parse tool calls in the client](0001-call-ollama-directly-parse-tool-calls-in-the-client.md)
- [2. Set the context length on every request and refuse truncation](0002-set-the-context-length-and-refuse-truncation.md)
- [3. Put stable text first so the prompt cache applies](0003-stable-text-first-for-the-prompt-cache.md)
- [4. Thinking off by default, and measured as its own change](0004-thinking-off-by-default.md)
- [5. One set of facts, templates for documents, a model only for question wording](0005-one-facts-file-templates-for-documents-a-model-for-wording.md)
- [6. Measure retrieval by coverage@5, not recall@5](0006-coverage-at-5-not-recall-at-5.md)
- [7. Keyword search first, and no vector database](0007-keyword-search-first-no-vector-database.md)
- [8. The model cannot confirm a change or choose the customer](0008-the-model-cannot-confirm-a-change-or-choose-the-customer.md)
- [9. Score by rule, checked against hand verdicts. The model judge did not pass.](0009-score-by-rule-checked-against-hand-verdicts.md)
- [10. One test per change on the full development set, corrected for six](0010-one-test-per-change-with-a-correction-for-six.md)
- [11. Hold out by product and policy, and log every exception](0011-hold-out-by-product-and-policy-and-log-every-exception.md)
- [12. Run the external benchmark through the project's own client](0012-tau-bench-through-the-projects-own-client.md)
- [13. A result counts only from a clean commit, with a record beside it](0013-a-result-counts-only-from-a-clean-commit.md)
- [14. PostgreSQL as the only database, with a clone for each evaluation run](0014-postgresql-only-with-a-clone-for-each-run.md)
- [15. The agent decides each step under a schema, and code owns the identity check, confirmations and what is said about a waiting change](0015-the-agent-decides-each-step-under-a-schema-and-code-owns-the-rest.md)
- [16. One agent, one harness: every evaluation run drives the agent the app serves](0016-one-agent-one-harness.md)
- [17. The reranker, and the final configuration: reranking in, thinking on and the strict prompt left out](0017-the-reranker-and-the-final-configuration.md)
- [18. Known data defects are kept, counted by rule, and every result is given both ways](0018-known-data-defects-kept-and-reported-both-ways.md)
- [19. The web app is a separate front end over the chat server's routes](0019-the-web-app-is-a-separate-front-end-over-the-chat-server.md)
