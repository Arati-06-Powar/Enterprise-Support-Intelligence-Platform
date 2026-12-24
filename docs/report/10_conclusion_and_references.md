# Chapter 10: Conclusion and References

## 10.1 Conclusion

This project designed, built, secured, evaluated, and containerized an **Enterprise Support Intelligence Platform** tailored for internal IT and HR operations. Rather than stitching together fragile prompts, the architecture combines:
- **Deterministic SQL Governance** (pre-retrieval document ACLs, PostgreSQL `pgvector` HNSW + `GIN` full-text search merged via RRF, and `CrossEncoder` reranking reaching `0.9806` Recall@5 and `0.9693` MRR on frozen TEST),
- **Single-Graph Orchestration** (LangGraph `StateGraph` with durable `PostgresSaver` human-in-the-loop approvals, `1.0000` citation precision on non-abstained answers, and `0` unauthorized retrievals),
- **Fast Classical Ticket ML** (`LogisticRegression` achieving `0.9715` category macro F1 and calibrated `LinearSVC` achieving `0.8129` priority macro F1 on held-out synthetic tickets at `< 0.3 ms` per ticket), and
- **Full-Stack Deployment & Honest Verification** (React + Vite Nginx frontend, FastAPI backend, GitHub Actions CI, `60/61` backend tests passing with `1` opt-in live test skipped, `4/4` frontend tests passing, and transparent root-cause analysis of the `41.75%` false-abstain trade-off).

---

## 10.2 References

1. Lewis, P., Perez, E., Piktus, A., et al. (2020). *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*. Advances in Neural Information Processing Systems (NeurIPS). `[VERIFY]`
2. Reimers, N., & Gurevych, I. (2019). *Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks*. Proceedings of EMNLP-IJCNLP. `[VERIFY]`
3. Malkov, Y. A., & Yashunin, D. A. (2018). *Efficient and Robust Approximate Nearest Neighbor Search Using Hierarchical Navigable Small World Graphs*. IEEE Transactions on Pattern Analysis and Machine Intelligence (TPAMI). `[VERIFY]`
4. Cormack, G. V., Clarke, C. L. A., & Buettcher, S. (2009). *Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods*. Proceedings of ACM SIGIR. `[VERIFY]`
5. Nogueira, R., & Cho, K. (2019). *Passage Re-ranking with BERT* / Sentence-Transformers Cross-Encoder (`ms-marco-MiniLM-L-6-v2`). `[VERIFY]`
6. Es, S., James, J., Espinosa-Anke, L., & Schockaert, S. (2023). *Ragas: Automated Evaluation of Retrieval Augmented Generation*. arXiv:2309.15217. `[VERIFY]`
7. LangChain Inc. *LangGraph Documentation: Stateful Agent Workflows and Human-in-the-Loop Persistence (`PostgresSaver`)*. https://langchain-ai.github.io/langgraph/ `[VERIFY]`
8. Ankane / pgvector Contributors. *pgvector: Open-source vector similarity search for PostgreSQL*. https://github.com/pgvector/pgvector `[VERIFY]`
9. Pedregosa, F., et al. (2011). *Scikit-learn: Machine Learning in Python*. Journal of Machine Learning Research (JMLR). `[VERIFY]`
10. Chen, T., & Guestrin, C. (2016). *XGBoost: A Scalable Tree Boosting System*. Proceedings of ACM SIGKDD. `[VERIFY]`
11. Zaharia, M., et al. (2018). *Accelerating the Machine Learning Lifecycle with MLflow*. IEEE Data Engineering Bulletin. `[VERIFY]`
12. OWASP Foundation. *OWASP Top 10 for Large Language Model Applications*. https://owasp.org/www-project-top-10-for-large-language-models/ `[VERIFY]`
