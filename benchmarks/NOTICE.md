# Attribution

The benchmark task data fetched by `python -m shardeval.benchmark fetch`
comes from **microsoft/lost_in_conversation**, the research artifact for
"LLMs Get Lost In Multi-Turn Conversation" (arXiv:2505.06120), used
under its MIT license. The data is not vendored in this repository; it
is downloaded from the upstream repository at a pinned commit and
verified by SHA-256 (see README.md in this directory).

ShardEval is not affiliated with the paper's authors or Microsoft.
Recap-before-answer is the upstream authors' mitigation
(`simulator_recap.py`); ShardEval's contribution is the
bring-your-own-evals paired runner and CI gate.
