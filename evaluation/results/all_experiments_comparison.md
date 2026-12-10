| Config | Chunk Size | Overlap | Top-K | Chunks | Faithfulness | Relevancy | Precision | Recall | Correctness | Abstention | Avg Latency (s) | Avg Input Tokens |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| chunk256_ov10_k5 | 256 | 26 | 5 | 165 | 0.0000 | 0.5978 | 0.5625 | 0.0000 | 0.1326 | 100.00% | 1.11 | 1618 |
| chunk512_ov10_k3 | 512 | 51 | 3 | 97 | 0.6667 | 0.3845 | 0.2500 | 0.5000 | 0.7279 | 100.00% | 1.71 | 1574 |
| chunk512_ov10_k5_ablation | 512 | 51 | 5 | 97 | 0.6562 | 0.6858 | 0.5500 | 0.5000 | 0.4511 | 100.00% | 1.91 | 2561 |