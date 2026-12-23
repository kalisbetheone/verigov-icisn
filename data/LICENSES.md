# Licenses of the VeriGov data bundle

This bundle is not covered by the MIT license of the VeriGov code. Each part keeps the terms of its source.

- `tracks/C/*`, `trackC_corpus.jsonl`, `live_l4/*`: derived from SQuAD 2.0 (Rajpurkar, Jia and Liang, ACL 2018),
  licensed CC BY-SA 4.0 (https://creativecommons.org/licenses/by-sa/4.0/). Our adaptations of this material
  (paraphrases, generated answers, splits) are released under CC BY-SA 4.0 as well.
- `tracks/P/*`: derived from PopQA (Mallen et al., ACL 2023), released in https://github.com/AlexTMallen/adaptive-retrieval
  under the MIT License, Copyright (c) 2023 Alex Mallen.
- `tracks/A/*`: derived from ComQA (Abujabal et al., NAACL-HLT 2019), distributed at http://qa.mpi-inf.mpg.de/comqa/;
  the terms of that distribution apply.
- Generated answers: produced with Qwen/Qwen3.5-9B (Apache-2.0).
- `embeddings/*`: computed with BAAI/bge-m3 (MIT), sentence-transformers/all-MiniLM-L6-v2 (Apache-2.0),
  BAAI/bge-small-en-v1.5 (MIT) and intfloat/e5-base-v2 (MIT).
- `latency/*`: our measurements.
