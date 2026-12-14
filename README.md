# Q-BIT

**Q-BIT: Breaking the Broad-Retrieval Shortcut in Search-Agent Reinforcement Learning via Observation Bottlenecks**  
East China Normal University

Liang Shan\*, Guoqing Wang\*, Wen Wu†, Jingqi Huang, Zhuo Wang, Qingshan Liu, Liang He  
\* Equal contribution · † Corresponding author

[Motivation](#motivation) · [How it works](#how-it-works) · [Results](#results) · [Citation](#citation) · [Acknowledgments](#acknowledgments)

## Motivation

**If two queries lead to the same correct answer, how can a search agent learn which query to use?**

In this HotpotQA example, the agent has identified Barry Bonds and needs to find the network that aired his reality show. Searching for `Barry Bonds` puts the article about the show, *Bonds on Bonds*, at **rank 16**. Adding the television-show clue brings that same article to **rank 1**.

<p align="center">
  <img src="assets/example.png" width="660" alt="HotpotQA example. The broad query ranks Bonds on Bonds sixteenth and the more specific query ranks it first. Both receive a final-answer reward of 1.">
</p>

With all 16 documents in view, a strong reader can find the answer in either list. **Both queries earn a reward of 1.** With just the first result, the broad query gives the reader a biography, while the specific query gives it the article about the show.

This is the **broad-retrieval shortcut**. When both answers are correct, the final-answer reward gives no extra credit for finding the evidence earlier. The agent can learn to rely on the reader to sift through a long list.

**Query Bottleneck Intervention Training (Q-BIT)** varies how many top-ranked documents the agent can see during training. Evidence at rank 1 survives every bandwidth in this example. Evidence at rank 16 survives only at full bandwidth. Q-BIT measures how much the visible evidence helps predict the correct answer and assigns that credit to the query that retrieved it.

## How it works

1. **Limit what the agent sees.** After the agent issues a query, sample a bandwidth $B$. Keep the top $B$ documents in retrieval order, place them in randomly selected slots, and fill the remaining slots with distractors. The agent uses this observation for its next decision.
2. **Measure the value of the evidence.** A frozen evaluator scores the gold answer twice. The first context contains the retrieved documents in their assigned slots. The second replaces those documents with matched fillers. The difference in mean log-likelihood gives the query utility.
3. **Assign credit to the query.** Accumulate utility over the remaining search steps and normalize returns across active rollouts at the same step. Add the resulting advantage to the corresponding query tokens. All policy-generated tokens still receive the final-answer advantage.
4. **Adapt the bandwidth.** After a uniform warm-up, the scheduler samples difficult bandwidths more often. It uses calibrated utility scores for scheduling and raw utilities for query returns.

## Results

With 16 visible documents per search and up to five search turns, Q-BIT ranks first on **six of seven benchmarks**. The table reports end-to-end exact match (EM, %). Each benchmark contributes equally to the **52.53** macro-average.

| Method | NQ | HotpotQA | TriviaQA | 2Wiki | MuSiQue | Bamboogle | PopQA | Average |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base (CoT) | 15.14 | 13.77 | 37.10 | 19.00 | 5.82 | 11.20 | 14.60 | 16.66 |
| CoT+RAG | 39.25 | 27.15 | 60.52 | 24.28 | 9.17 | 14.80 | 45.63 | 31.54 |
| Search-o1 | 34.57 | 32.11 | 59.42 | 38.32 | 13.66 | 46.40 | 43.27 | 38.25 |
| Search-R1 | 42.74 | 50.39 | 59.06 | 40.71 | 21.45 | 54.40 | 42.69 | 44.49 |
| R1-Searcher | 39.85 | 44.68 | 59.88 | 44.83 | 19.51 | 60.00 | 48.43 | 45.31 |
| TR-GRPO | 44.84 | 47.30 | 62.28 | 39.49 | 16.28 | 47.60 | 46.29 | 43.44 |
| GiGPO | 46.20 | 43.68 | 64.21 | 46.08 | 19.74 | **64.00** | 43.55 | 46.78 |
| IGPO | 51.05 | 50.10 | 65.25 | 50.23 | 21.20 | 61.60 | 46.38 | 49.40 |
| IG-Search | 51.22 | 50.04 | 72.26 | 48.91 | 23.24 | 57.40 | 49.32 | 50.34 |
| **Q-BIT** | **52.77** | **51.49** | **74.41** | **50.62** | **23.89** | 62.40 | **52.10** | **52.53** |

## Citation

Stay tuned for the arXiv preprint and BibTeX entry!

## Acknowledgments

We thank the teams behind [Search-R1](https://github.com/PeterGriffinJin/Search-R1), [GiGPO](https://github.com/langfengQ/verl-agent), and [IGPO](https://github.com/GuoqingWang1/IGPO) for sharing their implementations. Their work helped us develop Q-BIT.

## License

The Apache License 2.0 in [LICENSE](LICENSE) applies to the original Q-BIT source code. Third-party components retain their respective licenses and attribution notices. See [NOTICE](NOTICE) for upstream credits.

The code license does not grant rights to the paper, datasets, retrieval corpus or model weights. Consult the terms provided with each resource.
