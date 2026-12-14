# Q-BIT

**Q-BIT: Breaking the Broad-Retrieval Shortcut in Search-Agent Reinforcement Learning via Observation Bottlenecks**  
East China Normal University

Liang Shan\*, Guoqing Wang\*, Wen Wu†, Jingqi Huang, Zhuo Wang, Qingshan Liu, Liang He  
\* Equal contribution · † Corresponding author

[Motivation](#motivation) · [How it works](#how-it-works) · [Installation](#installation) · [Data Preparation](#data-preparation) · [Results](#results) · [Citation](#citation) · [Acknowledgments](#acknowledgments)

## Motivation

**If two queries lead to the same correct answer, how can a search agent learn which query to use?**

In this HotpotQA example, the agent has identified Barry Bonds and needs to find the network that aired his reality show. Searching for `Barry Bonds` puts the article about the show, *Bonds on Bonds*, at **rank 16**. Adding the television-show clue brings that same article to **rank 1**.

<p align="center">
  <a href="assets/example.png"><img src="assets/example.png" width="300" alt="HotpotQA example. The broad query ranks Bonds on Bonds sixteenth and the more specific query ranks it first. Both receive a final-answer reward of 1."></a>
</p>

With all 16 documents in view, a strong reader can find the answer in either list. **Both queries earn a reward of 1.** With just the first result, the broad query gives the reader a biography, while the specific query gives it the article about the show.

This is the **broad-retrieval shortcut**. When both answers are correct, the final-answer reward gives no extra credit for finding the evidence earlier. The agent can learn to rely on the reader to sift through a long list.

**Query Bottleneck Intervention Training (Q-BIT)** varies how many top-ranked documents the agent can see during training. Evidence at rank 1 survives every bandwidth in this example. Evidence at rank 16 survives only at full bandwidth. Q-BIT measures how much the visible evidence helps predict the correct answer and assigns that credit to the query that retrieved it.

## How it works

1. **Limit what the agent sees.** After the agent issues a query, sample a bandwidth $B$. Keep the top $B$ documents in retrieval order, place them in randomly selected slots, and fill the remaining slots with distractors. The agent uses this observation for its next decision.
2. **Measure the value of the evidence.** A frozen evaluator scores the gold answer twice. The first context contains the retrieved documents in their assigned slots. The second replaces those documents with matched fillers. The difference in mean log-likelihood gives the query utility.
3. **Assign credit to the query.** Accumulate utility over the remaining search steps and normalize returns across active rollouts at the same step. Add the resulting advantage to the corresponding query tokens. All policy-generated tokens still receive the final-answer advantage.
4. **Adapt the bandwidth.** After a uniform warm-up, the scheduler samples difficult bandwidths more often. It uses calibrated utility scores for scheduling and raw utilities for query returns.

## Installation

## Data Preparation

The training and evaluation datasets released by
[Search-R1](https://github.com/PeterGriffinJin/Search-R1)
are available on
[Hugging Face](https://huggingface.co/datasets/PeterJinGo/nq_hotpotqa_train).

We also provide a more comprehensive collection of the seven
benchmarks on [Google Drive](https://drive.google.com/drive/folders/19MbhG0QyiWMdqaTDx5F_kyR-GMzdaRJD),
organized by dataset and split. Additional train or test sets will be
released in the same folder as they become available.

## Results

With 16 visible documents per search and up to five search turns, Q-BIT ranks first on **six of seven benchmarks**. The table reports end-to-end exact match (EM, %). Each benchmark contributes equally to the **52.53** macro-average.

<div align="center">

| <sub>Method</sub> | <sub>NQ</sub> | <sub>HotpotQA</sub> | <sub>TriviaQA</sub> | <sub>2Wiki</sub> | <sub>MuSiQue</sub> | <sub>Bamboogle</sub> | <sub>PopQA</sub> | <sub>Average</sub> |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| <sub>Base (CoT)</sub> | <sub>15.14</sub> | <sub>13.77</sub> | <sub>37.10</sub> | <sub>19.00</sub> | <sub>5.82</sub> | <sub>11.20</sub> | <sub>14.60</sub> | <sub>16.66</sub> |
| <sub>CoT+RAG</sub> | <sub>39.25</sub> | <sub>27.15</sub> | <sub>60.52</sub> | <sub>24.28</sub> | <sub>9.17</sub> | <sub>14.80</sub> | <sub>45.63</sub> | <sub>31.54</sub> |
| <sub>Search-o1</sub> | <sub>34.57</sub> | <sub>32.11</sub> | <sub>59.42</sub> | <sub>38.32</sub> | <sub>13.66</sub> | <sub>46.40</sub> | <sub>43.27</sub> | <sub>38.25</sub> |
| <sub>Search-R1</sub> | <sub>42.74</sub> | <sub>50.39</sub> | <sub>59.06</sub> | <sub>40.71</sub> | <sub>21.45</sub> | <sub>54.40</sub> | <sub>42.69</sub> | <sub>44.49</sub> |
| <sub>R1-Searcher</sub> | <sub>39.85</sub> | <sub>44.68</sub> | <sub>59.88</sub> | <sub>44.83</sub> | <sub>19.51</sub> | <sub>60.00</sub> | <sub>48.43</sub> | <sub>45.31</sub> |
| <sub>TR-GRPO</sub> | <sub>44.84</sub> | <sub>47.30</sub> | <sub>62.28</sub> | <sub>39.49</sub> | <sub>16.28</sub> | <sub>47.60</sub> | <sub>46.29</sub> | <sub>43.44</sub> |
| <sub>GiGPO</sub> | <sub>46.20</sub> | <sub>43.68</sub> | <sub>64.21</sub> | <sub>46.08</sub> | <sub>19.74</sub> | <sub>**64.00**</sub> | <sub>43.55</sub> | <sub>46.78</sub> |
| <sub>IGPO</sub> | <sub>51.05</sub> | <sub>50.10</sub> | <sub>65.25</sub> | <sub>50.23</sub> | <sub>21.20</sub> | <sub>61.60</sub> | <sub>46.38</sub> | <sub>49.40</sub> |
| <sub>IG-Search</sub> | <sub>51.22</sub> | <sub>50.04</sub> | <sub>72.26</sub> | <sub>48.91</sub> | <sub>23.24</sub> | <sub>57.40</sub> | <sub>49.32</sub> | <sub>50.34</sub> |
| <sub>**Q-BIT**</sub> | <sub>**52.77**</sub> | <sub>**51.49**</sub> | <sub>**74.41**</sub> | <sub>**50.62**</sub> | <sub>**23.89**</sub> | <sub>62.40</sub> | <sub>**52.10**</sub> | <sub>**52.53**</sub> |

</div>

## Citation

Stay tuned for the arXiv preprint and BibTeX entry!

## Acknowledgments

We thank the teams behind [Search-R1](https://github.com/PeterGriffinJin/Search-R1), [GiGPO](https://github.com/langfengQ/verl-agent), and [IGPO](https://github.com/GuoqingWang1/IGPO) for sharing their implementations. Their work helped us develop Q-BIT.

## License

The Apache License 2.0 in [LICENSE](LICENSE) applies to the original Q-BIT source code. Third-party components retain their respective licenses and attribution notices. See [NOTICE](NOTICE) for upstream credits.

The code license does not grant rights to the paper, datasets, retrieval corpus or model weights. Consult the terms provided with each resource.
