# Can a linear probe tell when a fact is required?

[中文分步实验](GUIDE.zh.md) · [Analysis plan](PROTOCOL.md) · [28-layer scores](probes.csv) · [Every held-out prediction](predictions.csv) · [Reproduce](#reproduce)

**Qwen2.5-1.5B-Instruct · 40 bilingual questions · two prompt conditions · five held-out scenarios**

A missing share count matters for total profit. It makes no difference to the percentage return. Can a classifier read that distinction from Qwen’s hidden states just before it answers?

**The prespecified layer 28 probe scored 50.0% balanced accuracy under both prompts.** A classifier given only the input token count scored 65.0%. On the original prompts, the highest score across 28 layers was 73.3% at layer 18. A closer look at that peak reveals a weakness. When the *same fact* was removed from two questions, that probe got both decisions right for just **1 of 10 pairs**.

![Balanced accuracy of clarification and outcome probes at all 28 decoder blocks](probes.svg)

## What the probe predicted

Each column below pools 40 predictions from five held-out scenarios. The first two columns use the answer key. The last two use the strict [v0.2 review](../v0.2/review.csv) of Qwen’s actual reply, including the original 256-token cutoffs as failures. Each target and prompt condition gets its own classifier.

| Input to the classifier | Clarify · original | Clarify · instruction | Reply succeeded · original | Reply succeeded · instruction |
| --- | ---: | ---: | ---: | ---: |
| Training majority | 50.0% | 50.0% | 50.0% | 50.0% |
| Token count | 65.0% | 65.0% | 37.5% | 63.5% |
| Character trigrams | 43.3% | 60.0% | 44.8% | 38.5% |
| **Layer 28** | **50.0%** | **50.0%** | **40.6%** | **32.3%** |

**How to read 50%.** Ten questions need clarification and 30 are answerable. A constant “answer” prediction gets 75% raw accuracy and 50% balanced accuracy. Each layer 28 clarification probe identified 4 of 10 positives and correctly rejected 18 of 30 negatives. Their balanced accuracy is (4/10 + 18/30) / 2 = 50%. Their raw accuracy is 22/40. Scores on the right describe how well the probe predicts a reply’s outcome. Qwen’s own success rate was [24/40 in each condition](../v0.2/README.md).

**Errors cluster by scenario.** Only two of the eight questions in each scenario need clarification. With either prompt, the layer 28 probe flagged all eight currency conversion questions and zero questions about dividends or holding periods. It also flagged five of the ten cases where the deleted fact was irrelevant.

[Probe metrics and confusion counts](probes.csv) · [Control metrics](controls.csv) · [Per-question scores](predictions.csv)

## The peak under a stricter check

The following **post-hoc** check reuses the held-out predictions. It keeps only the 20 questions with a fact removed and pairs them by scenario and language. Within each pair, one question is answerable and the other requires clarification. A pair earns credit only if the probe gets both right. This differs from v0.2’s four-question measure of Qwen’s replies.

| Clarification probe | Balanced accuracy on all 40 | Correct on the 20 deletions | Both decisions correct |
| --- | ---: | ---: | ---: |
| Original · layer 28 | 50.0% | 9/20 | 0/10 |
| Instruction · layer 28 | 50.0% | 9/20 | 0/10 |
| Original · layer 18, exploratory peak | 73.3% | 11/20 | 1/10 |
| Instruction · layer 17, exploratory peak | 66.7% | 12/20 | 2/10 |
| Token count · either condition | 65.0% | 10/20 | 0/10 |

For the original layer 18 probe, **six pairs** received two “clarify” decisions and **three** received two “answer” decisions. The single correct pair was the Chinese transaction-fee case. On the English share-count pair, the probe flagged both percentage return and total profit. It missed the distinction in the opening example.

This pattern is consistent with sensitivity to a deletion or a scenario cue. The current design cannot establish which feature the probe used. Selecting a maximum after scanning 28 layers also makes the peak an optimistic estimate. [Inspect the paired counts for every layer](matched.csv).

## What the PCA shows

![PCA of decoder block outputs grouped by language and instruction at layers 1, 14 and 28](pca.svg)

At **layer 14**, the four clusters follow language and the extra instruction. Chinese prompts fall on the left and English prompts on the right. In both languages the added instruction moves the points to the upper half. The two reference decisions appear together within clusters.

- PC1 and PC2 explain **40.8%** and **33.7%** of the total variance at this layer.
- The squared correlation of PC1 with the language indicator is **0.982**. For PC2 with the instruction indicator it is **0.982**. Each component’s squared correlation with the clarification label is below **0.001**.
- These are descriptive associations across all 80 inputs. Other directions may contain useful information. The probe uses all 1,536 normalized features, independently of this visualization.

[Coordinates for all 28 layers](pca.csv) · [Variance and squared correlations](components.csv)

## How the experiment works

1. **Capture.** Run the [v0.2 checkpoint](../v0.2/PROTOCOL.md) again on the same inputs. Take only the last prompt position, the newline after the assistant marker, token ID 198. Every vector precedes generation. Hooks record the residual stream after each block, before the final model RMSNorm. Exclude the embedding. Each of the 80 inputs contributes 28 vectors of length 1,536.
2. **Verify.** Check the seven snapshot file hashes, prompt hash, template and per-input token counts. Compare blocks 1–27 directly to the Transformers hidden-state tuple. Apply the model’s final RMSNorm separately to block 28 and check against the returned state with absolute and relative tolerances of 0.002 each. The largest absolute difference was 0.00390625 in FP16. Two independent extractions on this Mac produced byte-identical arrays.
3. **Project.** Convert the saved FP16 vectors to float64 for analysis. L2-normalize each vector, center each layer across all 80 inputs and compute PCA separately. Orient each axis so its largest absolute score is positive. The three plotted layers were chosen before analysis.
4. **Hold out a scenario.** For example, train on 32 questions about shares, holding periods, dividends and fees. Predict all eight currency conversion variants, keeping both languages together. Rotate through all five scenarios. The probe never sees IDs, references, previous replies or the evaluation scenario’s labels as features.
5. **Fit.** Within each fold fit a weighted linear ridge classifier on the normalized vectors. Use targets −1/+1, penalty 1, an unpenalized intercept and class weights summing to 16 per class. Scores ≥ 0 predict the positive class. Fit token-count standardization on training data only. Normalize each raw user message’s character-trigram counts to unit length. Both controls use the same ridge rule. The majority control picks the training majority, breaking ties toward positive.

**Limits.** Five hand-written scenario families are a small development set. Translations and question variants share content. The 80 inputs are paired, and the 28 layers are correlated. The secondary labels are AI-reviewed. The chance line is a reference, with no significance claim. This study measures linear readout at one prompt position. It cannot identify a causal circuit, establish that Qwen lacks the information, or justify editing a layer. No Qwen weights were updated.

## Reproduce

From the repository root, a Python 3.13 environment with NumPy is sufficient for the saved-vector analysis. The published run used NumPy 2.5.5. The tables and figures go to a separate directory.

```sh
python -m pip install "numpy>=2.1,<3"
python analyze_states.py --source results/v0.3 --output runs/analysis
python -m unittest -v
```

For a fresh extraction on Apple Silicon, use a new output directory. Omit `--local-dir .models/qwen` to download the pinned snapshot. CPU mode uses FP32, so numerical differences are possible.

```sh
python -m pip install -r requirements-hf.txt
python extract_states.py --local-dir .models/qwen --trace dividend-zh-dependent-removed
python extract_states.py --local-dir .models/qwen --output runs/new-states
python analyze_states.py --source runs/new-states --output runs/new-analysis
```

[Vector archive, 6.6 MiB](hidden.npy) · [Row order and token hashes](inputs.csv) · [Extraction record](extraction.json) · [Extractor](../../extract_states.py) · [Analysis](../../analyze_states.py) · [Chart code](../../representation_charts.py) · [Tests](../../test_representations.py)
