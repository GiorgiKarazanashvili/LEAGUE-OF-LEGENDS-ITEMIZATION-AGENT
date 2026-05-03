# League of Legends Itemization Agent

A neural network that predicts optimal item builds in League of Legends based on matchup context. Given a player's champion, lane opponent, role, rank, and primary rune, the model outputs a probability distribution over 219 items. Trained on 62,580 Diamond+ ranked matchups from Riot Games' API.

**Course:** CS 672 Neural Networks, UMass Boston

## Results

The best model achieved **55.91% top-6 accuracy** (approximately 3.4 out of 6 items correct) and **90.75% top-24 accuracy**, demonstrating that the model ranks correct items highly even when exact predictions miss.

Correctly predicting ~3 out of 6 items is a strong result: in League of Legends, the first items in a build are primarily driven by pre-match context (champion, opponent, lane, runes), which is exactly what the model has access to. The remaining items are adapted to late-game state (gold leads, team performance, objectives) -- information the model intentionally does not use.

![Top-K Accuracy](plots/plot2_topk_accuracy.png)

Ablation studies revealed that rune selection contributes more predictive power (+1.06%) than win condition (+0.12%), suggesting that playstyle indicators matter more than outcome-based features for itemization.

![Ablation Study](plots/plot2_ablation.png)

## Approach

The problem is framed as multi-label classification: given pre-game context, predict which 6 items (out of 219) a skilled player would build.

**Input features (90 dimensions total):**
- Champion and opponent: learned embeddings (dim=32 each), allowing the model to capture playstyle similarities
- Role: one-hot encoded (5 dims)
- Rank: one-hot encoded (4 dims: Diamond, Master, Grandmaster, Challenger)
- Primary rune: learned embedding (dim=16)
- Win: binary feature

**Architecture:** Concatenated input passes through two fully connected layers (128 neurons each) with ReLU activation and 20% dropout, outputting 219 sigmoid activations. Trained with binary cross-entropy loss and Adam optimizer (lr=0.001), early stopping at 60 epochs (patience=10).

![Training Loss](plots/plot1_loss_curve_60Epoch.png)

**Data:** 62,580 Diamond+ ranked matches from Kaggle (sourced via Riot Games API), covering 172 champions, 219 items, and 16 primary runes. Split 70/15/15 stratified by position.

## Project Structure

```
Code/          # Jupyter notebooks and Python scripts
plots/         # Training curves, ablation study, top-K accuracy
lol_model_best.pt  # Trained model weights
```

Full report: [CS672_League of Legends Itemization Agent_Giorgi Karazanashvili.pdf](CS672_League%20of%20Legends%20Itemization%20Agent_Giorgi%20Karazanashvili.pdf)

## Tech

Python, PyTorch, pandas, scikit-learn, matplotlib

## License

MIT
