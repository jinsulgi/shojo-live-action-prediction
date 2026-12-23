# Are shōjo live-action adaptations predictable?

Some shōjo manga (comics aimed at a young female audience) get a live-action film or series, most don't. Can their public metadata (popularity, score, length, genres, themes) predict which ones do? I built the dataset from the MyAnimeList API, annotated it by hand and compared a logistic regression, a LASSO and a neural network.

Short answer: the simple logistic regression does best, but no clear "adaptation formula" emerges.

## Why this question

Shōjo manga has long been studied less than its male-targeted counterpart, shōnen, and mostly through a few 1970s classics. Meanwhile fans are pushing publishers to look beyond high-school romances (for example with the French hashtag #LibérezLesShojo). Live-action adaptations are a good way to see what the industry actually picks.

## Data

- **Scraping**: the [Jikan API](https://jikan.moe/) (an unofficial MyAnimeList API) for the most followed shōjo titles, with their score, popularity, number of members and favourites, volumes, chapters, status, start year, authors, genres and themes.
- **Manual annotation**: I checked for each title whether a live-action adaptation exists, and filled in missing volumes, chapters and start years by hand.
- **Result**: **991 titles**, of which **104 (10.5%) have a live-action adaptation**.

![Number of titles with and without a live-action adaptation](figures/live-action-status.png)

## Method

**Feature engineering**
- One-hot encoding of genres and themes (several tags per manga).
- 13 new features: whether the series is long (more than 10 volumes), finished or old, indicators of score and popularity, and scaled numeric variables (popularity, members, number of ratings, favourites…).

**Models**
- Training set (75%) and test set (25%).
- Hyperparameters chosen by grid search with 5-fold cross-validation.
- The classes are very unbalanced, so models are compared with the **F1 score** rather than accuracy, to focus on finding the adaptations.

## Results

| Model | F1 train | F1 test |
|---|---|---|
| **Logistic regression** | 0.509 | **0.311** |
| LASSO logistic regression (L1, C = 10) | 0.371 | 0.154 |
| Neural network (MLP, 16 hidden neurons) | 0.740 | 0.279 |

![Learning curve and confusion matrix of the logistic regression](figures/logistic-regression-learning-curve-confusion-matrix.png)

- **The logistic regression is the best model.** It overfits a little, but it generalises better than the others. On the test set it finds 7 of the 29 adaptations.
- **The LASSO does worse**: its strict feature selection removes information the model needs.
- **The neural network overfits heavily**: it almost memorises the training set but does not do better on new titles. The dataset is too small for it.

![Loss curve, confusion matrix and learning curve of the neural network](figures/neural-network-loss-confusion-learning.png)

## Conclusion

A more complex model did not predict better. Popularity and score matter, but they do not explain everything: adaptation decisions probably depend on things public metadata does not show, such as financial or strategic choices.

## Files

| File | Content |
|---|---|
| `Shojo_Live_Action_Analysis.ipynb` | Scraping, annotation, feature engineering, models and plots |
| `dataset_shojo_mangas_v2.csv` | The 991 scraped and hand-annotated titles |
| `Are_Shojo_s_Live_Action_Adaptations_All_the_Same.pdf` | Written report (English) |

## Run it

```bash
pip install pandas numpy matplotlib seaborn requests beautifulsoup4 scikit-learn jupyter
jupyter notebook Shojo_Live_Action_Analysis.ipynb
```

The dataset is included, so the scraping cells do not need to be run again.

*Project carried out in autumn 2025.*
