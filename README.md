# Titanic Survival Prediction with scikit-learn

Predicting which passengers survived the Titanic, using Kaggle's "Titanic - Machine Learning from Disaster" competition. This is my first end-to-end machine learning project: baselines, exploratory analysis, feature engineering, a pipeline that cannot leak data, cross-validated model comparison, hyperparameter tuning, model explanation, error analysis, and a scored Kaggle submission.

| | |
|---|---|
| **Problem** | Binary classification: did a passenger survive (1) or not (0)? |
| **Data** | 891 labeled passengers (`train.csv`), 418 unlabeled passengers scored by Kaggle (`test.csv`) |
| **Metric** | Accuracy (Kaggle's metric for this competition) |
| **Best cross-validated accuracy** | **84.1%** (tuned random forest) |
| **Best Kaggle public score** | **0.77511** (logistic regression) |
| **Baselines to beat** | 61.6% ("everyone died") and 78.7% ("women survive, men die"), both on the training data |
| **Stack** | Python, pandas, NumPy, scikit-learn, matplotlib, seaborn, Jupyter |

---

## Table of contents

1. [Results at a glance](#results-at-a-glance)
2. [The data](#the-data)
3. [What drove survival](#what-drove-survival)
4. [Feature engineering](#feature-engineering)
5. [Method](#method)
6. [Model comparison](#model-comparison)
7. [Overfitting, seen directly](#overfitting-seen-directly)
8. [Beyond accuracy: the confusion matrix](#beyond-accuracy-the-confusion-matrix)
9. [Explaining the model](#explaining-the-model)
10. [Error analysis](#error-analysis)
11. [Kaggle submission](#kaggle-submission)
12. [Limitations](#limitations)
13. [Next steps](#next-steps)
14. [How to run](#how-to-run)
15. [Project structure](#project-structure)
16. [What I learned](#what-i-learned)

---

## Results at a glance

| Model | 5-fold CV accuracy | Spread (std) | Kaggle public score |
|---|---|---|---|
| Predict everyone died | 61.6% | | |
| Predict women survive, men die | 78.7% | | |
| Logistic regression | 83.3% | 0.008 | **0.77511** |
| Decision tree (max depth 4) | 81.7% | 0.020 | |
| Random forest (default) | 81.7% | 0.022 | |
| Gradient boosting (default) | 83.5% | 0.021 | |
| **Random forest (tuned)** | **84.1%** | | 0.77272 |

The baseline rows are accuracies on the 891 training passengers; the model rows are 5-fold cross-validated accuracies.

**The headline finding:** the tuned random forest had the best cross-validation score, but the simpler logistic regression scored slightly higher on Kaggle's hidden test set (0.77511 against 0.77272). On 418 test passengers, that is a difference of **exactly one passenger** (324 correct against 323). In other words, the two models are tied, and the simpler, more stable one is the better choice. Section [Kaggle submission](#kaggle-submission) explains why both scores are lower than cross-validation.

---

## The data

Kaggle provides 891 passengers with the outcome (`Survived`) and 418 without it. 342 of the 891 survived (38.4%).

| Column | Meaning | Used as |
|---|---|---|
| `Pclass` | Ticket class: 1, 2 or 3 | Categorical feature |
| `Name` | Full name, including a title (Mr, Mrs, Miss, Master...) | Source of the `Title` feature |
| `Sex` | male or female | Categorical feature |
| `Age` | Age in years | Numeric feature |
| `SibSp` | Siblings and spouses aboard | Combined into `FamilySize` |
| `Parch` | Parents and children aboard | Combined into `FamilySize` |
| `Ticket` | Ticket number | Not used (messy codes) |
| `Fare` | Ticket price (1912 pounds) | Numeric feature |
| `Cabin` | Cabin number | Source of the `HasCabin` feature |
| `Embarked` | Port: Cherbourg, Queenstown, Southampton | Categorical feature |

**Missing values and how each was handled:**

| Column | Missing in train | Missing in test | Decision |
|---|---|---|---|
| `Age` | 177 of 891 (20%) | 86 | Filled with the training median inside the pipeline |
| `Cabin` | 687 of 891 (77%) | 327 | Too sparse to use directly; replaced by `HasCabin` (recorded or not) |
| `Embarked` | 2 | 0 | Filled with the most common port (Southampton) |
| `Fare` | 0 | 1 | Filled with the training median; the pipeline handles gaps that never appeared in training |

---

## What drove survival

![Survival by sex and class](images/survival_by_sex_class.png)

| Group | Survival rate | Passengers |
|---|---|---|
| Women | 74.2% | 314 |
| Men | 18.9% | 577 |
| 1st class | 63.0% | 216 |
| 2nd class | 47.3% | 184 |
| 3rd class | 24.2% | 491 |

**Sex and class interact.** "Women and children first" really happened: 96.8% of first-class women and 92.1% of second-class women survived. But a third-class woman had only a coin-flip chance (50.0%), and second- and third-class men survived at almost the same low rate (15.7% and 13.5%). The effect of sex depends on class, which is why tree models and the `Title` feature help.

| | Women | Men |
|---|---|---|
| 1st class | 96.8% | 36.9% |
| 2nd class | 92.1% | 15.7% |
| 3rd class | 50.0% | 13.5% |

![Age distribution by outcome](images/age_distribution.png)

**Children were the only age group where most survived:** 58.0% of passengers aged 12 or under, against 35.6% for ages 18 to 30 and 22.7% over 60.

**Family size has a rise-then-fall pattern:** 30.4% for people traveling alone, 55% to 72% for families of 2 to 4, and very low for families of 5 or more (families of 8 and 11 had no survivors).

**Port of embarkation is a confounder, not a cause.** Cherbourg passengers survived more often (55.4% against 33.7% for Southampton), but 50.6% of Cherbourg passengers were in first class, against 19.7% of Southampton passengers. The port mostly reflects class.

---

## Feature engineering

All four features use only each passenger's own row, so they cannot leak information between passengers. One function, `add_features()`, is applied identically to `train.csv` and `test.csv`.

| Feature | Built from | Why it helps |
|---|---|---|
| `Title` | Extracted from `Name` with a regular expression; Mlle and Ms mapped to Miss, Mme to Mrs; titles with fewer than 10 people grouped as `Rare` | Combines sex, age and status in one word. **Master** was the title for boys: they survived at 57.5% against 15.7% for adult men, which `Sex` alone cannot show. It also identifies children whose `Age` is missing |
| `FamilySize` | `SibSp + Parch + 1` | One clear number instead of two |
| `IsAlone` | `FamilySize == 1` | Solo travelers survived at 30.4% against 50.6% for those with family |
| `HasCabin` | `Cabin` is recorded | A cabin was recorded for 81.5% of first-class passengers but only 2.4% of third class; survival was 66.7% with a record against 30.0% without |

| Title | Passengers (train) | Survival rate |
|---|---|---|
| Mr | 517 | 15.7% |
| Miss | 185 | 70.3% |
| Mrs | 126 | 79.4% |
| Master | 40 | 57.5% |
| Rare (Dr, Rev, Col, Major, Countess...) | 23 | 34.8% |

**Final feature set (9 columns):** `Age`, `Fare`, `FamilySize` (numeric); `Pclass`, `Sex`, `Embarked`, `Title` (categorical); `IsAlone`, `HasCabin` (binary).

---

## Method

### 1. A held-out validation set

The 891 passengers were split 80/20 into a training set (712) and a validation set (179), **stratified** so both keep the 38% survival rate (38.3% and 38.5%). The validation set was set aside before any modeling.

### 2. A leak-free preprocessing pipeline

```
ColumnTransformer
├── numeric  (Age, Fare, FamilySize)        → median imputation → standard scaling
├── categorical (Pclass, Sex, Embarked, Title) → most-frequent imputation → one-hot encoding
└── binary   (IsAlone, HasCabin)           → passed through
        ↓
   18 numeric columns, no gaps → model
```

Preprocessing and model live in one scikit-learn `Pipeline`. Every statistic (medians, means, categories) is learned **only from the data passed to `fit`**, then reused unchanged on validation and test data. This prevents data leakage: for example, missing ages in the validation set are filled with the median of the *training* passengers (28.5), never with a median that includes validation passengers. Inside cross-validation the pipeline is refit on each fold, so the protection holds there too.

`Pclass` is one-hot encoded rather than treated as a number, so the model does not assume class 2 is exactly halfway between classes 1 and 3. The encoder uses `handle_unknown="ignore"`, so categories seen only in the test set cannot crash it.

### 3. Fair model comparison

Four models were compared with **5-fold stratified cross-validation** on all 891 passengers, using the same folds for every model. Each passenger is used for validation exactly once, which gives a far more reliable estimate than one 179-row split.

### 4. Hyperparameter tuning

A grid search over 24 random forest settings (`n_estimators` 200 or 500; `max_depth` 4, 6, 8 or unlimited; `min_samples_leaf` 1, 3 or 5), each cross-validated 5 times (120 fits). Best: `max_depth=8`, `min_samples_leaf=1`, `n_estimators=500`, at **84.1%**.

### 5. Final models

The final models were refit on all 891 passengers before predicting the 418 test passengers.

---

## Model comparison

**Single validation split** (trained on 712, scored on 179):

| Model | Train accuracy | Validation accuracy |
|---|---|---|
| Logistic regression | 83.3% | **82.7%** |
| Decision tree (unlimited) | 98.7% | 78.8% |
| Random forest (default) | 98.7% | 79.3% |
| Gradient boosting (default) | 91.3% | 81.0% |
| Women-survive rule | | 77.7% |

**5-fold cross-validation** (all 891 passengers):

| Model | Mean | Std | Fold scores |
|---|---|---|---|
| Logistic regression | 83.3% | 0.008 | 0.838, 0.820, 0.831, 0.831, 0.843 |
| Decision tree (max depth 4) | 81.7% | 0.020 | 0.838, 0.820, 0.781, 0.815, 0.831 |
| Random forest (default) | 81.7% | 0.022 | 0.849, 0.803, 0.787, 0.831, 0.815 |
| Gradient boosting (default) | 83.5% | 0.021 | 0.866, 0.848, 0.803, 0.831, 0.826 |
| Random forest (tuned) | **84.1%** | | |

**Takeaways:**
- Every model beats the 78.7% women-survive rule; machine learning adds about 4 to 5 points.
- Logistic regression and gradient boosting are statistically tied, but logistic regression is by far the most **stable** (its fold scores range only from 0.820 to 0.843).
- The default random forest is held back by unlimited tree depth; limiting depth to 8 lifted it from 81.7% to 84.1%.

---

## Overfitting, seen directly

![Overfitting curve](images/overfitting_curve.png)

A decision tree was trained at every maximum depth from 1 to 15:

| Max depth | Train | Validation | Diagnosis |
|---|---|---|---|
| 1 | 78.5% | 77.1% | Underfitting: too simple |
| 3 | 83.1% | **83.2%** | Sweet spot |
| 8 | 91.7% | 77.1% | Overfitting |
| 15 | 97.2% | 78.2% | Memorizing individual passengers |

Training accuracy climbs toward 100% as the tree grows, while validation accuracy peaks at depth 3 and then stalls. The widening gap is overfitting: the deep tree memorizes noise instead of learning patterns. This is the bias-variance tradeoff in one picture. The zig-zag of the validation line also shows why one 179-row validation set is too noisy to choose a model from (one passenger changes accuracy by 0.56 points), which is why the final comparison uses cross-validation.

---

## Beyond accuracy: the confusion matrix

![Confusion matrix](images/confusion_matrix.png)

Logistic regression on the 179 validation passengers:

| | Predicted died | Predicted survived |
|---|---|---|
| **Actually died (110)** | 96 | 14 |
| **Actually survived (69)** | 17 | 52 |

| Class | Precision | Recall | F1 |
|---|---|---|---|
| Died | 85.0% | 87.3% | 86.1% |
| Survived | 78.8% | 75.4% | 77.0% |

The model recognizes non-survivors better than survivors: it finds 87.3% of those who died but only 75.4% of those who survived (it misses about 1 survivor in 4). Kaggle scores accuracy, so that is what I optimized; in a real rescue-priority setting, missing a survivor (a false negative) would cost more than a false alarm, and I would tune for higher recall instead.

---

## Explaining the model

### Logistic regression coefficients

![Coefficients](images/coefficients.png)

| Toward survived | Coefficient | Toward died | Coefficient |
|---|---|---|---|
| Title: Master | +1.25 | Title: Mr | -1.23 |
| Has cabin recorded | +1.02 | Sex: male | -0.77 |
| Sex: female | +0.83 | Class 3 | -0.69 |
| Title: Mrs | +0.58 | Family size | -0.64 |
| Class 1 | +0.56 | Title: Rare | -0.42 |

The model's logic matches the exploratory findings: being a boy or a woman raises the chance of survival; being an adult man, in third class, or in a large family lowers it. Two cautions: `Sex` and `Title` overlap (every Mr is male), so they share credit; and `FamilySize` gets a single straight-line effect, so logistic regression cannot capture the rise-then-fall pattern seen in the data.

### Permutation importance (random forest)

Accuracy drop on the validation set when each original column is randomly shuffled (20 repeats):

| Feature | Accuracy drop |
|---|---|
| Sex | 0.120 |
| Title | 0.051 |
| Fare | 0.035 |
| Age | 0.030 |
| Pclass | 0.027 |
| FamilySize | 0.010 |
| HasCabin | 0.004 |
| Embarked | -0.004 |
| IsAlone | -0.010 |

`Sex` dominates; shuffling it costs 12 points of accuracy. `Embarked` and `IsAlone` show slightly negative values, meaning the model barely uses them (the small negatives are random noise).

---

## Error analysis

Logistic regression made 31 mistakes on the 179 validation passengers (14 false positives, 17 false negatives):

| Group | Mistakes | Direction |
|---|---|---|
| Women, 3rd class | 9 | All died; the model predicted survived |
| Women, 1st and 2nd class | 2 | Both died; predicted survived |
| Men, 1st class | 11 | 8 survived (predicted died), 3 died (predicted survived) |
| Men, 2nd and 3rd class | 9 | All survived; predicted died |

**Every female mistake is a woman who died, and every 2nd- and 3rd-class male mistake is a man who survived.** The model is, in effect, a refined version of "women and children first", and it fails on exactly the people who broke that rule. Third-class women are the hardest group: they survived only 50% of the time, and no column separates the ones who did from the ones who did not.

Some outcomes are simply not in the data. Example: a 2-year-old girl traveling first class on a 151.55-pound ticket. Everything about her points to survival, and the model gave her a 94% chance, but she died. Where passengers were on the ship and which lifeboat they reached are not recorded, so no honest model can reach 100% on this problem.

---

## Kaggle submission

![Kaggle submissions](images/kaggle_score.png)

| File | Model | Predicted survival rate | Kaggle public score |
|---|---|---|---|
| `submission_logreg.csv` | Logistic regression | 39.7% | **0.77511** (324 of 418 correct) |
| `submission.csv` | Tuned random forest | 35.2% | 0.77272 (323 of 418 correct) |

The two models agree on 91.1% of test passengers.

**Why the Kaggle scores are lower than cross-validation (about 0.775 against 0.83 to 0.84):**
- **The tuned score is optimistic.** I chose the best of 24 settings using the same folds that produced the 84.1%, so some luck is built in (see Limitations).
- **The test set is a different, small sample.** On 418 passengers, one prediction moves the score by 0.24 points.
- **Cross-validation folds share passengers' families and ticket groups with the training folds**, which can make within-dataset scores look better than scores on a fresh sample.

**Why logistic regression won on Kaggle:** with 891 training rows, the simpler model generalizes as well as the complex one and is less sensitive to the particular sample. The one-passenger difference is noise, not proof that either model is better, but it supports the conclusion from cross-validation: **a simple, stable model that ties a complex one is the better choice.**

I did not repeatedly resubmit variations to climb the leaderboard; doing so overfits the public test set. Leaderboard scores near 100% on this competition come from looking up historical passenger lists, not from modeling.

---

## Limitations

- **Small dataset.** 891 labeled rows make every score noisy; differences under about 1 to 2 points are not meaningful.
- **Optimistic tuned score.** The 84.1% was measured on the same folds used to choose the settings. Nested cross-validation would give an unbiased estimate.
- **Simple age imputation.** Missing ages are filled with one overall median; a median per title (Master about 3.5, Mr 30) would be more realistic.
- **Unused information.** `Ticket` (shared tickets identify groups traveling together) and the deck letter in `Cabin` were not used.
- **Accuracy only.** The model was optimized for Kaggle's metric; other uses would call for different trade-offs between precision and recall.

---

## Next steps

- Nested cross-validation for an unbiased estimate of the tuned model.
- Per-title age imputation inside the pipeline (a custom transformer).
- Ticket-group size and deck-letter features, aimed at the third-class women the model gets wrong.
- XGBoost or LightGBM, compared with the current models under the same cross-validation.
- Choose the probability threshold with a precision-recall curve instead of the default 0.5.
- A small Streamlit app where someone enters passenger details and sees the predicted survival chance.

---

## How to run

```bash
git clone https://github.com/RupeshReddy672/titanic-survival.git
cd titanic-survival

python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

jupyter notebook titanic.ipynb
```

Then choose **Kernel → Restart & Run All**. Every random step uses `random_state=42`, so the results reproduce exactly (with scikit-learn 1.9; older versions may differ in the third decimal). The notebook writes the charts to `images/` and the two submission files to the project folder.

---

## Project structure

```
titanic-survival/
├── data/
│   ├── train.csv                  # 891 labeled passengers (Kaggle)
│   ├── test.csv                   # 418 unlabeled passengers (Kaggle)
│   └── gender_submission.csv      # Kaggle's example submission
├── images/
│   ├── survival_by_sex_class.png
│   ├── age_distribution.png
│   ├── overfitting_curve.png
│   ├── confusion_matrix.png
│   ├── coefficients.png
│   └── kaggle_score.png
├── titanic.ipynb                  # the full analysis, top to bottom
├── submission.csv                 # tuned random forest (Kaggle 0.77272)
├── submission_logreg.csv          # logistic regression (Kaggle 0.77511)
├── requirements.txt
├── .gitignore
└── README.md
```

---

## What I learned

- **Always start with a baseline.** A one-line rule (women survive) scored 78.7%; without it, an 80% model would have looked impressive.
- **Pipelines prevent data leakage** and guarantee that training, validation and test data get identical preprocessing.
- **Overfitting is visible:** a perfect training score (98.7%) with a mediocre validation score (78.8%) is a warning, not an achievement.
- **One validation split is noisy; cross-validation is the fair comparison.**
- **Cross-validation scores can still be optimistic** when the same folds are used for tuning, and leaderboard scores on a new sample are usually lower.
- **Simple models deserve respect.** Logistic regression tied the tuned random forest in cross-validation and beat it on Kaggle by one passenger.
- **Accuracy hides which mistakes a model makes;** precision, recall and error analysis show where it fails and why.
- **Feature engineering beats algorithm-hopping:** the `Title` feature gave every model information about boys and marital status that `Sex` alone could not.

---

## Data credit

Data from the Kaggle competition [Titanic - Machine Learning from Disaster](https://www.kaggle.com/competitions/titanic), used under the competition's rules.

**Author:** Rupesh Reddy Loka · [LinkedIn](https://www.linkedin.com/in/rupesh-reddy-loka/) · [GitHub](https://github.com/RupeshReddy672)
