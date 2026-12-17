# Airline Customer Feedback Classification

Could an airline use a sentiment classifier to decide which messages to review first? A balanced linear support vector machine caught **89.98% of complaints** on the held-out set. I would use it to prioritize human review and keep the full inbox visible.

## Results

| Held-out metric | Always predict negative | Linear SVM |
| --- | ---: | ---: |
| Accuracy | 63.16% | 80.56% |
| Macro F1 | 0.2581 | 0.7460 |
| Negative recall | 100% | 89.98% |
| Negative precision | 63.16% | 85.77% |

The baseline flags every message, which gives reviewers no way to prioritize. The SVM missed 184 of 1,836 complaints and flagged 199 of 655 neutral tweets. The recall target was 90%, so the model fell just short.

## Evaluation design

I normalized URLs, usernames and case, then grouped messages by normalized text before splitting. This kept duplicates together during both holdout evaluation and five-fold cross-validation.

I combined TF-IDF text features with one-hot airline indicators and compared logistic regression with a linear SVM. The search evaluated 24 combinations of classifier, regularization, class weights and word sequences using macro F1.

The split measures performance on unseen text from the same dataset. A chronological test would help assess how the model handles new events or changes in language.

[CS 307 airline tweets dataset](https://lab.cs307.org/tweets/) · Python, pandas, scikit-learn
