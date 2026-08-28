"""Class-imbalance resampling: moderate undersampling of the majority
class followed by SMOTE (falling back to random oversampling)."""
from collections import Counter

from imblearn.over_sampling import SMOTE, RandomOverSampler
from imblearn.under_sampling import RandomUnderSampler


def improved_resample(X, y, majority_class=2, majority_keep_frac=0.75, random_state=42):
    """
    Parameters
    ----------
    majority_class : label id treated as the majority class to undersample.
    majority_keep_frac : fraction of the majority class to keep (0.75 = drop 25%).
    """
    print("Original class distribution:", Counter(y))

    strat = dict(sorted(Counter(y).items()))
    if majority_class in strat:
        strat[majority_class] = int(strat[majority_class] * majority_keep_frac)

    under = RandomUnderSampler(sampling_strategy=strat, random_state=random_state)
    X_un, y_un = under.fit_resample(X, y)
    print("After undersampling:", Counter(y_un))

    try:
        smote = SMOTE(sampling_strategy="not majority", random_state=random_state, k_neighbors=3)
        X_res, y_res = smote.fit_resample(X_un, y_un)
        print("After SMOTE:", Counter(y_res))
    except Exception:
        print("SMOTE failed, using RandomOverSampler")
        max_class_size = max(Counter(y_un).values())
        strategy = {cls: min(count * 3, max_class_size) for cls, count in Counter(y_un).items()}
        ros = RandomOverSampler(sampling_strategy=strategy, random_state=random_state)
        X_res, y_res = ros.fit_resample(X_un, y_un)
        print("After oversampling:", Counter(y_res))

    print("=============== Resampling Done ===============")
    return X_res, y_res
