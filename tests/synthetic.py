"""Small synthetic frames with the real PhiUSIIL columns (tests only; the numbers mean nothing)."""

import numpy as np
import pandas as pd

NUMERIC = [
    "URLLength",
    "DomainLength",
    "IsDomainIP",
    "URLSimilarityIndex",
    "CharContinuationRate",
    "TLDLegitimateProb",
    "URLCharProb",
    "TLDLength",
    "NoOfSubDomain",
    "HasObfuscation",
    "NoOfObfuscatedChar",
    "ObfuscationRatio",
    "NoOfLettersInURL",
    "LetterRatioInURL",
    "NoOfDegitsInURL",
    "DegitRatioInURL",
    "NoOfEqualsInURL",
    "NoOfQMarkInURL",
    "NoOfAmpersandInURL",
    "NoOfOtherSpecialCharsInURL",
    "SpacialCharRatioInURL",
    "IsHTTPS",
    "LineOfCode",
    "LargestLineLength",
    "HasTitle",
    "DomainTitleMatchScore",
    "URLTitleMatchScore",
    "HasFavicon",
    "Robots",
    "IsResponsive",
    "NoOfURLRedirect",
    "NoOfSelfRedirect",
    "HasDescription",
    "NoOfPopup",
    "NoOfiFrame",
    "HasExternalFormSubmit",
    "HasSocialNet",
    "HasSubmitButton",
    "HasHiddenFields",
    "HasPasswordField",
    "Bank",
    "Pay",
    "Crypto",
    "HasCopyrightInfo",
    "NoOfImage",
    "NoOfCSS",
    "NoOfJS",
    "NoOfSelfRef",
    "NoOfEmptyRef",
    "NoOfExternalRef",
]
CATEGORICAL = ["TLD"]
TEXT_COLUMNS = ["FILENAME", "URL", "Domain", "Title"]

BINARY = [c for c in NUMERIC if c.startswith(("Is", "Has")) or c in ("Robots", "Bank", "Pay", "Crypto")]


def make_frame(n=1200, seed=0):
    rng = np.random.default_rng(seed)
    label = (rng.random(n) < 0.57).astype(int)  # 1 = legitimate, 0 = phishing
    d = {}
    for c in NUMERIC:
        d[c] = np.round(rng.gamma(2.0, 10.0, n), 3)
    for c in BINARY:
        d[c] = rng.integers(0, 2, n)
    # a few features that carry the signal, like in the real data
    d["URLSimilarityIndex"] = np.where(label == 1, rng.uniform(70, 100, n), rng.uniform(0, 75, n)).round(3)
    d["LineOfCode"] = np.where(label == 1, rng.gamma(3, 800, n), rng.gamma(2, 200, n)).round()
    d["IsHTTPS"] = np.where(label == 1, rng.random(n) < 0.9, rng.random(n) < 0.4).astype(int)
    d["TLD"] = rng.choice(["com", "org", "net", "de", "uk", "xyz", "top"], n)
    d["label"] = label
    df = pd.DataFrame(d)
    df.insert(0, "FILENAME", [f"{i}.txt" for i in range(n)])
    df.insert(1, "URL", [f"https://example{i}.com" for i in range(n)])
    df.insert(2, "Domain", [f"www.example{i}.com" for i in range(n)])
    df.insert(3, "Title", [f"title {i}" for i in range(n)])
    return df


def make_csv(path, n=1200, seed=0, with_duplicates=True):
    """Write a CSV and return the frame WITHOUT the appended duplicates."""
    base = make_frame(n, seed)
    df = base
    if with_duplicates:  # exact duplicates must be removed by the loader
        df = pd.concat([base, base.iloc[:15]], ignore_index=True)
    df.to_csv(path, index=False)
    return base
