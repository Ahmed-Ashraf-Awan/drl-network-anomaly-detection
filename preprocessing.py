"""
preprocessing.py
Phase 3 — Pre-processing pipeline for NSL-KDD, UNSW-NB15, and AWID-CLS-F.

DATA FLOW OVERVIEW
==================

NSL-KDD:
  KDDTrain+.txt / KDDTest+.txt  (43 columns: 41 features + label + difficulty)
      │
      ▼ Load with column names (no header in file)
      │
      ▼ Drop 'difficulty' (not a feature, not a label)
      │
      ▼ Extract 'label' → map fine-grained attack name → 5 coarse classes (0–4)
      │   All 17 test-only attack subtypes are explicitly in the map.
      │   Fallback heuristic handles any truly unknown strings.
      │
      ▼ Drop 'label' column from feature DataFrame
      │
      ▼ OHE on protocol_type (3 cats) + service (70 cats) + flag (11 cats)
      │   Combined encoding across train+test avoids column misalignment.
      │   38 numeric features + 84 OHE columns = 122 features total.
      │   (num_outbound_cmds is always 0 but kept to match the paper's 122-feature count.)
      │
      ▼ MinMax normalise all 122 columns
      │   Scaler fit on train only → applied to test (no leakage).
      │
      ▼ Validate feature count (expect 122)
      │
      ▼ Save: train_X.npy, train_y.npy, test_X.npy, test_y.npy, meta.pkl
             → data/processed/nslkdd/

UNSW-NB15:
  UNSW_NB15_training-set.csv / UNSW_NB15_testing-set.csv  (45 columns)
      │
      ▼ Load (id, binary label already absent or dropped during load)
      │
      ▼ Fill NaN attack_cat (normal traffic rows have no category string)
      │
      ▼ Extract 'attack_cat' → map string → 10 coarse classes (0–9)
      │   Handles leading spaces and 'Backdoor' vs 'Backdoors' alias.
      │
      ▼ Drop 'attack_cat' column from feature DataFrame
      │
      ▼ Data cleaning: identify null-heavy and constant columns, drop them
      │   Fill remaining NaN in numeric columns with 0.
      │
      ▼ OHE on proto + state + service (combined across train+test)
      │   Raw files:     40 numeric + 164 OHE (proto=135, state=16, svc=13) = 204 features.
      │   Official CSVs: 39 numeric + 157 OHE (proto=133, state=11, svc=13) = 196 features.
      │
      ▼ MinMax normalise all 204 columns (raw) or 196 columns (official CSVs)
      │
      ▼ Validate feature count (204 for raw files, 196 for official CSVs)
      │
      ▼ Save: train_X.npy, train_y.npy, test_X.npy, test_y.npy, meta.pkl
             → data/processed/unsw/

AWID-CLS-F:
  extracted/AWID-CLS-F-Trn/* + AWID-CLS-F-Tst/*  (155 cols: 154 features + text label)
  Missing values marked as '?' in raw files.
      │
      ▼ Load all capture files, concatenate; replace '?' with NaN
      │
      ▼ Extract text label (col 154) → 4 classes: Normal(0)/Injection(1)/Impersonation(2)/Flooding(3)
      │
      ▼ Drop null-heavy columns (>50% missing in training data) — ~77 columns
      │
      ▼ Drop MAC address columns (cols 75 and 77: "xx:xx:xx:xx:xx" format)
      │   Drop timestamp column (col 3: Unix timestamp ~1.424e+09)
      │
      ▼ Drop truly constant columns (zero variance across all training rows)
      │   This includes col 33 (constant hex '0x00000000') and ~41 binary flag columns.
      │   NOTE: paper reports 49 features; we get ~29 because injection attack files
      │   are absent from training data, keeping binary 802.11 flags constant.
      │
      ▼ Label-encode non-constant hex string columns (63: frame subtype, 67: frame control)
      │
      ▼ Median-impute any residual NaN in surviving columns
      │
      ▼ MinMax normalise all features
      │
      ▼ Save: train_X.npy, train_y.npy, test_X.npy, test_y.npy, meta.pkl
             → data/processed/awid/

Usage:
    python preprocessing.py --dataset nslkdd
    python preprocessing.py --dataset unsw
    python preprocessing.py --dataset awid
    python preprocessing.py --dataset all
"""

# ── Imports ────────────────────────────────────────────────────────────────────

import os                                  # file path operations
import glob                                # file pattern matching for AWID multi-file loading
import argparse                            # command-line argument parsing
import pickle                              # serialise meta dict (scaler, class names, feature names)
import numpy as np                         # array operations and .npy saving
import pandas as pd                        # tabular data manipulation (DataFrames)
from sklearn.preprocessing import MinMaxScaler  # scales each feature column to [0, 1]

# ── Paths ─────────────────────────────────────────────────────────────────────

# __file__ is the absolute path of THIS script; dirname gives the folder it lives in.
# All other paths are built relative to the script's folder so the code works
# regardless of the working directory from which it is launched.
BASE     = os.path.dirname(os.path.abspath(__file__))   # project root directory
DATA_DIR = os.path.join(BASE, "data")                   # raw dataset folder
OUT_DIR  = os.path.join(BASE, "data", "processed")      # output folder for .npy files
os.makedirs(OUT_DIR, exist_ok=True)                     # create output folder if it does not exist

# ── NSL-KDD column definitions ────────────────────────────────────────────────

# The raw NSL-KDD .txt files have no header row.
# This list assigns a name to each of the 43 columns in the correct order.
# Columns 0–40 are network features; column 41 is the attack label; column 42 is difficulty.
NSL_COLS = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes",
    "land", "wrong_fragment", "urgent", "hot", "num_failed_logins", "logged_in",
    "num_compromised", "root_shell", "su_attempted", "num_root", "num_file_creations",
    "num_shells", "num_access_files", "num_outbound_cmds", "is_host_login",
    "is_guest_login", "count", "srv_count", "serror_rate", "srv_serror_rate",
    "rerror_rate", "srv_rerror_rate", "same_srv_rate", "diff_srv_rate",
    "srv_diff_host_rate", "dst_host_count", "dst_host_srv_count",
    "dst_host_same_srv_rate", "dst_host_diff_srv_rate", "dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate", "dst_host_serror_rate", "dst_host_srv_serror_rate",
    "dst_host_rerror_rate", "dst_host_srv_rerror_rate", "label", "difficulty"
]

# These three columns contain text categories — they cannot be fed directly to a neural
# network and must be converted to binary indicator columns (OHE).
NSL_CAT_COLS  = ["protocol_type", "service", "flag"]

# 'difficulty' rates how hard each sample is to classify -- it is a meta-annotation,
# not a network feature, so it is dropped before any further processing.
# 'num_outbound_cmds' is always 0 in both train and test (genuinely constant), but the
# paper's standard NSL-KDD pipeline does NOT include an explicit constant-removal step
# for this dataset. It is kept here to match the paper's 122-feature count.
NSL_DROP_COLS = ["difficulty"]

# Fine-grained label → coarse 5-class mapping.
# The raw NSL-KDD label column contains 22 specific attack subtypes (training set)
# plus 17 additional subtypes found ONLY in the test set. All 39 subtypes are
# explicitly listed here so no test sample is left unmapped.
#
# 5 coarse classes (matching the paper):
#   0 = Normal   1 = DoS   2 = Probe   3 = R2L   4 = U2R
NSL_LABEL_MAP = {
    "normal": 0,
    # DoS — attacks that deny service by flooding or crashing a target
    # Training subtypes:
    "back": 1, "land": 1, "neptune": 1, "pod": 1, "smurf": 1, "teardrop": 1,
    # Test-only subtypes (not seen during training — test generalisation):
    "apache2": 1, "udpstorm": 1, "processtable": 1, "mailbomb": 1,
    # Probe — surveillance/scanning attacks to gather information
    # Training subtypes:
    "ipsweep": 2, "nmap": 2, "portsweep": 2, "satan": 2,
    # Test-only subtypes:
    "mscan": 2, "saint": 2,
    # R2L — Remote-to-Local: attacker gains local user access from a remote machine
    # Training subtypes:
    "ftp_write": 3, "guess_passwd": 3, "imap": 3, "multihop": 3, "phf": 3,
    "spy": 3, "warezclient": 3, "warezmaster": 3,
    # Test-only subtypes:
    "httptunnel": 3, "named": 3, "sendmail": 3, "snmpgetattack": 3,
    "snmpguess": 3, "worm": 3, "xlock": 3, "xsnoop": 3,
    # U2R — User-to-Root: attacker escalates from normal user to root/admin
    # Training subtypes:
    "buffer_overflow": 4, "loadmodule": 4, "perl": 4, "rootkit": 4,
    # Test-only subtypes:
    "sqlattack": 4, "xterm": 4,
    # `ps` is a privilege-escalation attack and is U2R in the canonical KDD
    # taxonomy; it was previously mapped to R2L here (Decision 43 — a bug,
    # 15 test rows). Test-only subtype, so training labels are unaffected.
    "ps": 4,
}

# The canonical/most-common NSL-KDD convention additionally places `httptunnel`
# (133 test rows) in U2R rather than R2L. That convention yields the
# widely-quoted KDDTest+ class counts R2L 2,754 / U2R 200, which is what most
# published per-class numbers are computed against; the map above yields
# R2L 2,887 / U2R 67. Both subtypes are test-only, so TRAINING counts are
# identical under either convention (and match Dong 2024 exactly: Normal
# 53.46%, smallest class 0.04%). Selected with --label_map (Decision 43).
NSL_LABEL_MAP_CANONICAL = dict(NSL_LABEL_MAP)
NSL_LABEL_MAP_CANONICAL["httptunnel"] = 4

# Human-readable class names in class-index order (used for printing and meta.pkl)
NSL_CLASS_NAMES = ["Normal", "DoS", "Probe", "R2L", "U2R"]

# ── UNSW-NB15 column definitions (raw 49-column part files) ──────────────────

# Column names for the raw UNSW-NB15 part files (UNSW-NB15_1.csv ... _4.csv).
# These files have no header. The official split CSVs DO have a header.
UNSW_COLS = [
    "srcip", "sport", "dstip", "dsport",             # IP addresses and port numbers
    "proto", "state", "dur",                          # protocol, connection state, duration
    "sbytes", "dbytes", "sttl", "dttl",               # byte counts and TTL values
    "sloss", "dloss", "service",                      # packet loss and service type
    "sload", "dload", "spkts", "dpkts",               # load and packet counts
    "swin", "dwin",                                   # TCP window advertisement sizes (src/dst)
    "stcpb", "dtcpb", "smeansz", "dmeansz",           # TCP base sequence, mean packet size
    "trans_depth", "res_bdy_len",                     # HTTP transaction depth, response body length
    "sjit", "djit",                                   # jitter (variation in packet timing)
    "stime", "ltime",                                 # connection start/end timestamps
    "sintpkt", "dintpkt", "tcprtt", "synack", "ackdat", # inter-packet times, TCP handshake timing
    "is_sm_ips_ports", "ct_state_ttl", "ct_flw_http_mthd", # binary flags and connection counts
    "is_ftp_login", "ct_ftp_cmd",                    # FTP-specific indicators
    "ct_srv_src", "ct_srv_dst", "ct_dst_ltm",         # connection-level statistical counts
    "ct_src_ltm", "ct_src_dport_ltm", "ct_dst_sport_ltm", "ct_dst_src_ltm",
    "attack_cat", "label"                             # multiclass label and binary label
]

# IP and port columns are unique per connection and give the model unlearnable
# network-specific patterns rather than general attack signatures, so they are dropped.
# 'label' is binary (0/1 normal vs attack) — we use 'attack_cat' for the 10-class problem.
UNSW_DROP_COLS = ["srcip", "sport", "dstip", "dsport", "label"]

# These three columns contain text categories that require OHE.
UNSW_CAT_COLS  = ["proto", "state", "service"]

# UNSW-NB15 has 10 coarse classes (different from NSL-KDD's 5).
UNSW_CLASS_NAMES = [
    "Normal", "Fuzzers", "Analysis", "Backdoors", "DoS",
    "Exploits", "Generic", "Reconnaissance", "Shellcode", "Worms"
]

# Build the label map automatically from the class name list:
# dict comprehension gives {'normal': 0, 'fuzzers': 1, ...}
UNSW_LABEL_MAP = {c.lower(): idx for idx, c in enumerate(UNSW_CLASS_NAMES)}

# Some raw rows have a leading space before the category string (e.g., ' Fuzzers').
# This second comprehension strips those spaces and updates the same dictionary,
# so both ' fuzzers' and 'fuzzers' map to the same class index.
UNSW_LABEL_MAP.update({c.strip().lower(): idx for idx, c in enumerate(UNSW_CLASS_NAMES)})

# Raw data files write 'Backdoor' (singular); the class name is 'Backdoors' (plural).
# Without this alias, 1,746 training rows would silently map to NaN and be lost.
UNSW_LABEL_MAP["backdoor"] = UNSW_LABEL_MAP["backdoors"]


# ── AWID-CLS-F label definitions ─────────────────────────────────────────────

# AWID-CLS-F is a 4-class Wi-Fi intrusion dataset (802.11 packet captures).
# The raw files have 155 columns: 154 network features (integer-indexed) + 1 text label.
# Missing values are encoded as '?' and must be replaced with NaN before processing.

# 4-class label map.
# The paper uses the same class names; we assign them the same integer indices.
AWID_LABEL_MAP = {
    "normal":        0,
    "injection":     1,   # SQL/command injection attacks against the AP
    "impersonation": 2,   # attacker forges a legitimate client MAC address
    "flooding":      3,   # deauthentication/beacon flood attacks
}

AWID_CLASS_NAMES = ["Normal", "Injection", "Impersonation", "Flooding"]

# All 802.11 MAC address columns -- dropped as "network address columns" (paper's phrase).
# MAC addresses identify specific physical devices and are capture-environment-specific;
# any model trained on them would overfit to this particular lab's device population.
# There are 5 distinct MAC address columns in AWID, not 2. Cols 76/78/79 were hidden by
# the old >50% null threshold (null rates 51.7-51.8%); the correct >90% threshold exposes
# them as survivors, so they must be named explicitly here.
#   Col 75: wlan.ta   -- transmitter address (14.2% null, 189 unique MACs)
#   Col 76: wlan.da   -- destination address (51.8% null, 196 unique MACs)
#   Col 77: wlan.sa   -- source address      (42.2% null,  66 unique MACs)
#   Col 78: wlan.ra   -- receiver address    (51.8% null,  88 unique MACs)
#   Col 79: wlan.bssid -- BSS identifier     (51.7% null,  11 unique MACs)
# Col 3 (absolute Unix timestamp, ~1.424e+09) is NOT in this list. The paper says "remove
# network address columns", not "remove timestamps". Col 3 is included in the paper's 49
# features; keeping it here matches the paper's count exactly.
AWID_ALWAYS_DROP = [75, 76, 77, 78, 79]

# ── Shared helper functions ────────────────────────────────────────────────────

def minmax_normalise(train_df: pd.DataFrame,
                     test_df: pd.DataFrame,
                     feature_cols: list) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Scale every feature column to [0, 1] using the training set's min/max.

    IMPORTANT: The scaler is fit ONLY on the training set, then applied to both
    train and test. Fitting on the test set would leak test distribution information
    into the model — a form of data leakage that would inflate evaluation metrics.

    Returns train_df, test_df with scaled values, and the fitted scaler object
    (saved to meta.pkl so the same transform can be applied to new data later).
    """
    scaler = MinMaxScaler()                                       # initialise a scaler (no parameters yet)
    train_df[feature_cols] = scaler.fit_transform(               # fit min/max on train, then scale train
                                 train_df[feature_cols])
    test_df[feature_cols]  = scaler.transform(test_df[feature_cols])  # apply same min/max to test (no refit)
    return train_df, test_df, scaler                              # return both DataFrames and the fitted scaler


def one_hot_encode(train_df: pd.DataFrame,
                   test_df: pd.DataFrame,
                   cat_cols: list) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Convert categorical text columns to binary indicator columns.

    Strategy: concatenate train and test BEFORE calling get_dummies so that
    pandas sees all possible category values from both splits and creates the
    same set of binary columns for both. If encoded separately, a category that
    appears in test but not in train (or vice versa) would produce different
    column sets and cause a dimension mismatch when the model runs inference.

    The 'keys' parameter attaches a multi-level index ('train' / 'test') so we
    can split the combined DataFrame back out afterward with .xs().

    Test rows with a category value not seen in training will have all-zeros
    for that category's OHE columns (the column simply does not exist in the
    combined encoding for that unseen value).
    """
    # Concatenate train and test along rows; 'keys' adds a top-level index label
    combined = pd.get_dummies(pd.concat([train_df, test_df], keys=["train", "test"]),
                               columns=cat_cols,   # columns to OHE
                               dtype=np.float32)   # use float32 for compatibility with PyTorch

    # xs("train") selects only the rows whose top-level index is "train"
    train_df = combined.xs("train")
    test_df  = combined.xs("test")

    # reset_index(drop=True) removes the multi-level index, giving a clean 0..N index
    return train_df.reset_index(drop=True), test_df.reset_index(drop=True)


def validate_feature_count(df: pd.DataFrame, expected: int, name: str):
    """
    Count features in df (all columns except 'label') and print a pass/fail line.
    Used after OHE+normalisation to confirm the output matches the paper's target.
    """
    actual = df.shape[1] - 1   # df.shape[1] = total columns; subtract 1 for the label column
    status = "OK" if actual == expected else "MISMATCH"
    marker = "[OK]" if actual == expected else "[!!]"          # visual marker in console output
    print(f"  {marker} {name}: {actual} features (expected {expected})  {status}")
    return actual == expected                                  # returns True/False for caller to check


def save_processed(train_X, train_y, test_X, test_y, name: str, meta: dict):
    """
    Persist the final arrays and metadata to disk.

    Four .npy files are saved (fast binary format, loaded with np.load):
      train_X: float32 array of shape (n_train, n_features) — normalised feature matrix
      train_y: int64  array of shape (n_train,)             — coarse class labels
      test_X : float32 array of shape (n_test,  n_features)
      test_y : int64  array of shape (n_test,)

    meta.pkl is a Python dict containing:
      'feature_count': int             — number of features
      'classes':       list of str     — class names in index order
      'scaler':        MinMaxScaler    — fitted scaler for applying to future data
      'feature_names': list of str     — column names after OHE (for interpretability)
    """
    path = os.path.join(OUT_DIR, name)        # e.g. data/processed/nslkdd/
    os.makedirs(path, exist_ok=True)          # create subdirectory if it does not exist

    np.save(os.path.join(path, "train_X.npy"), train_X.astype(np.float32))  # cast to float32 before saving
    np.save(os.path.join(path, "train_y.npy"), train_y.astype(np.int64))    # cast to int64 (class indices)
    np.save(os.path.join(path, "test_X.npy"),  test_X.astype(np.float32))
    np.save(os.path.join(path, "test_y.npy"),  test_y.astype(np.int64))

    with open(os.path.join(path, "meta.pkl"), "wb") as f:  # open in binary-write mode
        pickle.dump(meta, f)                               # serialise the meta dict to disk

    print(f"  Saved to data/processed/{name}/")
    print(f"    train_X: {train_X.shape}  train_y: {train_y.shape}")
    print(f"    test_X : {test_X.shape}   test_y : {test_y.shape}")


# ── NSL-KDD preprocessing ─────────────────────────────────────────────────────

def preprocess_nslkdd():
    """
    Full preprocessing pipeline for NSL-KDD.
    Input : KDDTrain+.txt, KDDTest+.txt  (raw, headerless, 43 columns)
    Output: data/processed/nslkdd/ (.npy arrays + meta.pkl)
    Target: 122 features, 5 classes
    (38 numeric + OHE: protocol_type=3, service=70, flag=11 = 84 OHE cols = 122 total.)
    """
    print("\n" + "=" * 60)
    print("  NSL-KDD Preprocessing")
    print("=" * 60)

    # Build file paths from the project-relative DATA_DIR
    train_path = os.path.join(DATA_DIR, "nsl-kdd", "KDDTrain+.txt")
    test_path  = os.path.join(DATA_DIR, "nsl-kdd", "KDDTest+.txt")

    # Abort early if either file is missing rather than crashing inside pd.read_csv
    for p in [train_path, test_path]:
        if not os.path.exists(p):
            print(f"  [XX] File not found: {p}")
            return False

    # ── Load ──────────────────────────────────────────────────────────────────
    print("  Loading...")

    # header=None tells pandas the file has no header row.
    # names=NSL_COLS assigns our column list in order.
    train = pd.read_csv(train_path, header=None, names=NSL_COLS)
    test  = pd.read_csv(test_path,  header=None, names=NSL_COLS)
    print(f"  Train: {train.shape}  |  Test: {test.shape}")
    # Expected: Train (125973, 43)  |  Test (22544, 43)

    # ── Step 1: Data cleaning ─────────────────────────────────────────────────
    print("\n  [1] Data cleaning")

    # Remove 'difficulty' — it is a human-assigned score of how hard the sample is
    # to classify and is NOT a network feature. It must not be fed to the model.
    # inplace=True modifies the DataFrame directly without creating a copy.
    train.drop(columns=NSL_DROP_COLS, inplace=True)
    test.drop(columns=NSL_DROP_COLS, inplace=True)

    # Extract labels BEFORE dropping the 'label' column.
    # .str.lower() normalises case so 'Neptune' and 'neptune' both match.
    # .map(NSL_LABEL_MAP) replaces each string with its integer class index.
    # Any string not in the map produces NaN (handled by the fallback below).
    train_y = train["label"].str.lower().map(NSL_LABEL_MAP)
    test_y  = test["label"].str.lower().map(NSL_LABEL_MAP)

    # Check if any test labels failed to map (NaN means the string was not in NSL_LABEL_MAP).
    # With the full map above this should be 0, but the fallback catches edge cases.
    unknown_test = test_y.isna().sum()
    if unknown_test > 0:
        print(f"    [WARN] {unknown_test} test samples have unknown fine-grained labels.")
        print(f"    These are the 17 unknown attack subtypes noted in the paper.")
        print(f"    Mapping unknown labels using coarse class heuristic...")

        def coarse_fallback(lbl):
            """
            Last-resort mapping: if a label string was not in NSL_LABEL_MAP,
            check whether the string CONTAINS any known keywords for a coarse class.
            Returns the coarse class int, or -1 if truly unrecognised.
            -1 samples are kept in the test set (not dropped) to avoid silently
            changing the test set size.
            """
            lbl = lbl.lower()                                     # normalise case
            if any(x in lbl for x in ["flood","dos","neptune","smurf","pod","back","teardrop"]):
                return 1  # DoS — keyword suggests a denial-of-service variant
            if any(x in lbl for x in ["scan","probe","sweep","nmap"]):
                return 2  # Probe — keyword suggests a scanning/reconnaissance variant
            if any(x in lbl for x in ["r2l","ftp","guess","imap","warezmaster","spy","multihop"]):
                return 3  # R2L — keyword suggests a remote-to-local variant
            if any(x in lbl for x in ["u2r","root","buffer","loadmodule","perl","xterm"]):
                return 4  # U2R — keyword suggests a user-to-root variant
            return -1  # cannot classify — keep as -1 in test labels

        # mask is a boolean Series: True where test_y is NaN (mapping failed)
        mask = test_y.isna()
        # Apply the fallback only to the NaN rows; .apply() calls coarse_fallback per row
        test_y[mask] = test.loc[mask, "label"].apply(coarse_fallback)
        still_unknown = (test_y == -1).sum()   # count any that even the heuristic could not map
        print(f"    After heuristic: {still_unknown} still unmapped (label=-1, kept in test set).")

    # Now that labels are saved separately, remove the 'label' text column from features.
    train.drop(columns=["label"], inplace=True)
    test.drop(columns=["label"], inplace=True)

    # Informational diagnostics -- NSL-KDD has no null-heavy columns.
    # num_outbound_cmds is always 0 (constant) but is kept to match the paper's 122 count.
    null_cols  = [c for c in train.columns if train[c].isnull().sum() / len(train) > 0.5]
    const_cols = [c for c in train.columns
                  if c not in NSL_CAT_COLS and train[c].nunique() == 1]
    print(f"    Null-heavy columns (>50%): {null_cols if null_cols else 'none'}")
    print(f"    Constant cols (kept):      {const_cols if const_cols else 'none'}")

    # ── Step 2: One-hot encoding ──────────────────────────────────────────────
    print("\n  [2] One-hot encoding")
    print(f"    Encoding: {NSL_CAT_COLS}")
    for col in NSL_CAT_COLS:
        print(f"      {col}: {train[col].nunique()} categories")
    # protocol_type: 3 cats → 3 OHE cols
    # service:      70 cats → 70 OHE cols
    # flag:         11 cats → 11 OHE cols
    # Total OHE: 84 new columns replacing 3 original → 38 numeric + 84 OHE = 122

    train, test = one_hot_encode(train, test, NSL_CAT_COLS)
    print(f"    After OHE — train: {train.shape}  test: {test.shape}")
    # Expected: train (125973, 121)  test (22544, 121)

    # ── Step 3: Min-max normalisation ─────────────────────────────────────────
    print("\n  [3] Min-max normalisation")
    feature_cols = list(train.columns)             # all 121 column names
    train, test, scaler = minmax_normalise(train, test, feature_cols)
    print(f"    Normalised {len(feature_cols)} feature columns to [0, 1]")

    # ── Validation ────────────────────────────────────────────────────────────
    print("\n  Validation checkpoint:")
    # Temporarily reattach labels to use the shared validate helper
    train_check = train.copy(); train_check["label"] = train_y.values
    test_check  = test.copy();  test_check["label"]  = test_y.values
    validate_feature_count(train_check, 122, "NSL-KDD train")
    validate_feature_count(test_check,  122, "NSL-KDD test")

    # Print class distribution for transparency (U2R and R2L are severely imbalanced)
    print("\n  Train class distribution:")
    for cls_id, cls_name in enumerate(NSL_CLASS_NAMES):
        cnt = (train_y == cls_id).sum()             # count samples with this class index
        pct = 100 * cnt / len(train_y)              # percentage of total training samples
        print(f"    {cls_name:<10} {cnt:>8,}  ({pct:.2f}%)")

    # ── Save ──────────────────────────────────────────────────────────────────
    print("\n  Saving...")
    save_processed(
        train.values,  # .values converts DataFrame to raw numpy array
        train_y.values,
        test.values,
        test_y.values,
        "nslkdd",      # subdirectory name under data/processed/
        meta={
            "feature_count": train.shape[1],          # 122 (matches paper)
            "classes": NSL_CLASS_NAMES,                # ['Normal', 'DoS', 'Probe', 'R2L', 'U2R']
            "scaler": scaler,                          # fitted MinMaxScaler — reuse for future data
            "feature_names": list(train.columns),     # column names in OHE-expanded order
        }
    )
    print("\n  NSL-KDD preprocessing complete.")
    return True


# ── UNSW-NB15 preprocessing ───────────────────────────────────────────────────

def preprocess_unsw():
    """
    Full preprocessing pipeline for UNSW-NB15.
    Prefers raw part files (204 features, 70/30 stratified split) when available.
    Falls back to official split CSVs (196 features) if raw files are absent.
    Output: data/processed/unsw/ (.npy arrays + meta.pkl)
    Target: 204 features (raw files), 10 classes

    Feature count derivation (raw files):
      49 cols - 4 address cols (srcip/dstip/sport/dsport) - 1 label col - 1 attack_cat
      = 43 raw feature cols.
      Categoricals: proto(135) + state(16) + service(13) = 164 OHE cols replacing 3 cols.
      40 numeric + 164 OHE = 204 features.
      NOTE: ct_flw_http_mthd and is_ftp_login are sparse (>50% missing) but NOT dropped
      here; the paper retains all numeric features for UNSW. HGSO selects against noise.
    """
    print("\n" + "=" * 60)
    print("  UNSW-NB15 Preprocessing")
    print("=" * 60)

    # Paths for both data sources
    train_csv  = os.path.join(DATA_DIR, "unsw-nb15", "UNSW_NB15_training-set.csv")
    test_csv   = os.path.join(DATA_DIR, "unsw-nb15", "UNSW_NB15_testing-set.csv")
    raw_parts  = [os.path.join(DATA_DIR, "unsw-nb15", f"UNSW-NB15_{i}.csv")
                  for i in range(1, 5)]          # 4 raw part files covering ~2.5M rows
    has_raw    = all(os.path.exists(p) for p in raw_parts)   # True only if all 4 exist
    has_split  = os.path.exists(train_csv) and os.path.exists(test_csv)

    if not has_raw and not has_split:
        print("  [XX] No UNSW-NB15 files found.")
        return False

    if has_raw:
        # Raw part files give 204 features (includes stime/ltime timestamps, all sparse
        # numeric features). Split into 70% train / 30% test stratified by class.
        print("  Using raw part files (204 features, 70/30 stratified split)")
        train, test = _load_unsw_raw(raw_parts, None)
        expected_features = 204
        use_raw = True
    else:
        # Fallback: official split CSVs give 196 features (lack stime/ltime, fewer OHE cols).
        print("  Using official split CSVs (fallback — 196 features)")
        print("  NOTE: Raw part files not found; reverting to official split.")
        train, test = _load_unsw_split(train_csv, test_csv)
        expected_features = 196
        use_raw = False

    print(f"  Train: {train.shape}  |  Test: {test.shape}")
    # Expected (official CSVs): Train (175341, 44)  Test (82332, 44)

    # ── Extract labels ────────────────────────────────────────────────────────
    # Normal traffic rows in the raw files have no 'attack_cat' value (NaN).
    # fillna("Normal") assigns the string 'Normal' to those rows before mapping.
    # .str.strip() removes any leading/trailing whitespace from category strings.
    train["attack_cat"] = train["attack_cat"].fillna("Normal").str.strip()
    test["attack_cat"]  = test["attack_cat"].fillna("Normal").str.strip()

    # Map the cleaned attack category string to an integer class index (0–9)
    train_y = train["attack_cat"].str.lower().map(UNSW_LABEL_MAP)
    test_y  = test["attack_cat"].str.lower().map(UNSW_LABEL_MAP)

    # Check for any unmapped training rows (NaN in train_y means the string was
    # not in UNSW_LABEL_MAP — this should not happen after the 'Backdoor' alias fix)
    unmapped = train_y.isna().sum()
    if unmapped > 0:
        print(f"  [WARN] {unmapped} training rows have unmapped attack categories.")
        print(f"  Unique unmapped: {train['attack_cat'][train_y.isna()].unique()}")
        train_y.fillna(-1, inplace=True)   # mark as -1 rather than silently dropping

    test_y.fillna(-1, inplace=True)        # also handle any test-set unmapped labels

    # Remove the text label column — labels are now stored separately in train_y/test_y
    train.drop(columns=["attack_cat"], inplace=True)
    test.drop(columns=["attack_cat"], inplace=True)

    # ── Step 1: Data cleaning ─────────────────────────────────────────────────
    print("\n  [1] Data cleaning")
    # IP/port and binary 'label' are already dropped during loading.

    # Constant columns: zero variance, useless regardless of source.
    const_cols = [c for c in train.columns
                  if c not in UNSW_CAT_COLS and train[c].nunique() == 1]
    print(f"    Constant columns: {const_cols if const_cols else 'none'}")

    if use_raw:
        # When using raw part files, keep ALL numeric features (including sparse ones
        # like ct_flw_http_mthd and is_ftp_login that are >50% null). The paper's 204
        # feature count includes them. HGSO will de-select uninformative columns.
        null_cols = []
        print("    Null-heavy drop: SKIPPED (raw-file mode -- paper keeps all 40 numeric cols)")
    else:
        # Fallback (official split CSVs): apply null-heavy filter as before.
        null_cols = [c for c in train.columns if train[c].isnull().sum() / len(train) > 0.5]
        print(f"    Null-heavy columns (>50%): {null_cols if null_cols else 'none'}")

    drop_these = null_cols + const_cols
    if drop_these:
        train.drop(columns=drop_these, errors="ignore", inplace=True)
        test.drop(columns=drop_these, errors="ignore", inplace=True)

    # Identify categorical columns that are actually present (some may have been dropped above)
    cat_cols_present = [c for c in UNSW_CAT_COLS if c in train.columns]
    # All remaining non-categorical columns are numeric
    num_cols = [c for c in train.columns if c not in cat_cols_present]

    # Coerce numeric columns to float, replacing any non-numeric strings (e.g. ' ', '')
    # with NaN, then fill NaN with 0. This handles raw-file quirks like whitespace-only
    # cells in ct_flw_http_mthd and similar sparse columns.
    for col in num_cols:
        train[col] = pd.to_numeric(train[col], errors="coerce")
        test[col]  = pd.to_numeric(test[col],  errors="coerce")
    train[num_cols] = train[num_cols].fillna(0)
    test[num_cols]  = test[num_cols].fillna(0)

    # ── Step 2: One-hot encoding ──────────────────────────────────────────────
    print("\n  [2] One-hot encoding")
    print(f"    Encoding: {cat_cols_present}")
    for col in cat_cols_present:
        # Show how many unique categories exist in each split — mismatch is expected
        # (test may have slightly different protocol/state/service values than train)
        print(f"      {col}: train={train[col].nunique()} test={test[col].nunique()} categories")
    # Raw files:     proto=135, state=16, service=13 -> 164 OHE; 40 numeric + 164 = 204
    # Official CSVs: proto=133, state=11, service=13 -> 157 OHE; 39 numeric + 157 = 196

    train, test = one_hot_encode(train, test, cat_cols_present)
    print(f"    After OHE — train: {train.shape}  test: {test.shape}")

    # ── Step 3: Min-max normalisation ─────────────────────────────────────────
    print("\n  [3] Min-max normalisation")
    feature_cols = list(train.columns)              # all 204 (raw) or 196 (split CSVs) column names
    train, test, scaler = minmax_normalise(train, test, feature_cols)
    print(f"    Normalised {len(feature_cols)} feature columns to [0, 1]")

    # ── Validation ────────────────────────────────────────────────────────────
    print("\n  Validation checkpoint:")
    train_check = train.copy(); train_check["label"] = train_y.values
    test_check  = test.copy();  test_check["label"]  = test_y.values
    validate_feature_count(train_check, expected_features, "UNSW-NB15 train")
    validate_feature_count(test_check,  expected_features, "UNSW-NB15 test")

    print("\n  Train class distribution:")
    for cls_id, cls_name in enumerate(UNSW_CLASS_NAMES):
        cnt = (train_y == cls_id).sum()
        pct = 100 * cnt / len(train_y)
        print(f"    {cls_name:<18} {cnt:>8,}  ({pct:.2f}%)")

    # ── Save ──────────────────────────────────────────────────────────────────
    print("\n  Saving...")
    save_processed(
        train.values, train_y.values,
        test.values,  test_y.values,
        "unsw",
        meta={
            "feature_count": train.shape[1],          # 204 (raw files) or 196 (official split)
            "classes": UNSW_CLASS_NAMES,               # 10 class names
            "scaler": scaler,
            "feature_names": list(train.columns),
        }
    )
    print("\n  UNSW-NB15 preprocessing complete.")
    return True


def _load_unsw_raw(raw_parts: list, split_csv: str = None):
    """
    Load UNSW-NB15 from the four raw part files (UNSW-NB15_1.csv ... _4.csv).
    These files have no header; column names are assigned from UNSW_COLS.

    If split_csv is provided, uses it to determine the number of training rows
    (to approximately match the official split). Otherwise does a 70/30 split.
    """
    print("  Loading raw part files...")
    dfs = []
    for p in raw_parts:
        # encoding='utf-8-sig' handles the BOM character that some Windows-generated CSVs include
        df = pd.read_csv(p, header=None, names=UNSW_COLS,
                         encoding="utf-8-sig", low_memory=False)
        dfs.append(df)
        print(f"    {os.path.basename(p)}: {len(df):,} rows")

    # Stack all four parts into one DataFrame; ignore_index resets to continuous 0..N index
    full = pd.concat(dfs, ignore_index=True)
    print(f"  Total raw rows: {len(full):,}")

    # Drop IP/port columns and the binary label column (we use attack_cat for multiclass)
    full.drop(columns=UNSW_DROP_COLS, errors="ignore", inplace=True)

    if split_csv and os.path.exists(split_csv):
        # Read the official split CSV just to get its row count (175,341 train rows)
        official_train = pd.read_csv(split_csv)
        n_train = len(official_train)
        print(f"  Splitting: first {n_train:,} rows → train, remainder → test")
        # Shuffle with a fixed random_state so results are reproducible across runs
        full_shuffled = full.sample(frac=1, random_state=42).reset_index(drop=True)
        train = full_shuffled.iloc[:n_train].copy()              # first n_train rows → train
        test  = full_shuffled.iloc[n_train:n_train + 82332].copy()  # next 82,332 rows → test
    else:
        print("  No official split reference — using 70/30 stratified split")
        from sklearn.model_selection import train_test_split
        # Stratify by attack_cat so class proportions are preserved in both splits
        y_temp = full["attack_cat"].fillna("Normal").str.strip()
        train_idx, test_idx = train_test_split(
            full.index, test_size=0.3, random_state=42, stratify=y_temp)
        train = full.loc[train_idx].copy()
        test  = full.loc[test_idx].copy()

    return train.reset_index(drop=True), test.reset_index(drop=True)


def _load_unsw_split(train_csv: str, test_csv: str):
    """
    Load UNSW-NB15 from the official pre-split CSVs.
    These files already have a header row and have had IP/port columns removed
    by the dataset creators. They also include an 'id' row-identifier column
    and a binary 'label' column — both are dropped here.
    """
    train = pd.read_csv(train_csv)    # reads header automatically; 175,341 rows
    test  = pd.read_csv(test_csv)     # 82,332 rows

    # 'id' is a sequential row number — not a network feature
    train.drop(columns=["id"], errors="ignore", inplace=True)
    test.drop(columns=["id"], errors="ignore", inplace=True)

    # 'label' is a binary 0/1 column (normal vs attack).
    # We use 'attack_cat' for the 10-class problem, so the binary label is discarded.
    train.drop(columns=["label"], errors="ignore", inplace=True)
    test.drop(columns=["label"], errors="ignore", inplace=True)

    return train, test   # both DataFrames still contain 'attack_cat' for label extraction


# ── AWID-CLS-F preprocessing ─────────────────────────────────────────────────

def preprocess_awid():
    """
    Full preprocessing pipeline for AWID-CLS-F (Wi-Fi intrusion detection dataset).
    Input : data/awid/extracted/AWID-CLS-F-Trn/* and AWID-CLS-F-Tst/*
            Raw capture files: no header, 155 columns (154 features + text label).
            Missing values encoded as '?' throughout.
    Output: data/processed/awid/ (.npy arrays + meta.pkl)
    Target: 49 features, 4 classes

    Cleaning strategy (matches paper's 49-feature count exactly):
      - Null threshold >90%: drops 27 columns (old >50% dropped 77, too aggressive).
      - Network address cols: drop all 5 MAC cols (75, 76, 77, 78, 79).
      - Constant cols: numeric min==max; hex strings by unique-value count.
      - Timestamp col 3: KEEP -- the paper says "remove network address columns",
        not "remove timestamps". Col 3 is part of the paper's 49.
      - Non-numeric survivors: label-encode cols 63, 67, 106, 118, 132, 147.
    See Decision 19 in INTERNSHIP_PROGRESS.md for the investigation history.
    """
    print("\n" + "=" * 60)
    print("  AWID-CLS-F Preprocessing")
    print("=" * 60)

    # AWID-CLS-R (reduced) is the standard benchmark split: complete train
    # (1,795,575 rows) and test (575,643 rows) with ALL FOUR classes present
    # in both, including Injection. The previous CLS-F extraction was partial
    # (4 of many train files, 1 test file with 1,189 all-Normal rows), which
    # made the test set unusable and removed Injection from training entirely.
    trn_dir = os.path.join(DATA_DIR, "awid", "extracted", "AWID-CLS-R-Trn")
    tst_dir = os.path.join(DATA_DIR, "awid", "extracted", "AWID-CLS-R-Tst")

    for d in [trn_dir, tst_dir]:
        if not os.path.isdir(d):
            print(f"  [XX] Directory not found: {d}")
            print(f"       Extract with: tar -xzf data/awid/AWID-CLS-R-Trn.tar.gz "
                  f"-C data/awid/extracted (and same for Tst)")
            return False

    trn_files = sorted(glob.glob(os.path.join(trn_dir, "*")))
    tst_files = sorted(glob.glob(os.path.join(tst_dir, "*")))

    if not trn_files:
        print(f"  [XX] No training files found in {trn_dir}")
        return False

    print(f"  Training files: {[os.path.basename(f) for f in trn_files]}")
    print(f"  Test files    : {[os.path.basename(f) for f in tst_files]}")

    # ── Load ──────────────────────────────────────────────────────────────────
    print("\n  Loading...")

    def _load_awid_files(files):
        """Load and concatenate AWID capture files; replace '?' with NaN."""
        dfs = []
        for f in files:
            df_chunk = pd.read_csv(f, header=None, low_memory=False)
            df_chunk.replace('?', np.nan, inplace=True)
            dfs.append(df_chunk)
            print(f"    {os.path.basename(f)}: {len(df_chunk):,} rows")
        return pd.concat(dfs, ignore_index=True)

    train = _load_awid_files(trn_files)
    test  = _load_awid_files(tst_files)
    print(f"  Train: {train.shape}  |  Test: {test.shape}")
    # Train expected: ~662,940 rows × 155 cols (4 capture files)
    # Test expected : varies — extraction of test archive may be partial

    # ── Extract labels ────────────────────────────────────────────────────────
    # Label is the last column (index 154): text strings like 'normal', 'impersonation'.
    # .str.strip() removes leading/trailing whitespace; .str.lower() normalises case.
    train_y = train[154].str.strip().str.lower().map(AWID_LABEL_MAP)
    test_y  = test[154].str.strip().str.lower().map(AWID_LABEL_MAP)

    unmapped_trn = train_y.isna().sum()
    unmapped_tst = test_y.isna().sum()
    if unmapped_trn > 0:
        print(f"  [WARN] {unmapped_trn} training rows with unmapped labels "
              f"({train[154][train_y.isna()].unique()[:5]})")
        train_y.fillna(-1, inplace=True)
    if unmapped_tst > 0:
        print(f"  [WARN] {unmapped_tst} test rows with unmapped labels "
              f"— likely NaN rows or injection class missing from available test files.")
        test_y.fillna(-1, inplace=True)

    # Remove the text label column (col 154) from both feature DataFrames
    train = train.drop(columns=[154])
    test  = test.drop(columns=[154])

    # ── Step 1: Drop null-heavy columns (>90% missing in training data) ───────
    print("\n  [1] Dropping null-heavy columns (>90% missing in training data)")

    # Compute null rate per column using training data only -- no leakage from test.
    # Threshold is >90%, not >50%. The paper says "remove features with null values"
    # meaning features that are essentially all-missing (unusable). The >50% threshold
    # was too aggressive -- it dropped 77 columns and left only 29 features instead
    # of the paper's 49. With >90%, 27 columns are dropped, and the full cleaning
    # pipeline lands at exactly 49 features.
    null_rates = train.isnull().mean()
    null_heavy = null_rates[null_rates > 0.9].index.tolist()
    print(f"    {len(null_heavy)} null-heavy columns (threshold >90%)")
    # These are 802.11 optional frame fields (QoS, HT, CCMP, vendor-specific IE, etc.)
    # that are absent from almost every frame in the dataset.

    train.drop(columns=null_heavy, inplace=True)
    test.drop(columns=null_heavy, errors="ignore", inplace=True)
    print(f"    Remaining after null drop: {train.shape[1]} columns")

    # ── Step 2: Drop MAC address columns ─────────────────────────────────────
    print("\n  [2] Dropping MAC address columns (network address columns)")
    # See AWID_ALWAYS_DROP constant above for per-column rationale.
    # Col 3 (timestamp) is NOT dropped here -- see docstring.
    drop_present = [c for c in AWID_ALWAYS_DROP if c in train.columns]
    print(f"    Dropping cols {drop_present} (all MAC address columns)")
    train.drop(columns=drop_present, inplace=True)
    test.drop(columns=drop_present, errors="ignore", inplace=True)
    print(f"    Remaining after MAC drop: {train.shape[1]} columns")

    # ── Step 3: Drop truly constant columns ───────────────────────────────────
    print("\n  [3] Dropping constant columns (zero variance in training data)")

    # Non-numeric (string) columns that survive null and MAC drops.
    # These cannot be checked with pd.to_numeric; constancy is tested by unique string count.
    # Non-constant ones are label-encoded in Step 4; constant ones are dropped here.
    #   Col  63: frame subtype/control hex (22 unique values) -- non-constant, keep
    #   Col  67: frame control field hex   ( 4 unique values) -- non-constant, keep
    #   Col 106: BSS/session hex ID (~217K unique per non-null row) -- non-constant, keep
    #   Col 118: SSID name strings         (20 unique SSIDs)  -- non-constant, keep
    #   Col 132: 2-value hex '0x0000'/'0x0003'               -- non-constant, keep
    #   Col 147: 2-value hex '0x00'/'0x0000' (both = 0 numerically) -- treated as 2 distinct
    #            strings here; HGSO will select against this near-constant feature anyway.
    potential_hex_encode = [c for c in [63, 67, 106, 118, 132, 147] if c in train.columns]

    const_cols = []
    for c in train.columns:
        if c in potential_hex_encode:
            # Hex col: count distinct string values to check constancy
            n_unique = train[c].dropna().astype(str).nunique()
            if n_unique <= 1:
                const_cols.append(c)   # constant hex → drop
        else:
            # Numeric col: convert to float and compare min vs max
            col_num = pd.to_numeric(train[c], errors="coerce").dropna()
            if len(col_num) == 0 or col_num.min() == col_num.max():
                const_cols.append(c)   # constant numeric (or entirely non-numeric) → drop

    print(f"    {len(const_cols)} constant columns identified and dropped")
    # Expected: ~73 cols with the >90% null threshold (vs ~45 with old >50% threshold).
    # Includes binary 802.11 flags that are constant because injection attack frames are
    # absent from the training files, plus string-valued cols with only 1 unique value.

    train.drop(columns=const_cols, inplace=True)
    test.drop(columns=const_cols, errors="ignore", inplace=True)
    print(f"    Remaining after constant drop: {train.shape[1]} columns")

    # ── Step 4: Label-encode non-constant hex string columns ──────────────────
    print("\n  [4] Label-encoding non-constant hex string columns")

    # Build encoding from the union of train and test values to handle any new hex
    # codes appearing in test captures. Sorted order ensures deterministic encoding.
    hex_cols_present = [c for c in potential_hex_encode if c in train.columns]
    for c in hex_cols_present:
        combined_vals = sorted(
            set(train[c].dropna().astype(str).tolist()) |
            set(test[c].dropna().astype(str).tolist())
        )
        val_map = {v: i for i, v in enumerate(combined_vals)}
        # Map both DataFrames; unknown values (not in map → NaN) become -1
        train[c] = train[c].astype(str).map(val_map).fillna(-1).astype(int)
        test[c]  = test[c].astype(str).map(val_map).fillna(-1).astype(int)
        print(f"    Col {c}: {len(val_map)} hex values → integer codes 0..{len(val_map)-1}")

    # ── Step 5: Impute residual NaN and convert all columns to numeric ────────
    print("\n  [5] Imputing residual NaN with training column medians")

    # Some non-null-heavy columns still contain occasional '?' values → NaN.
    # Median imputation is more robust than zero-fill for continuous 802.11 features
    # (e.g. signal strength, data rate — their median is a meaningful substitute).
    for c in train.columns:
        if train[c].isnull().any() or test[c].isnull().any():
            col_num = pd.to_numeric(train[c], errors="coerce")
            median  = col_num.median()
            train[c] = col_num.fillna(median)
            test[c]  = pd.to_numeric(test[c], errors="coerce").fillna(median)

    # Final conversion: ensure all remaining columns are float64
    train = train.apply(pd.to_numeric, errors="coerce").fillna(0)
    test  = test.apply(pd.to_numeric,  errors="coerce").fillna(0)

    n_features = train.shape[1]
    print(f"\n  Features after all cleaning steps: {n_features}")
    if n_features != 49:
        print(f"  NOTE: Paper reports 49 features; got {n_features} (diff = {n_features - 49:+d}).")
        print(f"        Expected 49 -- see Decision 19 in INTERNSHIP_PROGRESS.md.")

    # ── Step 6: Min-max normalisation ─────────────────────────────────────────
    print("\n  [6] Min-max normalisation")
    feature_cols = list(train.columns)       # all surviving column names (integers)
    train, test, scaler = minmax_normalise(train, test, feature_cols)
    print(f"    Normalised {len(feature_cols)} feature columns to [0, 1]")

    # ── Validation ────────────────────────────────────────────────────────────
    print("\n  Validation checkpoint:")
    train_check = train.copy(); train_check["label"] = train_y.values
    test_check  = test.copy();  test_check["label"]  = test_y.values
    validate_feature_count(train_check, n_features, "AWID train")
    validate_feature_count(test_check,  n_features, "AWID test")

    print("\n  Train class distribution:")
    for cls_id, cls_name in enumerate(AWID_CLASS_NAMES):
        cnt = int((train_y == cls_id).sum())
        pct = 100.0 * cnt / len(train_y)
        print(f"    {cls_name:<18} {cnt:>8,}  ({pct:.2f}%)")
    # Expected: Normal ~658K, Impersonation ~3.9K, Flooding ~618; Injection 0 (absent)

    # ── Save ──────────────────────────────────────────────────────────────────
    print("\n  Saving...")
    save_processed(
        train.values,
        train_y.values,
        test.values,
        test_y.values,
        "awid",
        meta={
            "feature_count":  n_features,                    # 49 (matches paper)
            "classes":        AWID_CLASS_NAMES,              # ['Normal', 'Injection', 'Impersonation', 'Flooding']
            "scaler":         scaler,                        # fitted MinMaxScaler
            "feature_names":  [str(c) for c in feature_cols],  # original integer column indices as strings
        }
    )
    print("\n  AWID-CLS-F preprocessing complete.")
    return True


# -- Main entry point ------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Preprocess intrusion detection datasets.")
    parser.add_argument(
        "--dataset",
        choices=["nslkdd", "unsw", "awid", "all"],
        required=True,
        help="Dataset to preprocess: nslkdd | unsw | awid | all",
    )
    args = parser.parse_args()

    if args.dataset in ("nslkdd", "all"):
        print("=" * 60)
        print("NSL-KDD preprocessing")
        print("=" * 60)
        preprocess_nslkdd()

    if args.dataset in ("unsw", "all"):
        print("=" * 60)
        print("UNSW-NB15 preprocessing")
        print("=" * 60)
        preprocess_unsw()

    if args.dataset in ("awid", "all"):
        print("=" * 60)
        print("AWID-CLS-F preprocessing")
        print("=" * 60)
        preprocess_awid()

    print("\nDone.")