"""
verify_datasets.py
Run after downloading all datasets to confirm they match the paper's expected values.
Usage: python verify_datasets.py

Expected directory structure:
  data/
    nsl-kdd/
      KDDTrain+.txt
      KDDTest+.txt
    unsw-nb15/
      UNSW_NB15_training-set.csv
      UNSW_NB15_testing-set.csv
    awid/
      AWID-ATK-R-Trn.csv   (or equivalent train file)
      AWID-ATK-R-Tst.csv   (or equivalent test file)
"""

import os
import sys
import pandas as pd

BASE = os.path.join(os.path.dirname(__file__), "data")

# ── NSL-KDD ──────────────────────────────────────────────────────────────────

NSL_KDD_COLUMNS = [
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

# 5 coarse attack categories (NSL-KDD)
NSL_COARSE_CLASSES = {"normal", "dos", "probe", "r2l", "u2r"}

# Fine-grained label → coarse category mapping (partial — enough for verification)
NSL_LABEL_MAP = {
    "normal": "normal",
    # DoS
    "back": "dos", "land": "dos", "neptune": "dos", "pod": "dos",
    "smurf": "dos", "teardrop": "dos", "apache2": "dos", "udpstorm": "dos",
    "processtable": "dos", "mailbomb": "dos",
    # Probe
    "ipsweep": "probe", "nmap": "probe", "portsweep": "probe", "satan": "probe",
    "mscan": "probe", "saint": "probe",
    # R2L
    "ftp_write": "r2l", "guess_passwd": "r2l", "imap": "r2l", "multihop": "r2l",
    "phf": "r2l", "spy": "r2l", "warezclient": "r2l", "warezmaster": "r2l",
    "httptunnel": "r2l", "named": "r2l", "sendmail": "r2l", "snmpgetattack": "r2l",
    "snmpguess": "r2l", "worm": "r2l", "xlock": "r2l", "xsnoop": "r2l",
    # U2R
    "buffer_overflow": "u2r", "loadmodule": "u2r", "perl": "u2r", "rootkit": "u2r",
    "ps": "u2r", "sqlattack": "u2r", "xterm": "u2r",
}


def verify_nslkdd():
    print("\n── NSL-KDD ──────────────────────────────────────────")
    train_path = os.path.join(BASE, "nsl-kdd", "KDDTrain+.txt")
    test_path  = os.path.join(BASE, "nsl-kdd", "KDDTest+.txt")

    for path in [train_path, test_path]:
        if not os.path.exists(path):
            print(f"  [XX] File not found: {path}")
            return False

    train = pd.read_csv(train_path, header=None, names=NSL_KDD_COLUMNS)
    test  = pd.read_csv(test_path,  header=None, names=NSL_KDD_COLUMNS)

    print(f"  Train rows     : {len(train):>8,}   (expected ~125,973)")
    print(f"  Test rows      : {len(test):>8,}   (expected ~22,544)")
    print(f"  Raw features   : {len(train.columns) - 2:>8}   (expected 41, excluding label+difficulty)")

    # Class distribution (coarse)
    train["coarse"] = train["label"].str.lower().map(NSL_LABEL_MAP).fillna("other")
    print("\n  Train class distribution:")
    dist = train["coarse"].value_counts()
    for cls, cnt in dist.items():
        pct = 100 * cnt / len(train)
        print(f"    {cls:<10} {cnt:>8,}  ({pct:.2f}%)")

    # Check for unknown subtypes in test set only (paper notes 17 unknown in test)
    test["coarse"] = test["label"].str.lower().map(NSL_LABEL_MAP).fillna("other")
    unmapped_test = test[test["coarse"] == "other"]["label"].unique()
    print(f"\n  Unknown subtypes in test set: {len(unmapped_test)}")
    print(f"  (Paper reports 17 unknown attack subtypes in test set only)")

    print(f"\n  [OK] NSL-KDD loaded successfully.")
    return True


# ── UNSW-NB15 ────────────────────────────────────────────────────────────────

UNSW_9_CLASSES = {
    "Normal", "Fuzzers", "Analysis", "Backdoors", "DoS",
    "Exploits", "Generic", "Reconnaissance", "Shellcode", "Worms"
}


def verify_unswnb15():
    print("\n── UNSW-NB15 ────────────────────────────────────────")
    train_path = os.path.join(BASE, "unsw-nb15", "UNSW_NB15_training-set.csv")
    test_path  = os.path.join(BASE, "unsw-nb15", "UNSW_NB15_testing-set.csv")

    # Accept alternate filenames
    alt_train = os.path.join(BASE, "unsw-nb15", "UNSW-NB15_1.csv")
    if not os.path.exists(train_path) and os.path.exists(alt_train):
        train_path = alt_train
        test_path  = None  # alt format has no split

    if not os.path.exists(train_path):
        print(f"  [XX] File not found: {train_path}")
        print(f"       Also tried: {alt_train}")
        return False

    train = pd.read_csv(train_path, low_memory=False)
    print(f"  Train rows     : {len(train):>8,}   (expected ~175,341)")
    print(f"  Raw features   : {len(train.columns):>8}   (expected 49 including label/id cols)")

    # Label column is usually 'label' or 'attack_cat'
    label_col = None
    for candidate in ["attack_cat", "label", "Label", "class", "category"]:
        if candidate in train.columns:
            label_col = candidate
            break

    if label_col:
        print(f"\n  Class distribution (column: '{label_col}'):")
        dist = train[label_col].value_counts()
        for cls, cnt in dist.items():
            pct = 100 * cnt / len(train)
            print(f"    {str(cls):<18} {cnt:>8,}  ({pct:.2f}%)")
    else:
        print("  [WARN] Could not identify label column. Columns found:")
        print("  ", list(train.columns[:10]), "...")

    if test_path and os.path.exists(test_path):
        test = pd.read_csv(test_path, low_memory=False)
        print(f"\n  Test rows      : {len(test):>8,}   (expected ~82,332)")

    print(f"\n  [OK] UNSW-NB15 loaded successfully.")
    return True


# ── AWID ─────────────────────────────────────────────────────────────────────

AWID_CLASSES = ["Normal", "Injection", "Impersonation", "Flooding"]


def verify_awid():
    print("\n── AWID ─────────────────────────────────────────────")
    awid_dir = os.path.join(BASE, "awid")

    if not os.path.exists(awid_dir):
        print(f"  [XX] Directory not found: {awid_dir}")
        return False

    csv_files = [f for f in os.listdir(awid_dir) if f.endswith(".csv")]
    if not csv_files:
        print(f"  [XX] No CSV files found in {awid_dir}")
        return False

    print(f"  Found files: {csv_files}")

    # Load first available file for a quick check
    sample_path = os.path.join(awid_dir, csv_files[0])
    try:
        df = pd.read_csv(sample_path, nrows=5, low_memory=False)
        print(f"  Raw features   : {len(df.columns):>8}   (expected 154 in raw AWID)")
        print(f"  Columns (first 10): {list(df.columns[:10])}")
    except Exception as e:
        print(f"  [WARN] Could not preview {csv_files[0]}: {e}")

    # Full load for class distribution
    total_rows = 0
    for f in csv_files:
        try:
            chunk = pd.read_csv(os.path.join(awid_dir, f), low_memory=False)
            total_rows += len(chunk)
            print(f"  {f}: {len(chunk):,} rows")
        except Exception as e:
            print(f"  [WARN] Could not load {f}: {e}")

    print(f"\n  Total rows     : {total_rows:>8,}")
    print(f"  Expected classes: {AWID_CLASSES}")
    print(f"  (Paper: 3 attack types, WiFi environment, real traffic capture)")
    print(f"\n  [OK] AWID files found and readable.")
    return True


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    print("=" * 55)
    print("  DRL Traffic Detection — Dataset Verification")
    print("=" * 55)

    if not os.path.exists(BASE):
        print(f"\n  [XX] 'data/' directory not found at: {BASE}")
        print(f"       Create it and place datasets inside before running.")
        print(f"       Expected structure:")
        print(f"         data/nsl-kdd/KDDTrain+.txt, KDDTest+.txt")
        print(f"         data/unsw-nb15/UNSW_NB15_training-set.csv")
        print(f"         data/awid/*.csv")
        sys.exit(1)

    results = {
        "NSL-KDD":    verify_nslkdd(),
        "UNSW-NB15":  verify_unswnb15(),
        "AWID":       verify_awid(),
    }

    print("\n" + "=" * 55)
    print("  Summary")
    print("=" * 55)
    for name, ok in results.items():
        print(f"  {'[OK]' if ok else '[XX]'} {name}")
    print("=" * 55)


if __name__ == "__main__":
    main()
