"""
ML backup / restore utility.

Usage:
    python ml_backup.py backup    → creates ml_backup_YYYY-MM-DD.zip
    python ml_backup.py restore   → restores from the most recent backup zip
    python ml_backup.py status    → shows what's saved and how many trades
"""
import os
import sys
import csv
import zipfile
import glob
from datetime import datetime

BACKUP_FILES = [
    "ml_trades.csv",
    "ml_model.pkl",
]
BACKUP_DIRS = ["ml_models"]
BACKUP_PREFIX = "ml_backup_"


def backup():
    date_str  = datetime.now().strftime("%Y-%m-%d_%H-%M")
    zip_name  = f"{BACKUP_PREFIX}{date_str}.zip"
    included  = []

    with zipfile.ZipFile(zip_name, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in BACKUP_FILES:
            if os.path.exists(f):
                zf.write(f)
                included.append(f)

        for d in BACKUP_DIRS:
            if os.path.isdir(d):
                for root, _, files in os.walk(d):
                    for file in files:
                        path = os.path.join(root, file)
                        zf.write(path)
                        included.append(path)

    size_kb = os.path.getsize(zip_name) / 1024
    print(f"✅ Backup created: {zip_name} ({size_kb:.1f} KB)")
    print(f"   Included: {', '.join(included)}")
    print(f"\n   To restore on another machine:")
    print(f"   python ml_backup.py restore  (after copying {zip_name} there)")


def restore():
    zips = sorted(glob.glob(f"{BACKUP_PREFIX}*.zip"), reverse=True)
    if not zips:
        print("❌ No backup files found. Copy a ml_backup_*.zip here first.")
        return

    latest = zips[0]
    print(f"📦 Restoring from: {latest}")
    with zipfile.ZipFile(latest, "r") as zf:
        zf.extractall(".")
    print(f"✅ Restored successfully from {latest}")
    print(f"   Restart the bot — it will pick up where it left off.")


def status():
    print("=" * 50)
    print("  ML Learning Status")
    print("=" * 50)

    # Trade CSV
    if os.path.exists("ml_trades.csv"):
        with open("ml_trades.csv", "r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        completed = [r for r in rows if r.get("outcome", "") in ("0", "1")]
        wins      = [r for r in completed if r.get("outcome") == "1"]
        pending   = [r for r in rows if r.get("outcome", "") == ""]
        print(f"  Trades logged  : {len(rows)} total")
        print(f"  Completed      : {len(completed)} ({len(wins)} wins / {len(completed)-len(wins)} losses)")
        if completed:
            wr = len(wins) / len(completed) * 100
            print(f"  Win rate       : {wr:.1f}%")
        print(f"  Pending        : {len(pending)} (open positions)")
    else:
        print("  ml_trades.csv  : not found")

    # Models
    print()
    model_dir = "ml_models"
    if os.path.isdir(model_dir):
        models = os.listdir(model_dir)
        for m in sorted(models):
            path  = os.path.join(model_dir, m)
            age_h = (datetime.now().timestamp() - os.path.getmtime(path)) / 3600
            size  = os.path.getsize(path) / 1024
            print(f"  {m:<25} {size:6.1f} KB   {age_h:.1f}h old")
    else:
        print("  ml_models/     : not found (no training done yet)")

    # Backups
    zips = sorted(glob.glob(f"{BACKUP_PREFIX}*.zip"), reverse=True)
    print()
    if zips:
        print(f"  Backups available: {len(zips)}")
        for z in zips[:3]:
            size = os.path.getsize(z) / 1024
            print(f"    {z} ({size:.1f} KB)")
    else:
        print("  No backups yet — run: python ml_backup.py backup")

    print("=" * 50)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "status"
    if cmd == "backup":
        backup()
    elif cmd == "restore":
        restore()
    elif cmd == "status":
        status()
    else:
        print("Usage: python ml_backup.py [backup|restore|status]")
