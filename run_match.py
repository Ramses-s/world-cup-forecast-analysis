"""Run the original Colab configuration in an isolated output folder."""
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import mkdtemp

import os

# Limpia solo ajustes/odds, pero conserva manual_results.csv
for key in [
    "HOME_ATTACK_MULT",
    "HOME_DEFENSE_CONCEDE_MULT",
    "HOME_OVERALL_MULT",
    "AWAY_ATTACK_MULT",
    "AWAY_DEFENSE_CONCEDE_MULT",
    "AWAY_OVERALL_MULT",
    "HOME_ODDS",
    "DRAW_ODDS",
    "AWAY_ODDS"
]:
    os.environ.pop(key, None)

os.environ["HOME_TEAM"] = "Curaçao"
os.environ["AWAY_TEAM"] = "Ivory Coast"
os.environ["MATCH_DATE"] = "2026-06-25"
os.environ["NEUTRAL"] = "True"
os.environ["TOURNAMENT"] = "FIFA World Cup"

os.environ["EXTERNAL_ELO_WEIGHT"] = "1"
os.environ["INTERNAL_ELO_WEIGHT"] = "1"

os.environ["RUN_BACKTEST"] = "True"
os.environ["BACKTEST_START"] = "2023-01-01"
os.environ["BACKTEST_MAX_MATCHES"] = "120"
os.environ["BACKTEST_GRID"] = "quick"
os.environ["BACKTEST_OPTIMIZE_BY"] = "logloss"

if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    output = Path(mkdtemp(prefix="run-", dir=root))
    shutil.copy(root / "manual_results.csv", output)
    print("Output directory:", output, flush=True)
    subprocess.run([sys.executable, str(root / "prediccion_maxima_v11_backtesting_auto_colab.py")],
                   cwd=output, check=True)
