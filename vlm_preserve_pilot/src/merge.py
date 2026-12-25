"""Print the predeclared decision, without modifying either server's files."""

from pathlib import Path
import pandas as pd

root = Path(__file__).resolve().parents[1] / "results"


def gain(folder, tag):
    df = pd.read_csv(root / folder / "scores.csv")
    s = df[df.model == tag].set_index(["method", "domain"])[["RareAP", "mAP"]]
    return s.loc["Gated-" + tag] - s.loc["Source"]


u = gain("server1_upar", "C7")
c = gain("server2_coco", "BCE")
print(u, c)
v = u.loc["Mean", "RareAP"]
if v <= 0.78 or not (c.loc["COCO"] > 0).all():
    print("NO-GO")
elif v >= 1.5 and (u.RareAP > 0).all():
    print("STRONG GO")
elif 0.8 <= v <= 1.5:
    print("MODERATE GO")
else:
    print("INCONCLUSIVE")
