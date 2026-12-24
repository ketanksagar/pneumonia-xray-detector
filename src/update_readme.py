"""Write outputs/metrics.json into the README: python -m src.update_readme"""
import json
import re
from pathlib import Path


def main(metrics_path="outputs/metrics.json", readme_path="README.md"):
    m = json.loads(Path(metrics_path).read_text())
    section = (
        "## Results\n"
        "Measured on the dataset's test folder.\n\n"
        "| Sensitivity | Specificity | ROC AUC | Accuracy |\n"
        "|---|---|---|---|\n"
        f"| {m['sensitivity']:.1%} | {m['specificity']:.1%} | {m['roc_auc']:.3f} | {m['accuracy']:.1%} |\n\n"
    )
    readme = Path(readme_path)
    text, count = re.subn(r"## Results\n.*?(?=## )", lambda _: section, readme.read_text(), flags=re.S)
    if count != 1:
        raise SystemExit("Could not find the Results section in the README.")
    readme.write_text(text)
    print(section)


if __name__ == "__main__":
    main()
