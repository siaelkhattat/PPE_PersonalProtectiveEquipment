"""Étape 4 : inférence sur CPU, mesure du temps et affichage de la conformité."""
import argparse
import time
from pathlib import Path

import cv2
from ultralytics import YOLO

from compliance import analyse, draw

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", required=True, help="chemin d'une image")
    p.add_argument("--model", default=str(ROOT / "models" / "best.pt"))
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--runs", type=int, default=30, help="nb de répétitions pour le chronométrage")
    p.add_argument("--out", default=str(ROOT / "reports" / "figures" / "infer_result.jpg"))
    args = p.parse_args()

    model = YOLO(args.model)
    kw = dict(imgsz=416, conf=args.conf, device="cpu", verbose=False)

    model.predict(args.source, **kw)  # échauffement (non compté)
    times = []
    for _ in range(args.runs):
        t0 = time.perf_counter()
        result = model.predict(args.source, **kw)[0]
        times.append((time.perf_counter() - t0) * 1000)

    mean_ms = sum(times) / len(times)
    print(f"Temps moyen : {mean_ms:.1f} ms/image  |  {1000 / mean_ms:.1f} FPS  (CPU, {args.runs} runs)")

    dets = analyse(result)
    print(f"{len(dets)} détection(s), {sum(not d[5] for d in dets)} non conforme(s)")

    img = draw(cv2.imread(args.source), dets)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(args.out, img)
    print("Image enregistrée :", args.out)
    cv2.imshow("PPE", img)
    cv2.waitKey(0)


if __name__ == "__main__":
    main()