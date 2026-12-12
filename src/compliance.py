"""Étape 4 : logique de conformité basée sur helmet / head."""
import cv2

GREEN, RED = (0, 200, 0), (0, 0, 255)


def analyse(result):
    """Retourne une liste de (x1, y1, x2, y2, label, conforme) pour chaque détection utile."""
    out = []
    names = result.names
    for box in result.boxes:
        label = names[int(box.cls)]
        if label not in ("helmet", "head"):  # 'person' ignorée (trop rare, non fiable)
            continue
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        out.append((x1, y1, x2, y2, label, label == "helmet", float(box.conf)))
    return out


def draw(image, detections):
    h, w = image.shape[:2]
    scale = max(0.4, min(w, h) / 900)
    thick = max(1, int(scale * 2.5))
    for x1, y1, x2, y2, label, ok, conf in detections:
        color = GREEN if ok else RED
        text = f"{'OK' if ok else 'SANS CASQUE'} {conf:.2f}"
        cv2.rectangle(image, (x1, y1), (x2, y2), color, thick)
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
        ty = y1 - 4 if y1 - th - 6 > 0 else y2 + th + 4
        cv2.rectangle(image, (x1, ty - th - 4), (x1 + tw + 4, ty + 2), color, -1)
        cv2.putText(image, text, (x1 + 2, ty - 2), cv2.FONT_HERSHEY_SIMPLEX,
                    scale, (255, 255, 255), thick)
    n_bad = sum(not d[5] for d in detections)
    status = "ALERTE : tete sans casque" if n_bad else "Tous conformes"
    color = RED if n_bad else GREEN
    (tw, th), _ = cv2.getTextSize(status, cv2.FONT_HERSHEY_SIMPLEX, scale * 1.2, thick)
    cv2.rectangle(image, (0, h - th - 14), (tw + 14, h), color, -1)
    cv2.putText(image, status, (7, h - 7), cv2.FONT_HERSHEY_SIMPLEX,
                scale * 1.2, (255, 255, 255), thick)
    return image