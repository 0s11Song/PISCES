#!/usr/bin/env python3
"""Export AstroFlow YOLO inputs and score saved candidate images without raw data."""

import argparse
import csv
import hashlib
import os
from pathlib import Path

import numpy as np

DEFAULT_MODEL = Path.home()/'.config/astroflow/yolo11n_0816_v1.pt'
ONNX_MODEL = Path(__file__).resolve().parent/'models'/'yolo11n_0816_v1.onnx'
IMAGE_SIZE = 512


def save_model_image(matrix, path, renderer=None):
    """Match AstroFlow's resize, global min-max and Viridis palette (low DM on top)."""
    matrix = np.ascontiguousarray(matrix, dtype=np.float32)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.part.png')
    if renderer not in (None, 'auto', 'pillow-viridis', 'opencv-viridis'):
        raise ValueError(f'Unknown AstroFlow renderer: {renderer}')
    if renderer in (None, 'auto'):
        try:
            import cv2
        except ImportError:
            renderer = 'pillow-viridis'
        else:
            renderer = 'opencv-viridis'
    if renderer == 'pillow-viridis':
        from PIL import Image
        from matplotlib import colormaps
        resized = np.array(Image.fromarray(matrix).resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BICUBIC))
        gray = np.rint(255*(resized-resized.min())/max(np.ptp(resized), 1e-20)).astype(np.uint8)
        rgb = colormaps['viridis'](gray/255, bytes=True)[..., :3]
        Image.fromarray(rgb).save(temporary)
    else:
        import cv2
        cv2.setNumThreads(1)
        interpolation = cv2.INTER_AREA if min(matrix.shape) > IMAGE_SIZE else cv2.INTER_LANCZOS4
        resized = cv2.resize(matrix, (IMAGE_SIZE, IMAGE_SIZE), interpolation=interpolation)
        gray = cv2.normalize(resized, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
        bgr = cv2.applyColorMap(gray, cv2.COLORMAP_VIRIDIS)
        if not cv2.imwrite(str(temporary), bgr):
            raise OSError(f'Cannot write {temporary}')
    temporary.replace(path)
    return renderer


def match_detection(row, boxes, confidences):
    """Only count a box overlapping the PRESTO candidate coordinate."""
    x = (float(row['time_s'])-float(row['ai_time_start_s']))/(float(row['ai_time_end_s'])-float(row['ai_time_start_s']))
    y = (float(row['trial_dm'])-float(row['ai_dm_min']))/(float(row['ai_dm_max'])-float(row['ai_dm_min']))
    match = []
    for box, confidence in zip(boxes, confidences):
        x1, y1, x2, y2 = box
        if x1-2/IMAGE_SIZE <= x <= x2+2/IMAGE_SIZE and y1-2/IMAGE_SIZE <= y <= y2+2/IMAGE_SIZE:
            match.append((float(confidence), [float(v) for v in box]))
    return max(match, default=(None, None), key=lambda entry: entry[0])


def detection_score(row, boxes, scores, threshold):
    confidence, box = match_detection(row, boxes, scores)
    return dict(ai_confidence=confidence, ai_pass=confidence is not None and confidence >= threshold,
                ai_status='matched' if box is not None else 'no_matching_box', ai_bbox=box,
                ai_max_any=float(np.max(scores)) if len(scores) else None)


def onnx_detections(prediction):
    """Decode this single-class export's XYWH and apply AstroFlow's NMS."""
    if prediction.ndim != 2 or prediction.shape[0] != 5:
        raise ValueError(f'Expected AstroFlow single-class XYWH and score output, got {prediction.shape}')
    detections = prediction[:, prediction[4] > .001].T.copy()
    scores = detections[:, 4]
    center, half_size = detections[:, :2], detections[:, 2:4]/2
    boxes = np.concatenate((center-half_size, center+half_size), axis=1)
    areas = np.prod(boxes[:, 2:]-boxes[:, :2], axis=1)
    remaining = np.argsort(-scores, kind='stable')
    kept = []
    while remaining.size and len(kept) < 300:
        best = remaining[0]
        kept.append(best)
        other = remaining[1:]
        extent = np.minimum(boxes[best, 2:], boxes[other, 2:])-np.maximum(boxes[best, :2], boxes[other, :2])
        overlap = np.maximum(extent, 0).prod(axis=1)
        iou = overlap/(areas[best]+areas[other]-overlap)
        remaining = other[iou <= .35]
    return np.clip(boxes[kept], 0, IMAGE_SIZE)/IMAGE_SIZE, scores[kept]


class OnnxAstroFlow:
    """Keep a CPU session alive across batches of native 512×512 AstroFlow PNGs."""

    def __init__(self, model_path=ONNX_MODEL, ncpus=4):
        import onnxruntime as ort

        path = Path(model_path)
        self.model_sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
        options = ort.SessionOptions()
        options.intra_op_num_threads = max(1, ncpus)
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(path), options, providers=['CPUExecutionProvider'])
        self.input_name = self.session.get_inputs()[0].name

    def score(self, rows, directory, batch_size=16, threshold=.4):
        from PIL import Image

        if batch_size < 1:
            raise ValueError('AstroFlow batch size must be positive')
        directory = Path(directory)
        selected = [row for row in rows if row.get('ai_image') and (directory/row['ai_image']).is_file()]
        scores = {}
        for start in range(0, len(selected), batch_size):
            chunk = selected[start:start+batch_size]
            pixels = []
            for row in chunk:
                path = directory/row['ai_image']
                with Image.open(path) as image:
                    if image.size != (IMAGE_SIZE, IMAGE_SIZE):
                        raise ValueError(f'Expected a {IMAGE_SIZE}×{IMAGE_SIZE} AstroFlow image: {path}')
                    pixels.append(np.asarray(image.convert('RGB')))
            batch = np.ascontiguousarray(np.stack(pixels).transpose(0, 3, 1, 2), dtype=np.float32)/np.float32(255)
            output = self.session.run(None, {self.input_name: batch})[0]
            for row, prediction in zip(chunk, output):
                boxes, confidences = onnx_detections(prediction)
                scores[row['id']] = detection_score(row, boxes, confidences, threshold)
        return scores


def score_candidates(table, model_path, device='cpu', threshold=.4, batch_size=16):
    table, model_path = Path(table), Path(model_path)
    with table.open() as stream:
        rows = list(csv.DictReader(stream))
    if model_path.suffix.lower() == '.onnx':
        if device != 'cpu':
            raise ValueError('The AstroFlow ONNX backend uses --device cpu')
        model = OnnxAstroFlow(model_path)
        scores = model.score(rows, table.parent, batch_size, threshold)
        model_hash = model.model_sha256
    else:
        from ultralytics import YOLO

        model_hash = hashlib.sha256(model_path.read_bytes()).hexdigest()
        selected = [row for row in rows if row.get('ai_image') and (table.parent/row['ai_image']).is_file()]
        model = YOLO(str(model_path))
        scores = {}
        for i in range(0, len(selected), batch_size):
            chunk = selected[i:i+batch_size]
            paths = [str(table.parent/row['ai_image']) for row in chunk]
            results = model(paths, conf=.001, device=device, iou=.35, stream=True, verbose=False)
            for row, result in zip(chunk, results):
                boxes = result.boxes.xyxyn.cpu().numpy()
                confidences = result.boxes.conf.cpu().numpy()
                scores[row['id']] = detection_score(row, boxes, confidences, threshold)
    output = []
    for row in rows:
        score = scores.get(row['id'], dict(ai_confidence=None, ai_pass=None, ai_status='not_available', ai_bbox=None, ai_max_any=None))
        combined_pass = None if score['ai_pass'] is None else score['ai_pass'] and row['classification'] != 'rfi'
        output.append(dict(id=row['id'], trial_dm=row['trial_dm'], time_s=row['time_s'], snr=row['snr'],
                           width_ms=row['width_ms'], classification=row['classification'], ai_image=row.get('ai_image',''),
                           **score, combined_pass=combined_pass, ai_threshold=threshold, model_sha256=model_hash))
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidates', type=Path, required=True)
    parser.add_argument('--model', type=Path, default=DEFAULT_MODEL)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--confidence', type=float, default=.4)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if not 0 < args.confidence <= 1 or args.batch_size < 1:
        parser.error('Invalid confidence or batch size')
    output = args.output or args.candidates.parent/'astroflow_scores.csv'
    # Do not require a writable home directory when running inference in a container.
    os.environ.setdefault('YOLO_CONFIG_DIR', str(output.parent/'.yolo-config'))
    rows = score_candidates(args.candidates, args.model, args.device, args.confidence, args.batch_size)
    fields = list(rows[0]) if rows else ['id', 'ai_confidence', 'ai_pass', 'ai_status']
    with output.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f'AstroFlow: {sum(row["ai_pass"] is True for row in rows)} AI passed, '
          f'{sum(row["combined_pass"] is True for row in rows)} passed AI and spectral RFI veto, '
          f'{sum(row["ai_status"] != "not_available" for row in rows)} scored; {output}')


if __name__ == '__main__':
    main()
