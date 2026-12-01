"""Huấn luyện bộ nhận lệnh: YAMNet embedding + lớp phân loại; đánh giá; xuất TFLite cho MediaPipe; kiểm tra lại bằng MediaPipe."""
from __future__ import annotations

import logging
import tempfile
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf

from .augment import augment, fragment
from .dataset import BACKGROUND, UNKNOWN, DatasetStore
from .exporter import export_tflite
from .features import YamnetEmbedder
from .jobs import JobContext
from .registry import ModelRegistry

log = logging.getLogger("voicecmd.trainer")
THRESHOLD = 0.6            # ngưỡng tin cậy mặc định khi nhận lệnh
MIN_PER_COMMAND = 3


class TrainError(ValueError):
    pass


def split_by_session(items: list[dict], val_fraction: float, rng: np.random.Generator) -> tuple[list[dict], list[dict], str]:
    """Chia tập kiểm định theo PHIÊN THU của từng nhãn (tránh cùng một lần thu nằm ở cả hai tập).
    Nhãn chỉ có một phiên thì chia ngẫu nhiên theo mẫu."""
    # nhóm theo (nhãn, giọng thật / tổng hợp): giọng thật luôn có mặt ở cả tập huấn luyện lẫn kiểm định
    by_label: dict[tuple, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for s in items:
        by_label[(s["label"], s.get("source") == "synth")][s["session"]].append(s)
    train, val, modes = [], [], set()
    for (label, _), sessions in by_label.items():
        total = sum(len(v) for v in sessions.values())
        if total < 2:
            train += [s for v in sessions.values() for s in v]
            continue
        want = max(1, round(total * val_fraction))
        if len(sessions) >= 2:
            modes.add("session")
            names = list(sessions)
            rng.shuffle(names)
            got = 0
            for name in names[:-1]:              # phiên cuối luôn ở tập huấn luyện
                if got < want and got + len(sessions[name]) <= want * 1.5:
                    val += sessions[name]; got += len(sessions[name])
                else:
                    train += sessions[name]
            train += sessions[names[-1]]
            if got == 0:                         # phiên nào cũng quá lớn: lấy ngẫu nhiên trong phiên nhỏ nhất
                small = min(names, key=lambda n: len(sessions[n]))
                pool = list(sessions[small]); rng.shuffle(pool)
                take = {s["id"] for s in pool[:want]}
                val += [s for s in pool if s["id"] in take]
                train[:] = [s for s in train if s["id"] not in take]
        else:
            modes.add("random")
            pool = [s for v in sessions.values() for s in v]; rng.shuffle(pool)
            val += pool[:want]; train += pool[want:]
    return train, val, "+".join(sorted(modes)) or "none"


def _load(store: DatasetStore, s: dict) -> np.ndarray:
    x, _ = sf.read(store.sample_path(s["id"]), dtype="float32")
    return x


def _metrics(y_true: np.ndarray, probs: np.ndarray, class_ids: list[str], commands: set[str]) -> dict:
    n = len(class_ids)
    pred = probs.argmax(1)
    cm = np.zeros((n, n), int)
    for t, p in zip(y_true, pred):
        cm[t, p] += 1
    per = {}
    for i, c in enumerate(class_ids):
        tp = cm[i, i]; fp = cm[:, i].sum() - tp; fn = cm[i, :].sum() - tp
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        per[c] = {"precision": round(prec, 3), "recall": round(rec, 3), "f1": round(2 * prec * rec / (prec + rec), 3) if prec + rec else 0.0, "support": int(cm[i].sum())}
    conf = probs.max(1)
    is_cmd_true = np.array([class_ids[t] in commands for t in y_true])
    is_cmd_pred = np.array([class_ids[p] in commands for p in pred]) & (conf >= THRESHOLD)
    neg = ~is_cmd_true
    return {
        "accuracy": round(float((pred == y_true).mean()), 4) if len(y_true) else None,
        "threshold": THRESHOLD,
        # lệnh nói ra được nhận đúng và đủ tin cậy
        "command_recall": round(float(((pred == y_true) & is_cmd_pred & is_cmd_true).sum() / max(1, is_cmd_true.sum())), 4),
        # câu khác / tiếng nền bị nhận nhầm thành lệnh
        "false_accept_rate": round(float((is_cmd_pred & neg).sum() / max(1, neg.sum())), 4),
        "per_class": per,
        "confusion": cm.tolist(),
    }


def build_head(model_type: str, input_shape: tuple, n_classes: int):
    """cnn: CNN nhỏ trên phổ log-mel [96, 64] (~24 nghìn tham số); embedding: Dense trên embedding YAMNet [1024].
    So sánh trên dữ liệu giọng Linh, chia tập theo tốc độ đọc: cnn 98% so với embedding 90% (docs/PLAN.md)."""
    import tensorflow as tf
    L = tf.keras.layers
    inp = tf.keras.Input(input_shape)
    if model_type == "cnn":
        x = L.Reshape((*input_shape, 1))(inp)
        x = L.BatchNormalization()(x)
        for filters in (16, 32, 64):
            x = L.Conv2D(filters, 3, padding="same", activation="relu")(x)
            x = L.MaxPool2D(2)(x)
        x = L.GlobalAveragePooling2D()(x)
        x = L.Dropout(0.3)(x)
    else:
        x = L.Dropout(0.3)(inp)
        x = L.Dense(128, activation="relu")(x)
        x = L.Dropout(0.3)(x)
    return tf.keras.Model(inp, L.Dense(n_classes, activation="softmax")(x))


def train(store: DatasetStore, registry: ModelRegistry, cfg, params, ctx: JobContext | None = None,
          embedder: YamnetEmbedder | None = None) -> dict:
    t0 = time.time()
    emit = (lambda *a, **k: ctx.emit(*a, **k)) if ctx else (lambda *a, **k: None)
    check = ctx.check if ctx else (lambda: None)
    rng = np.random.default_rng(params.seed)
    class_ids = store.class_ids()
    labels = {lb["id"]: lb for lb in store.labels()}
    commands = set(store.command_ids())

    # ---- 1. dữ liệu
    emit("stage", stage="data", message="Đọc dữ liệu", progress=0.02)
    items = [s for s in store.samples() if s["label"] in class_ids and (params.use_synth or s["source"] != "synth")]
    counts = {c: sum(1 for s in items if s["label"] == c) for c in class_ids}
    missing = [labels[c]["name"] for c in commands if counts[c] < MIN_PER_COMMAND]
    if missing:
        raise TrainError(f"Mỗi lệnh cần ít nhất {MIN_PER_COMMAND} mẫu. Còn thiếu: {', '.join(missing)}")
    if counts[UNKNOWN] < 2:
        raise TrainError("Cần ít nhất 2 mẫu 'Từ khác' (thu âm vài câu bất kỳ hoặc tạo dữ liệu tổng hợp)")
    real_counts = {c: sum(1 for s in items if s["label"] == c and s["source"] != "synth") for c in class_ids}
    if any(real_counts.values()):
        lacking = [labels[c]["name"] for c in class_ids if real_counts[c] < 5]
        if lacking:
            emit("log", message="⚠ Giọng thật chưa đủ cho: " + ", ".join(lacking) + " — mô hình có thể coi 'giọng người thật' là dấu hiệu của nhãn khác. "
                                "Hãy thu ≥ 5 mẫu giọng thật cho mọi nhãn (cả 'Từ khác' và 'Tiếng nền').")
    train_items, val_items, split_mode = split_by_session(items, params.val_fraction, rng)
    noises = [_load(store, s) for s in items if s["label"] == BACKGROUND]
    if not noises:   # chưa có tiếng nền: dùng nhiễu nhân tạo
        from .synth import noise
        noises = [noise(k, cfg.clip_samples, rng) for k in ("white", "pink", "brown", "hum")]
    emit("log", message=f"{len(train_items)} mẫu huấn luyện, {len(val_items)} mẫu kiểm định (chia theo {split_mode})")

    # ---- 2. đặc trưng YAMNet (+ tăng cường)
    embedder = embedder or YamnetEmbedder(cfg.yamnet_url, cfg.cache_dir)
    emit("stage", stage="features", message="Nạp YAMNet và tính đặc trưng", progress=0.05)
    embedder.model
    use_logmel = params.model_type == "cnn"
    pick = (lambda f: f[1]) if use_logmel else (lambda f: f[0])     # log-mel hoặc embedding
    Xtr, ytr, Xva, yva, va_clips = [], [], [], [], []
    total = len(train_items) * (1 + params.augment_per_sample) + len(val_items)
    done = 0
    for s in train_items:
        check()
        x = _load(store, s); yi = class_ids.index(s["label"])
        Xtr.append(pick(embedder.features_cached(x))); ytr.append(yi)
        for _ in range(params.augment_per_sample):
            Xtr.append(pick(embedder.features(augment(x, rng, noises, sr=cfg.sample_rate, is_background=s["label"] == BACKGROUND)))); ytr.append(yi)
        if s["label"] in commands and rng.random() < 0.5:     # mảnh lệnh → 'từ khác'
            frag = augment(fragment(x, rng, cfg.sample_rate), rng, noises, sr=cfg.sample_rate, is_background=True)
            Xtr.append(pick(embedder.features(frag))); ytr.append(class_ids.index(UNKNOWN))
        done += 1 + params.augment_per_sample
        if done % 20 < 1 + params.augment_per_sample:
            emit("progress", progress=0.05 + 0.45 * done / total, message=f"Đặc trưng {done}/{total}")
    for s in val_items:
        x = _load(store, s)
        Xva.append(pick(embedder.features_cached(x))); yva.append(class_ids.index(s["label"])); va_clips.append(x)
    Xtr, ytr = np.stack(Xtr), np.array(ytr)
    Xva = np.stack(Xva) if Xva else np.zeros((0, *Xtr.shape[1:]), np.float32)
    yva = np.array(yva, int)

    # ---- 3. huấn luyện lớp phân loại
    import tensorflow as tf
    tf.keras.utils.set_random_seed(params.seed)
    emit("stage", stage="train", message="Huấn luyện", progress=0.5)
    head = build_head(params.model_type, Xtr.shape[1:], len(class_ids))
    head.compile(optimizer=tf.keras.optimizers.Adam(params.learning_rate), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    freq = np.bincount(ytr, minlength=len(class_ids)).astype(float)
    class_weight = {i: float(len(ytr) / (len(class_ids) * f)) for i, f in enumerate(freq) if f > 0}
    history = []

    class Report(tf.keras.callbacks.Callback):
        def on_epoch_end(self, epoch, logs=None):
            check()
            row = {k: round(float(v), 4) for k, v in (logs or {}).items()}
            row["epoch"] = epoch + 1
            history.append(row)
            emit("epoch", progress=0.5 + 0.35 * (epoch + 1) / params.epochs, message=f"Epoch {epoch + 1}/{params.epochs}", **row)

    has_val = len(yva) > 0
    head.fit(Xtr, ytr, epochs=params.epochs, batch_size=32, verbose=0, class_weight=class_weight,
             validation_data=(Xva, yva) if has_val else None,
             callbacks=[Report()] + ([tf.keras.callbacks.EarlyStopping("val_loss", patience=20, restore_best_weights=True)] if has_val else []))

    # ---- 4. đánh giá
    emit("stage", stage="evaluate", message="Đánh giá", progress=0.86)
    probs = head.predict(Xva, verbose=0) if has_val else None
    metrics = _metrics(yva, probs, class_ids, commands) if has_val else {}
    real = np.array([s["source"] != "synth" for s in val_items], bool)
    if has_val and real.any():   # chỉ tính trên mẫu giọng thật (thu âm / tải lên) — con số quan trọng nhất
        metrics["real_accuracy"] = round(float((probs[real].argmax(1) == yva[real]).mean()), 4)
        metrics["real_val_samples"] = int(real.sum())

    # ---- 5. xuất TFLite + metadata MediaPipe, kiểm tra lại bằng MediaPipe
    emit("stage", stage="export", message="Xuất mô hình cho MediaPipe", progress=0.9)
    model_bytes = export_tflite(embedder.model, head, class_ids, sample_rate=cfg.sample_rate, clip_samples=cfg.clip_samples,
                                feature="logmel" if use_logmel else "embedding", quantize=params.quantize)
    agreement = None
    if va_clips:
        from .inference import Recognizer
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "m.tflite"; p.write_bytes(model_bytes)
            rec = Recognizer(p, cfg.sample_rate)
            mp_pred = [class_ids.index(max(sc := rec.scores(x), key=sc.get)) for x in va_clips]
            rec.close()
        agreement = round(float((np.array(mp_pred) == yva).mean()), 4)
        metrics["mediapipe_accuracy"] = agreement
    emit("stage", stage="save", message="Lưu phiên bản", progress=0.97)
    info = {
        "params": params.model_dump() if hasattr(params, "model_dump") else dict(params.__dict__),
        "metrics": {k: v for k, v in metrics.items() if k != "confusion"},
        "confusion": metrics.get("confusion"),
        "history": history,
        "dataset": {"real_counts": real_counts, "train": len(train_items), "train_with_augment": int(len(ytr)), "val": len(val_items), "split": split_mode, "counts": counts},
        "train_seconds": round(time.time() - t0, 1),
    }
    label_rows = [{"id": c, "name": labels[c]["name"], "kind": labels[c]["kind"]} for c in class_ids]
    saved = registry.save(registry.next_version(), model_bytes, label_rows, info)
    emit("done", progress=1.0, message=f"Xong: {saved['version']}")
    return {"version": saved["version"], "metrics": info["metrics"], "train_seconds": info["train_seconds"]}
