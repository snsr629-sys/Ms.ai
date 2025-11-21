# -*- coding: utf-8 -*-
"""
كود كامل متكامل: تدريب نموذج LSTM آمن + تقييم شامل + حفظ ببصمة SHA256 + واجهة API محصّنة بـ JWT وRate limiting
- ضع data.csv بجانب هذا الملف.
- شغّل: python main.py  (للتدريب أولاً)
- ثم شغّل API: python main.py --serve
"""

import os
import sys
import json
import time
import hashlib
import logging
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, LSTM, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc
from sklearn.preprocessing import StandardScaler

# ===== إعداد السجلات =====
logging.basicConfig(level=logging.INFO, format='[%(asctime)s] %(levelname)s - %(message)s')
logger = logging.getLogger("full_secure_lstm")

# ===== إعدادات عامة =====
SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

# مسارات
DATA_PATH = Path("data.csv").resolve()
MODEL_DIR = Path("secure_savedmodel").resolve()
MODEL_DIR.mkdir(parents=True, exist_ok=True)
SCALER_PATH = MODEL_DIR / "scaler.npy"
MODEL_SIGNATURE_PATH = MODEL_DIR / "model.sha256"
CONFIG_PATH = MODEL_DIR / "config.json"

# إعدادات تدريب
EPOCHS = 50
BATCH_SIZE = 64
VAL_SIZE = 0.2
LEARNING_RATE = 0.001
PATIENCE_ES = 10
PATIENCE_RLR = 5
MIN_LR = 1e-6

# إعدادات أمان للقراءة
MAX_CSV_SIZE_MB = 200

# ===== دوال مساعدة =====
def safe_read_csv(path: Path, max_mb: int) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"لم يتم العثور على ملف البيانات: {path}")
    if path.stat().st_size > max_mb * 1024 * 1024:
        raise ValueError("حجم ملف CSV يتجاوز الحد المسموح.")
    df = pd.read_csv(path)
    return df

def validate_and_clean(df: pd.DataFrame, target_col: str) -> pd.DataFrame:
    if target_col not in df.columns:
        raise ValueError(f"عمود الهدف '{target_col}' غير موجود.")
    df = df.drop_duplicates()
    df = df.replace([np.inf, -np.inf], np.nan)
    for col in df.columns:
        if col == target_col:
            continue
        if df[col].dtype.kind in "biu":  # أعداد صحيحة
            df[col] = df[col].fillna(df[col].median())
        elif df[col].dtype.kind in "fc":  # أعداد عشرية
            df[col] = df[col].fillna(df[col].median())
        else:
            # تحويل النصوص إلى أكواد فئات
            df[col] = df[col].astype("category").cat.codes
            df[col] = df[col].fillna(0)
    y = df[target_col]
    if not set(y.unique()).issubset({0, 1}):
        raise ValueError("الهدف يجب أن يكون ثنائيًا (0/1).")
    return df

def create_model(input_shape, lr: float):
    model = Sequential(name="secure_lstm_classifier")
    model.add(LSTM(128, return_sequences=True, input_shape=input_shape))
    model.add(Dropout(0.3))
    model.add(BatchNormalization())

    model.add(LSTM(64))
    model.add(Dropout(0.3))
    model.add(BatchNormalization())

    model.add(Dense(64, activation='relu'))
    model.add(Dropout(0.3))
    model.add(Dense(1, activation='sigmoid'))

    model.compile(loss='binary_crossentropy', optimizer=Adam(learning_rate=lr), metrics=['accuracy'])
    return model

def sha256_dir(path: Path) -> str:
    h = hashlib.sha256()
    for root, _, files in os.walk(path):
        for f in sorted(files):
            fp = Path(root) / f
            with open(fp, "rb") as fh:
                while True:
                    chunk = fh.read(8192)
                    if not chunk:
                        break
                    h.update(chunk)
    return h.hexdigest()

# ===== مرحلة التدريب والتقييم والحفظ =====
def train_and_save():
    # تحميل وتنظيف
    data = safe_read_csv(DATA_PATH, MAX_CSV_SIZE_MB)
    data = validate_and_clean(data, target_col="target")

    # فصل الخصائص والهدف
    X = data.drop("target", axis=1)
    y = data["target"].astype(int)

    # تقسيم وتطبيع
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X, y, test_size=VAL_SIZE, random_state=SEED, stratify=y
    )
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train_raw)
    X_test = scaler.transform(X_test_raw)

    # حفظ معاملات المُطبع
    np.save(SCALER_PATH, {"mean_": scaler.mean_, "scale_": scaler.scale_}, allow_pickle=True)

    # إعادة تشكيل لـ LSTM
    X_train = X_train.reshape((X_train.shape[0], X_train.shape[1], 1))
    X_test = X_test.reshape((X_test.shape[0], X_test.shape[1], 1))

    # بناء النموذج
    model = create_model((X_train.shape[1], 1), LEARNING_RATE)

    # Callbacks
    early_stopping = EarlyStopping(monitor='val_loss', patience=PATIENCE_ES, restore_best_weights=True)
    model_checkpoint = ModelCheckpoint(str(MODEL_DIR / "best.h5"), monitor='val_loss', save_best_only=True, mode='min')
    reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=PATIENCE_RLR, min_lr=MIN_LR)

    # تدريب
    history = model.fit(
        X_train, y_train,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        validation_data=(X_test, y_test),
        callbacks=[early_stopping, model_checkpoint, reduce_lr],
        verbose=1
    )

    # تقييم
    loss, accuracy = model.evaluate(X_test, y_test, verbose=0)
    logger.info(f"Final Test Accuracy: {accuracy:.4f} | Loss: {loss:.4f}")

    pred_probs = model.predict(X_test)
    predictions = (pred_probs > 0.5).astype("int32")

    print("\nClassification Report:")
    print(classification_report(y_test, predictions))
    cm = confusion_matrix(y_test, predictions)
    print("\nConfusion Matrix:")
    print(cm)

    fpr, tpr, thresholds = roc_curve(y_test, pred_probs)
    roc_auc = auc(fpr, tpr)
    logger.info(f"ROC AUC: {roc_auc:.4f}")

    # الرسوم البيانية وحفظها
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'], label='Train Acc')
    plt.plot(history.history['val_accuracy'], label='Val Acc')
    plt.title('Accuracy over Epochs'); plt.xlabel('Epoch'); plt.ylabel('Accuracy'); plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'], label='Train Loss')
    plt.plot(history.history['val_loss'], label='Val Loss')
    plt.title('Loss over Epochs'); plt.xlabel('Epoch'); plt.ylabel('Loss'); plt.legend()
    plt.tight_layout(); plt.savefig(MODEL_DIR / "training_curves.png"); plt.close()

    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Predicted 0', 'Predicted 1'],
                yticklabels=['Actual 0', 'Actual 1'])
    plt.title('Confusion Matrix'); plt.xlabel('Predicted'); plt.ylabel('Actual')
    plt.tight_layout(); plt.savefig(MODEL_DIR / "confusion_matrix.png"); plt.close()

    train_acc = history.history['accuracy'][-1]
    val_acc = history.history['val_accuracy'][-1]
    plt.figure(figsize=(6,5))
    plt.bar(['Train Accuracy', 'Validation Accuracy'], [train_acc, val_acc], color=['skyblue','orange'])
    plt.title('Training vs Validation Accuracy'); plt.ylabel('Accuracy'); plt.ylim(0,1)
    plt.tight_layout(); plt.savefig(MODEL_DIR / "acc_bar.png"); plt.close()

    train_loss = history.history['loss'][-1]
    val_loss = history.history['val_loss'][-1]
    plt.figure(figsize=(6,5))
    plt.bar(['Train Loss', 'Validation Loss'], [train_loss, val_loss], color=['green','red'])
    plt.title('Training vs Validation Loss'); plt.ylabel('Loss')
    plt.tight_layout(); plt.savefig(MODEL_DIR / "loss_bar.png"); plt.close()

    plt.figure(figsize=(6,6))
    plt.plot(fpr, tpr, color='blue', lw=2, label=f'ROC (AUC = {roc_auc:.2f})')
    plt.plot([0,1], [0,1], color='gray', linestyle='--')
    plt.title('ROC Curve'); plt.xlabel('False Positive Rate'); plt.ylabel('True Positive Rate')
    plt.legend(loc="lower right"); plt.tight_layout(); plt.savefig(MODEL_DIR / "roc_curve.png"); plt.close()

    # حفظ النموذج بصيغة SavedModel + بصمة
    tf.saved_model.save(model, str(MODEL_DIR / "savedmodel"))
    model_hash = sha256_dir(MODEL_DIR / "savedmodel")
    MODEL_SIGNATURE_PATH.write_text(model_hash, encoding="utf-8")

    # حفظ تكوين الإدخال
    CONFIG_PATH.write_text(json.dumps({
        "input_features": list(X.columns),
        "seed": SEED,
        "roc_auc": float(roc_auc)
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    logger.info(f"Model saved at {MODEL_DIR / 'savedmodel'} with SHA256: {model_hash}")
    print("تم إنجاز التدريب والحفظ. النتائج والرسوم في:", MODEL_DIR)

# ===== واجهة API محصّنة =====
def serve_api():
    # تأجيل الاستيراد لتقليل زمن بدء التدريب
    from fastapi import FastAPI, HTTPException, Request
    from fastapi.middleware.cors import CORSMiddleware
    from pydantic import BaseModel, conlist
    import uvicorn
    import jwt  # PyJWT

    # إعدادات أمان API من البيئة
    ALLOWED_ORIGINS = json.loads(os.environ.get("ALLOWED_ORIGINS", "[]"))
    JWT_SECRET = os.environ.get("JWT_SECRET")
    JWT_ALG = "HS256"
    RATE_LIMIT_MAX = int(os.environ.get("RATE_LIMIT_MAX", "30"))
    RATE_LIMIT_WINDOW = int(os.environ.get("RATE_LIMIT_WINDOW", "60"))

    # تحقق من البصمة وحمل النموذج
    def verify_model_signature(model_path: Path, signature_path: Path):
        if not signature_path.exists():
            raise RuntimeError("ملف بصمة النموذج غير موجود.")
        expected = signature_path.read_text(encoding="utf-8").strip()
        current = sha256_dir(model_path)
        if current != expected:
            raise RuntimeError("فشل التحقق من بصمة النموذج. احتمال عبث.")
        logger.info("تم التحقق من بصمة النموذج بنجاح.")

    if not CONFIG_PATH.exists() or not SCALER_PATH.exists() or not (MODEL_DIR / "savedmodel").exists():
        raise RuntimeError("النموذج أو ملفات الضبط غير موجودة. شغّل التدريب أولاً.")

    # تحميل إعدادات و المُطبع
    CONFIG = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    FEATURES = CONFIG["input_features"]
    scaler_params = np.load(SCALER_PATH, allow_pickle=True).item()
    scaler_mean = scaler_params["mean_"]
    scaler_scale = scaler_params["scale_"]

    # تحقق ثم حمل النموذج
    verify_model_signature(MODEL_DIR / "savedmodel", MODEL_SIGNATURE_PATH)
    inference_model = tf.saved_model.load(str(MODEL_DIR / "savedmodel"))
    infer_fn = inference_model.signatures["serving_default"]

    # تهيئة API
    API = FastAPI(title="Secure LSTM API", version="1.0.0")

    API.add_middleware(
        CORSMiddleware,
        allow_origins=ALLOWED_ORIGINS,
        allow_credentials=True,
        allow_methods=["POST"],
        allow_headers=["Authorization", "Content-Type"]
    )

    class PredictRequest(BaseModel):
        features: conlist(float, min_items=len(FEATURES), max_items=len(FEATURES))

    class TokenRequest(BaseModel):
        user_id: str

    rate_store: Dict[str, List[float]] = {}

    def check_rate_limit(client_id: str) -> bool:
        now = time.time()
        window_start = now - RATE_LIMIT_WINDOW
        timestamps = [t for t in rate_store.get(client_id, []) if t >= window_start]
        if len(timestamps) >= RATE_LIMIT_MAX:
            rate_store[client_id] = timestamps
            return False
        timestamps.append(now)
        rate_store[client_id] = timestamps
        return True

    def require_auth(request: Request):
        if not JWT_SECRET:
            raise HTTPException(status_code=500, detail="JWT غير مضبوط.")
        auth = request.headers.get("Authorization", "")
        if not auth.startswith("Bearer "):
            raise HTTPException(status_code=401, detail="مصادقة Bearer مطلوبة.")
        token = auth.split(" ", 1)[1]
        try:
            jwt.decode(token, JWT_SECRET, algorithms=[JWT_ALG])
        except Exception:
            raise HTTPException(status_code=401, detail="رمز JWT غير صالح.")

    @API.post("/token")
    def issue_token(req: TokenRequest):
        if not JWT_SECRET:
            raise HTTPException(status_code=500, detail="JWT غير مضبوط.")
        payload = {"sub": req.user_id, "iat": int(time.time())}
        token = jwt.encode(payload, JWT_SECRET, algorithm=JWT_ALG)
        return {"token": token}

    @API.post("/predict")
    def predict(req: PredictRequest, request: Request):
        require_auth(request)
        client_id = request.client.host if request.client else "unknown"
        if not check_rate_limit(client_id):
            raise HTTPException(status_code=429, detail="تم تجاوز حد الطلبات.")

        if len(req.features) != len(scaler_mean):
            raise HTTPException(status_code=400, detail="عدد الميزات غير مطابق.")

        # تطبيع وإعادة تشكيل
        x = np.array(req.features, dtype=np.float32)
        x = (x - scaler_mean) / (scaler_scale + 1e-12)
        x = x.reshape((1, x.shape[0], 1))

        try:
            tf_out = infer_fn(tf.constant(x))
            out_key = list(tf_out.keys())[0]
            prob = float(tf_out[out_key].numpy().flatten()[0])
        except Exception:
            logger.exception("فشل الاستدلال")
            raise HTTPException(status_code=500, detail="خطأ في الاستدلال.")

        pred = int(prob > 0.5)
        return {"probability": prob, "prediction": pred}

    # تشغيل الخادم
    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", "8000"))
    logger.info(f"تشغيل API على {host}:{port}")
    uvicorn.run(API, host=host, port=port)

# ===== نقطة الدخول =====
if __name__ == "__main__":
    if "--serve" in sys.argv:
        serve_api()
    else:
        train_and_save()
        print("\nلتشغيل الـ API بعد التدريب: python main.py --serve")
