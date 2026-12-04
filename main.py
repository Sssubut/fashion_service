from contextlib import asynccontextmanager
from io import BytesIO
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import HTMLResponse
from PIL import Image, ImageOps, UnidentifiedImageError
from tensorflow import keras

MODEL_PATH = Path("fashion_mnist_cnn.keras")

CLASSES = [
    "Футболка / топ",
    "Брюки",
    "Пуловер",
    "Платье",
    "Пальто",
    "Сандалии",
    "Рубашка",
    "Кроссовки",
    "Сумка",
    "Ботильоны",
]

ml_models = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not MODEL_PATH.is_file():
        raise RuntimeError(
            f"Файл модели {MODEL_PATH} не найден. Сначала запустите train.py"
        )
    ml_models["cnn"] = keras.models.load_model(MODEL_PATH)
    yield
    ml_models.clear()


app = FastAPI(
    title="Fashion-MNIST Classifier API",
    description="Веб-сервис классификации одежды, обуви и аксессуаров на базе CNN",
    lifespan=lifespan,
)


def prepare_image(img: Image.Image, *, invert: bool = True) -> np.ndarray:
    """PIL-изображение -> float32 [1, 28, 28, 1], значения от 0 до 1."""
    gray = ImageOps.exif_transpose(img).convert("L")
    gray = gray.resize((28, 28), resample=Image.Resampling.LANCZOS)
    pixels = np.asarray(gray, dtype=np.float32)
    if invert:
        pixels = 255.0 - pixels
    return (pixels / 255.0)[None, ..., None]


@app.get("/", response_class=HTMLResponse)
async def index():
    return """
    <!DOCTYPE html>
<html lang="ru">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Классификация одежды — Fashion-MNIST</title>
    <style>
        * {
            box-sizing: border-box;
            margin: 0;
            padding: 0;
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
        }
        body {
            background-color: #f3f4f6;
            color: #1f2937;
            display: flex;
            justify-content: center;
            padding: 40px 16px;
        }
        .card {
            background: #ffffff;
            width: 100%;
            max-width: 540px;
            border-radius: 14px;
            padding: 28px;
            box-shadow: 0 4px 20px rgba(0, 0, 0, 0.08);
        }
        h1 {
            font-size: 22px;
            margin-bottom: 6px;
        }
        .subtitle {
            font-size: 14px;
            color: #6b7280;
            margin-bottom: 20px;
        }
        .upload-zone {
            border: 2px dashed #cbd5e1;
            border-radius: 10px;
            padding: 24px;
            text-align: center;
            cursor: pointer;
            transition: border-color 0.2s, background-color 0.2s;
            background-color: #f8fafc;
        }
        .upload-zone:hover, .upload-zone.dragover {
            border-color: #2563eb;
            background-color: #eff6ff;
        }
        .upload-zone p {
            font-size: 15px;
            color: #374151;
            margin-bottom: 4px;
        }
        .upload-zone span {
            font-size: 12px;
            color: #6b7280;
        }
        .preview-box {
            display: none;
            margin-top: 16px;
            text-align: center;
            background: #f9fafb;
            border: 1px solid #e5e7eb;
            border-radius: 10px;
            padding: 14px;
        }
        .preview-box img {
            max-width: 100%;
            max-height: 240px;
            border-radius: 8px;
            object-fit: contain;
        }
        .file-info {
            margin-top: 8px;
            font-size: 13px;
            color: #4b5563;
        }
        .option-row {
            display: flex;
            align-items: center;
            gap: 8px;
            margin: 18px 0;
            font-size: 14px;
            cursor: pointer;
            user-select: none;
        }
        .option-row input {
            width: 16px;
            height: 16px;
            cursor: pointer;
        }
        .btn {
            width: 100%;
            padding: 12px;
            background-color: #2563eb;
            color: #ffffff;
            border: none;
            border-radius: 8px;
            font-size: 15px;
            font-weight: 600;
            cursor: pointer;
            transition: background-color 0.2s;
        }
        .btn:hover:not(:disabled) {
            background-color: #1d4ed8;
        }
        .btn:disabled {
            background-color: #93c5fd;
            cursor: not-allowed;
        }
        .error-box {
            display: none;
            margin-top: 16px;
            padding: 12px;
            background-color: #fef2f2;
            border: 1px solid #fecaca;
            color: #b91c1c;
            border-radius: 8px;
            font-size: 14px;
        }
        .result-section {
            display: none;
            margin-top: 24px;
            border-top: 1px solid #e5e7eb;
            padding-top: 20px;
        }
        .main-prediction {
            background-color: #eff6ff;
            border: 1px solid #bfdbfe;
            border-radius: 10px;
            padding: 16px;
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 18px;
        }
        .pred-label {
            font-size: 12px;
            text-transform: uppercase;
            letter-spacing: 0.5px;
            color: #1e40af;
            margin-bottom: 4px;
        }
        .pred-class {
            font-size: 20px;
            font-weight: 700;
            color: #111827;
        }
        .pred-conf {
            font-size: 22px;
            font-weight: 700;
            color: #2563eb;
        }
        .prob-title {
            font-size: 14px;
            font-weight: 600;
            margin-bottom: 10px;
            color: #374151;
        }
        .prob-item {
            margin-bottom: 10px;
        }
        .prob-header {
            display: flex;
            justify-content: space-between;
            font-size: 13px;
            margin-bottom: 4px;
        }
        .prob-bar-bg {
            width: 100%;
            height: 8px;
            background-color: #e5e7eb;
            border-radius: 999px;
            overflow: hidden;
        }
        .prob-bar-fill {
            height: 100%;
            background-color: #94a3b8;
            border-radius: 999px;
            transition: width 0.3s ease;
        }
        .prob-item.top .prob-bar-fill {
            background-color: #2563eb;
        }
        .prob-item.top .prob-header {
            font-weight: 600;
            color: #111827;
        }
        details {
            margin-top: 16px;
            font-size: 13px;
            color: #6b7280;
        }
        summary {
            cursor: pointer;
            margin-bottom: 8px;
        }
        pre {
            background: #f3f4f6;
            padding: 12px;
            border-radius: 8px;
            overflow-x: auto;
            color: #1f2937;
            font-size: 12px;
        }
        .footer-link {
            display: inline-block;
            margin-top: 20px;
            font-size: 13px;
            color: #2563eb;
            text-decoration: none;
        }
        .footer-link:hover {
            text-decoration: underline;
        }
    </style>
</head>
<body>
    <div class="card">
        <h1>Классификация одежды</h1>
        <p class="subtitle">Загрузите фотографию вещи для распознавания моделью Fashion-MNIST</p>

        <div class="upload-zone" id="uploadZone">
            <p>Нажмите для выбора файла или перетащите фото сюда</p>
            <span>Поддерживаются JPG, PNG, WEBP</span>
            <input type="file" id="fileInput" accept="image/*" hidden>
        </div>

        <div class="preview-box" id="previewBox">
            <img id="previewImg" src="" alt="Предпросмотр">
            <div class="file-info" id="fileInfo"></div>
        </div>

        <label class="option-row">
            <input type="checkbox" id="invertCheckbox" checked>
            <span>Инвертировать цвета (включите для тёмной одежды на светлом фоне)</span>
        </label>

        <button class="btn" id="predictBtn" disabled>Распознать</button>

        <div class="error-box" id="errorBox"></div>

        <div class="result-section" id="resultSection">
            <div class="main-prediction">
                <div>
                    <div class="pred-label">Результат</div>
                    <div class="pred-class" id="predClass">—</div>
                </div>
                <div class="pred-conf" id="predConf">0%</div>
            </div>

            <div class="prob-title">Вероятности по классам:</div>
            <div id="probList"></div>

            <details>
                <summary>Показать сырой JSON-ответ</summary>
                <pre id="rawJson"></pre>
            </details>
        </div>

        <a href="/docs" class="footer-link">Открыть документацию Swagger UI (/docs)</a>
    </div>

    <script>
        const uploadZone = document.getElementById('uploadZone');
        const fileInput = document.getElementById('fileInput');
        const previewBox = document.getElementById('previewBox');
        const previewImg = document.getElementById('previewImg');
        const fileInfo = document.getElementById('fileInfo');
        const invertCheckbox = document.getElementById('invertCheckbox');
        const predictBtn = document.getElementById('predictBtn');
        const errorBox = document.getElementById('errorBox');
        const resultSection = document.getElementById('resultSection');
        const predClass = document.getElementById('predClass');
        const predConf = document.getElementById('predConf');
        const probList = document.getElementById('probList');
        const rawJson = document.getElementById('rawJson');

        let selectedFile = null;

        function handleFile(file) {
            if (!file || !file.type.startsWith('image/')) {
                showError('Пожалуйста, выберите файл изображения.');
                return;
            }
            selectedFile = file;
            errorBox.style.display = 'none';
            resultSection.style.display = 'none';

            previewImg.src = URL.createObjectURL(file);
            fileInfo.textContent = `${file.name} (${(file.size / 1024).toFixed(1)} КБ)`;
            previewBox.style.display = 'block';
            predictBtn.disabled = false;
        }

        function showError(message) {
            errorBox.textContent = message;
            errorBox.style.display = 'block';
        }

        uploadZone.addEventListener('click', () => fileInput.click());

        fileInput.addEventListener('change', (e) => {
            if (e.target.files.length > 0) {
                handleFile(e.target.files[0]);
            }
        });

        uploadZone.addEventListener('dragover', (e) => {
            e.preventDefault();
            uploadZone.classList.add('dragover');
        });

        uploadZone.addEventListener('dragleave', () => {
            uploadZone.classList.remove('dragover');
        });

        uploadZone.addEventListener('drop', (e) => {
            e.preventDefault();
            uploadZone.classList.remove('dragover');
            if (e.dataTransfer.files.length > 0) {
                handleFile(e.dataTransfer.files[0]);
            }
        });

        predictBtn.addEventListener('click', async () => {
            if (!selectedFile) return;

            predictBtn.disabled = true;
            predictBtn.textContent = 'Распознавание...';
            errorBox.style.display = 'none';

            const formData = new FormData();
            formData.append('file', selectedFile);

            const invert = invertCheckbox.checked;

            try {
                const response = await fetch(`/predict?invert=${invert}`, {
                    method: 'POST',
                    body: formData
                });

                if (!response.ok) {
                    const errData = await response.json().catch(() => ({}));
                    throw new Error(errData.detail || `Ошибка сервера: ${response.status}`);
                }

                const data = await response.json();
                renderResult(data);
            } catch (err) {
                showError(err.message || 'Не удалось выполнить запрос к серверу.');
            } finally {
                predictBtn.disabled = false;
                predictBtn.textContent = 'Распознать';
            }
        });

        function renderResult(data) {
            predClass.textContent = data.class_name;
            predConf.textContent = `${data.confidence}%`;
            rawJson.textContent = JSON.stringify(data, null, 2);

            probList.innerHTML = '';
            const sorted = Object.entries(data.probabilities).sort((a, b) => b[1] - a[1]);

            sorted.forEach(([label, prob], index) => {
                const item = document.createElement('div');
                item.className = index === 0 ? 'prob-item top' : 'prob-item';
                item.innerHTML = `
                    <div class="prob-header">
                        <span>${label}</span>
                        <span>${prob}%</span>
                    </div>
                    <div class="prob-bar-bg">
                        <div class="prob-bar-fill" style="width: ${prob}%"></div>
                    </div>
                `;
                probList.appendChild(item);
            });

            resultSection.style.display = 'block';
        }
    </script>
</body>
</html>
    """


@app.get("/classes")
async def get_classes():
    return {"classes": {i: name for i, name in enumerate(CLASSES)}}


@app.post("/predict")
async def predict(
    file: UploadFile = File(..., description="Файл изображения одежды"),
    invert: bool = Query(
        True,
        description="Инвертировать изображение (True — для светлого фона, False — для чёрного фона)",
    ),
):
    content = await file.read()
    try:
        with Image.open(BytesIO(content)) as opened:
            img = opened.copy()
    except UnidentifiedImageError:
        raise HTTPException(status_code=400, detail="Загруженный файл не является корректным изображением")

    x = prepare_image(img, invert=invert)
    probabilities = ml_models["cnn"].predict(x, verbose=0)[0]
    predicted_class = int(np.argmax(probabilities))

    return {
        "filename": file.filename,
        "class_id": predicted_class,
        "class_name": CLASSES[predicted_class],
        "confidence": round(float(probabilities[predicted_class]) * 100, 2),
        "probabilities": {
            CLASSES[i]: round(float(prob) * 100, 2)
            for i, prob in enumerate(probabilities)
        },
    }