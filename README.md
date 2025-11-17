# Flood-Model Service 🌊

Microservicio de inferencia para clasificación de imágenes de inundaciones utilizando Deep Learning. Proporciona una API REST para determinar si una imagen contiene evidencia de inundación.

## 🏗️ Arquitectura

El servicio implementa una arquitectura de microservicio de inferencia en capas:

```
API Layer (FastAPI Routes)
    ↓
Preprocessing Layer (Image Validation & Transformation)
    ↓
Model Layer (ONNX Inference)
    ↓
Postprocessing Layer (Confidence Scores & JSON Formatting)
```

### Estructura del Proyecto

```
Flood-Model/
├── app/
│   ├── api/                    # Endpoints REST
│   │   └── routes.py
│   ├── controller/             # Orquestación del pipeline
│   │   └── flood_ml_controller.py
│   ├── preprocessing/          # Transformación de imágenes
│   │   └── image_preprocessor.py
│   ├── model/                  # Inferencia del modelo
│   │   └── flood_ml_model.py
│   ├── postprocessing/         # Formateo de respuestas
│   │   └── response_formatter.py
│   ├── siglip_flood.onnx      # Modelo ONNX
│   └── main.py                # Aplicación FastAPI
├── requirements.txt
└── README.md
```

## 🛠️ Tecnologías

- **Framework Web**: FastAPI 0.117.0
- **Runtime**: Python 3.10+
- **Inferencia**: ONNX Runtime
- **Procesamiento de Imágenes**: 
  - Pillow 10.0.0
  - torchvision (transforms)
  - NumPy 1.24+
- **Deep Learning**: PyTorch 2.0+ (para preprocessing/postprocessing)
- **Servidor ASGI**: Uvicorn 0.37.0

## 🚀 Instalación

### 1. Clonar el repositorio

```bash
git clone <repository-url>
cd Flood-Model
```

### 2. Crear entorno virtual

```bash
python -m venv .venv
```

### 3. Activar entorno virtual

**Windows (PowerShell):**
```powershell
.\.venv\Scripts\Activate.ps1
```

**Linux/Mac:**
```bash
source .venv/bin/activate
```

### 4. Instalar dependencias

```bash
pip install -r requirements.txt
```

## ▶️ Ejecución

### Modo Desarrollo

```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

### Modo Producción

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 4
```

### Con Gunicorn (Producción)

```bash
gunicorn app.main:app --workers 4 --worker-class uvicorn.workers.UvicornWorker --bind 0.0.0.0:8000
```

## 📡 API Endpoints

### Health Check

```http
GET /healthz
```

**Respuesta:**
```json
{
  "status": "ok"
}
```

### Clasificación de Imagen

```http
POST /api/classify-image
Content-Type: multipart/form-data
```

**Parámetros:**
- `image` (file): Imagen en formato JPG/PNG

**Respuesta:**
```json
{
  "prediction": {
    "flooded": 0.923,
    "non_flooded": 0.077
  }
}
```

### Ejemplo con cURL

```bash
curl -X POST "http://localhost:8000/api/classify-image" \
  -F "image=@/path/to/image.jpg"
```

### Ejemplo con Python

```python
import httpx

async with httpx.AsyncClient() as client:
    with open("image.jpg", "rb") as f:
        files = {"image": ("image.jpg", f, "image/jpeg")}
        response = await client.post(
            "http://localhost:8000/api/classify-image",
            files=files
        )
        print(response.json())
```

## 🤖 Modelo

### Referencia del Modelo

<!-- Agregar aquí la referencia del modelo utilizado -->

### Especificaciones

- **Formato**: ONNX (Open Neural Network Exchange)
- **Input**: Imágenes RGB de 224x224 píxeles
- **Output**: Logits para 2 clases (flooded/non_flooded)
- **Normalización**: Media [0.5, 0.5, 0.5], Std [0.5, 0.5, 0.5]

## 📊 Umbrales de Clasificación

El servicio retorna probabilidades para ambas clases. Los umbrales recomendados son:

- **Flooded**: `flooded >= 0.7314`
- **Uncertain**: `0.55 < flooded < 0.7314`
- **Non-flooded**: `flooded <= 0.55`

> Nota: Estos umbrales se aplican en el servicio consumidor (Chat-Bot), no en este microservicio.

## 🔧 Configuración

El servicio utiliza paths relativos para el modelo ONNX. Asegúrate de que `siglip_flood.onnx` esté en `app/siglip_flood.onnx`.

## 📝 Licencia

[Especificar licencia]

## 👥 Contribuidores

[Agregar contribuidores]
