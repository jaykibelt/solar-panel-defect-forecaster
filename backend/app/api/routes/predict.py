from io import BytesIO
from pathlib import Path

from fastapi import APIRouter, File, HTTPException, UploadFile, status
from PIL import Image, UnidentifiedImageError

from app.ml.cnn.inference import predict_image
from app.schemas.predict import ClassificationResponse

router = APIRouter(prefix="/predict", tags=["Prediction"])

MAX_UPLOAD_SIZE_BYTES = 10 * 1024 * 1024  # 10 MB
CHUNK_SIZE_BYTES = 1024 * 1024  # 1 MB
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png"}
ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/jpg", "image/png", "application/octet-stream"}
ALLOWED_IMAGE_FORMATS = {"JPEG", "PNG"}


async def _read_upload_with_limit(upload: UploadFile, max_bytes: int) -> bytes:
    """Read uploaded file bytes while enforcing a maximum byte limit."""
    chunks: list[bytes] = []
    total_size = 0

    while True:
        chunk = await upload.read(CHUNK_SIZE_BYTES)
        if not chunk:
            break
        total_size += len(chunk)
        if total_size > max_bytes:
            raise HTTPException(
                status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                detail=f"Uploaded image exceeds the maximum allowed size of {max_bytes // (1024 * 1024)} MB.",
            )
        chunks.append(chunk)

    return b"".join(chunks)


def _validate_and_decode_image(upload: UploadFile, image_bytes: bytes) -> Image.Image:
    """Validate uploaded metadata and decode image bytes into a verified PIL Image."""
    suffix = Path(upload.filename or "").suffix.lower()
    if suffix and suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail="Unsupported file extension. Only JPEG, JPG, and PNG images are supported.",
        )

    if upload.content_type and upload.content_type.lower() not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail="Unsupported media type. Only JPEG, JPG, and PNG images are supported.",
        )

    if not image_bytes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded image file is empty.",
        )

    try:
        with Image.open(BytesIO(image_bytes)) as verified_image:
            image_format = verified_image.format
            verified_image.verify()
    except (UnidentifiedImageError, OSError, SyntaxError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid or corrupted image file.",
        ) from exc

    if image_format not in ALLOWED_IMAGE_FORMATS:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail="Unsupported image format. Only JPEG, JPG, and PNG images are supported.",
        )

    try:
        decoded_image = Image.open(BytesIO(image_bytes))
        decoded_image.load()
    except (UnidentifiedImageError, OSError, SyntaxError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid or corrupted image file.",
        ) from exc

    return decoded_image


@router.post("/classify", response_model=ClassificationResponse)
async def classify_solar_panel(file: UploadFile = File(...)) -> ClassificationResponse:
    """Classify an uploaded solar panel image as Defect or No-Anomaly."""
    image_bytes = await _read_upload_with_limit(file, MAX_UPLOAD_SIZE_BYTES)
    decoded_image = _validate_and_decode_image(file, image_bytes)

    try:
        prediction = predict_image(decoded_image)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Model inference failed.",
        ) from exc
    finally:
        decoded_image.close()

    return ClassificationResponse(**prediction)
