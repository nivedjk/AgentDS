"""Dataset upload + listing endpoints.

Accepts a raw .csv file, persists it to local disk under a UUID, and hands back
an id the rest of the pipeline can use to locate it later. Upload only stores
the file - it does not run anything. Running the pipeline (all stages, via
POST /{id}/pipeline/run, or one stage at a time via each stage's own POST
endpoint) is always an explicit, separate call.
"""

from fastapi import APIRouter, File, HTTPException, UploadFile

from app.storage.dataset_store import list_datasets, save_dataset

router = APIRouter(prefix="/datasets", tags=["datasets"])


@router.post("/upload")
async def upload_dataset(file: UploadFile = File(...)) -> dict[str, str]:
    filename = file.filename or ""
    if not filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only .csv files are accepted.")

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    dataset_id = save_dataset(filename, content)
    return {"dataset_id": dataset_id, "filename": filename}


@router.get("")
def get_datasets(include_derived: bool = False) -> list[dict]:
    """Stored datasets, newest first. Used by the frontend's dataset picker.
    Pipeline-derived copies (cleaned / What-If) are hidden unless
    ``?include_derived=true``. No key required."""
    return list_datasets(include_derived=include_derived)
