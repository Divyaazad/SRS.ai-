from fastapi import APIRouter, Depends, HTTPException, status, BackgroundTasks
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session
from io import BytesIO
import os
import tempfile
from app.core.database import get_db
from app.core.security import get_current_user
from app.models.models import User, SRSDocument, Download
from app.services.export_service import generate_docx, generate_pdf, get_pdf_content_type, get_pdf_extension

router = APIRouter()


@router.get("/{srs_id}/docx")
def export_docx(
    srs_id: str,
    background_tasks: BackgroundTasks,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    doc = (
        db.query(SRSDocument)
        .filter(SRSDocument.id == srs_id, SRSDocument.user_id == current_user.id)
        .first()
    )
    if not doc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Document not found"
        )

    docx_bytes = generate_docx(doc.generated_content)

    # Record the download
    download = Download(srs_id=srs_id, format="docx")
    db.add(download)
    db.commit()

    filename = f"SRS_{doc.title.replace(' ', '_')}.docx"
    
    # Save to temp file
    fd, path = tempfile.mkstemp(suffix=".docx")
    try:
        with os.fdopen(fd, 'wb') as t:
            t.write(docx_bytes)
    except Exception as e:
        os.remove(path)
        raise e

    # Cleanup after sending
    background_tasks.add_task(os.remove, path)

    return FileResponse(
        path=path,
        filename=filename,
        media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document"
    )


@router.get("/{srs_id}/pdf")
def export_pdf(
    srs_id: str,
    background_tasks: BackgroundTasks,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    doc = (
        db.query(SRSDocument)
        .filter(SRSDocument.id == srs_id, SRSDocument.user_id == current_user.id)
        .first()
    )
    if not doc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Document not found"
        )

    pdf_bytes = generate_pdf(doc.generated_content)

    # Record the download
    ext = get_pdf_extension()
    download = Download(srs_id=srs_id, format=ext)
    db.add(download)
    db.commit()

    content_type = get_pdf_content_type()
    filename = f"SRS_{doc.title.replace(' ', '_')}.{ext}"

    fd, path = tempfile.mkstemp(suffix=f".{ext}")
    try:
        with os.fdopen(fd, 'wb') as t:
            t.write(pdf_bytes)
    except Exception as e:
        os.remove(path)
        raise e

    background_tasks.add_task(os.remove, path)

    return FileResponse(
        path=path,
        filename=filename,
        media_type=content_type
    )
