from datetime import datetime
from typing import Literal

from fastapi import APIRouter, Depends, Query
from fastapi.responses import Response
from sqlalchemy.orm import Session

from app.core.deps import get_current_user_id
from app.database.session import get_db
from app.models.schemas import DashboardStats, HistoryResponse
from app.services import analysis_service, export_service

router = APIRouter(tags=["history"])


@router.get("/history", response_model=HistoryResponse, summary="List past analyses with filters")
def get_history(
    label: str | None = Query(default=None),
    anomaly: bool | None = Query(default=None),
    start_date: datetime | None = Query(default=None),
    end_date: datetime | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    include_deleted: bool = Query(default=False),
    db: Session = Depends(get_db),
    user_id: str | None = Depends(get_current_user_id),
) -> HistoryResponse:
    return analysis_service.list_history(
        db=db,
        label=label,
        anomaly=anomaly,
        start_date=start_date,
        end_date=end_date,
        limit=limit,
        offset=offset,
        include_deleted=include_deleted,
        user_id=user_id,
    )


@router.get("/history/export", summary="Export analysis history as CSV or JSON")
def export_history(
    format: Literal["csv", "json"] = Query(default="csv"),
    db: Session = Depends(get_db),
    user_id: str | None = Depends(get_current_user_id),
) -> Response:
    if format == "csv":
        hist = analysis_service.list_history(db=db, limit=10_000, offset=0, user_id=user_id)
        csv_text = export_service.export_history_csv(hist.items)
        return Response(
            content=csv_text,
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": 'attachment; filename="rf_analysis_history.csv"'},
        )
    reports = analysis_service.list_all_reports(db=db, user_id=user_id)
    json_text = export_service.export_history_json(reports)
    return Response(
        content=json_text,
        media_type="application/json; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="rf_analysis_history.json"'},
    )


@router.get("/stats", response_model=DashboardStats, summary="Dashboard summary counts")
def get_stats(
    db: Session = Depends(get_db),
    user_id: str | None = Depends(get_current_user_id),
) -> DashboardStats:
    return analysis_service.get_dashboard_stats(db=db, user_id=user_id)
