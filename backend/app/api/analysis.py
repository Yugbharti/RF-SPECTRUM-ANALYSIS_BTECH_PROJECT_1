from typing import Literal

from fastapi import APIRouter, Depends, Query
from fastapi.responses import PlainTextResponse, Response
from sqlalchemy.orm import Session

from app.core.deps import get_current_user_id
from app.database.session import get_db
from app.models.schemas import (
    AnalysisReport,
    CompareRequest,
    CompareResponse,
    MultiSignalRequest,
    MultiSignalResponse,
)
from app.services import analysis_service
from app.services.report_service import render_report_markdown, render_report_pdf

router = APIRouter(tags=["analysis"])


@router.post(
    "/signals/{signal_id}/analyze",
    response_model=AnalysisReport,
    summary="Run full DSP + ML + Anomaly + Report analysis and persist",
)
def analyze_signal(
    signal_id: str,
    model: Literal[
        "random_forest", "svm", "histgb", "hybrid_histgb", "cnn_1d", "hybrid_fusion"
    ] = Query(default="random_forest"),
    db: Session = Depends(get_db),
    user_id: str | None = Depends(get_current_user_id),
) -> AnalysisReport:
    return analysis_service.run_full_analysis(
        db=db,
        signal_id=signal_id,
        model_name=model,
        user_id=user_id,
    )


@router.get(
    "/signals/{signal_id}/report",
    response_model=AnalysisReport,
    summary="Get latest analysis report (JSON, Markdown, or PDF)",
)
def get_signal_report(
    signal_id: str,
    format: Literal["json", "md", "pdf"] = Query(default="json"),
    db: Session = Depends(get_db),
    user_id: str | None = Depends(get_current_user_id),
) -> AnalysisReport | PlainTextResponse | Response:
    report, sig_rec = analysis_service.get_latest_report(
        db=db,
        signal_id=signal_id,
        user_id=user_id,
    )
    if format == "md":
        md_text = render_report_markdown(
            report=report,
            signal_name=sig_rec.name,
            fs=float(sig_rec.sample_rate_hz),
        )
        return PlainTextResponse(
            content=md_text,
            media_type="text/markdown; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="report_{signal_id}.md"'},
        )
    if format == "pdf":
        pdf_bytes = render_report_pdf(
            report=report,
            signal_name=sig_rec.name,
            fs=float(sig_rec.sample_rate_hz),
        )
        return Response(
            content=pdf_bytes,
            media_type="application/pdf",
            headers={"Content-Disposition": f'attachment; filename="report_{signal_id}.pdf"'},
        )
    return report


@router.post(
    "/compare",
    response_model=CompareResponse,
    summary="Compare two signals side-by-side (metrics + spectra)",
)
def compare_signals(
    req: CompareRequest,
    db: Session = Depends(get_db),
    user_id: str | None = Depends(get_current_user_id),
) -> CompareResponse:
    return analysis_service.compare_signals(
        db=db,
        signal_ids=req.signal_ids,
        user_id=user_id,
    )


@router.post(
    "/multi-analyze",
    response_model=MultiSignalResponse,
    summary="Analyze and overlay multiple signals simultaneously (2-6 signals)",
)
def multi_analyze_signals(
    req: MultiSignalRequest,
    db: Session = Depends(get_db),
    user_id: str | None = Depends(get_current_user_id),
) -> MultiSignalResponse:
    return analysis_service.run_multi_signal_analysis(
        db=db,
        signal_ids=req.signal_ids,
        model_name=req.model,
        user_id=user_id,
    )
