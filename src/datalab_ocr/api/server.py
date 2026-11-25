"""FastAPI server mirroring Datalab REST API & Forge Playground UI."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import uuid
from pathlib import Path
from typing import Annotated, Any

import pypdfium2 as pdfium
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, Field

from datalab_ocr.config import Settings, get_settings
from datalab_ocr.pipeline.converter import ConvertProcessor
from datalab_ocr.pipeline.evals import ForgeEvalsEngine
from datalab_ocr.pipeline.extractor import ExtractProcessor
from datalab_ocr.pipeline.orchestrator import DEFAULT_INVOICE_SCHEMA, PipelineOrchestrator
from datalab_ocr.schema import (
    ConvertOptions,
    EvalVariant,
    ExtractOptions,
    InitialResponse,
    MarkerFinalResponse,
    PipelineStep,
)


def _escape_pdf_text(s: str) -> str:
    return s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def build_sample_invoice_pdf(dest: Path) -> Path:
    """Create the Harbor & Pine synthetic sample invoice PDF deterministically with pure Python."""
    if dest.exists() and dest.stat().st_size > 200:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)

    # Letter page 612 x 792 pt; PDF origin is bottom-left
    ops: list[str] = ["BT"]

    def put_text(font: str, size: float, x: float, y_top: float, text: str) -> None:
        y = 792.0 - y_top
        ops.append(f"/{font} {size} Tf")
        ops.append(f"1 0 0 1 {x:.1f} {y:.1f} Tm")
        ops.append(f"({_escape_pdf_text(text)}) Tj")

    # Left header (Vendor)
    put_text("F2", 16, 64, 72, "Harbor & Pine Field Services, LLC")
    put_text("F1", 10, 64, 92, "4120 Cedar Ridge Road, Suite 200")
    put_text("F1", 10, 64, 106, "Portland, OR 97219")
    put_text("F1", 10, 64, 120, "billing@harborpine.example | (503) 555-0142")

    # Right header (INVOICE + metadata)
    put_text("F2", 18, 435, 72, "INVOICE")
    put_text("F1", 10, 405, 96, "Invoice no.: HP-2026-0418")
    put_text("F1", 10, 405, 110, "Invoice date: October 6, 2026")
    put_text("F1", 10, 405, 124, "Due date: November 5, 2026")
    put_text("F1", 10, 405, 138, "PO number: LWD-PO-7731")

    # Bill to & Service period
    put_text("F2", 11, 64, 175, "Bill to")
    put_text("F1", 10, 64, 191, "Lakeside Water District")
    put_text("F1", 10, 64, 205, "Attn: Accounts Payable")
    put_text("F1", 10, 64, 219, "88 Shoreline Avenue")
    put_text("F1", 10, 64, 233, "Lake Oswego, OR 97034")

    put_text("F2", 11, 265, 175, "Service period")
    put_text("F1", 10, 265, 191, "September 1 - September 30, 2026")
    put_text("F2", 11, 265, 214, "Project")
    put_text("F1", 10, 265, 230, "Q3 groundwater monitoring")

    # Line items table
    cols = [64, 305, 355, 420, 495]
    headers = ["Description", "Qty", "Unit", "Unit price", "Amount"]
    for cx, htxt in zip(cols, headers):
        put_text("F2", 10, cx, 275, htxt)

    rows = [
        ("Water quality sampling, 12 sites", "12", "site", "$185.00", "$2,220.00"),
        ("Lab analysis: metals panel (EPA 200.8)", "12", "sample", "$96.50", "$1,158.00"),
        ("Lab analysis: nitrate/nitrite (EPA 353.2)", "12", "sample", "$42.00", "$504.00"),
        ("Field technician, on-site hours", "18.5", "hour", "$88.00", "$1,628.00"),
        ("Mileage, field vehicle", "214", "mile", "$0.67", "$143.38"),
        ("Data report and QA review", "1", "each", "$650.00", "$650.00"),
    ]
    y_cursor = 298.0
    for row in rows:
        for cx, val in zip(cols, row):
            put_text("F1", 10, cx, y_cursor, val)
        y_cursor += 18.0

    # Summary rows
    put_text("F1", 10, 64, y_cursor + 6, "Subtotal")
    put_text("F1", 10, 495, y_cursor + 6, "$6,303.38")
    put_text("F1", 10, 64, y_cursor + 24, "Sales tax (8.25%)")
    put_text("F1", 10, 495, y_cursor + 24, "$520.03")
    put_text("F2", 10, 64, y_cursor + 42, "Total due")
    put_text("F2", 10, 495, y_cursor + 42, "$6,823.41")

    put_text("F1", 10, 64, 480, "Payment terms: Net 30. Please include the invoice number with your payment.")
    put_text("F1", 10, 64, 498, "Remit to: ACH routing 000000000, account ending 4417, or check payable to Harbor & Pine Field Services, LLC.")
    ops.append("ET")

    stream_bytes = "\n".join(ops).encode("latin-1")
    objs = [
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n",
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n",
        b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> >> endobj\n",
        f"4 0 obj << /Length {len(stream_bytes)} >> stream\n".encode("latin-1") + stream_bytes + b"\nendstream endobj\n",
        b"5 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n",
        b"6 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >> endobj\n",
    ]
    buf = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objs:
        offsets.append(len(buf))
        buf.extend(obj)
    xref_pos = len(buf)
    buf.extend(f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode("latin-1"))
    for off in offsets[1:]:
        buf.extend(f"{off:010d} 00000 n \n".encode("latin-1"))
    buf.extend(f"trailer << /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("latin-1"))
    dest.write_bytes(bytes(buf))
    return dest


class CreatePipelineBody(BaseModel):
    steps: list[PipelineStep]
    name: str | None = None


class SavePipelineBody(BaseModel):
    name: str


class CreateEvalBody(BaseModel):
    file_ids: list[int] | None = None
    variants: list[EvalVariant] | None = None


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create configured FastAPI application mirroring Datalab API + Playground."""
    cfg = settings or get_settings()
    converter = ConvertProcessor(settings=cfg)
    extractor = ExtractProcessor(settings=cfg, converter=converter)
    orchestrator = PipelineOrchestrator(settings=cfg, converter=converter, extractor=extractor)
    evals_engine = ForgeEvalsEngine(orchestrator=orchestrator)

    convert_results: dict[str, MarkerFinalResponse] = {}
    extract_results: dict[str, MarkerFinalResponse] = {}
    uploaded_files: dict[int, Path] = {}

    sample_pdf = build_sample_invoice_pdf(cfg.uploads_dir / "sample-invoice.pdf")
    uploaded_files[1] = sample_pdf

    app = FastAPI(title="Datalab Inspire OCR API", version="0.1.0")

    @app.get("/api/v1/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/api/v1/convert", response_model=InitialResponse)
    async def convert_document(
        file: Annotated[UploadFile | None, File()] = None,
        mode: Annotated[str, Form()] = "balanced",
        output_format: Annotated[str, Form()] = "markdown",
        max_pages: Annotated[int | None, Form()] = None,
        page_range: Annotated[str | None, Form()] = None,
        merge_cross_page: Annotated[bool, Form()] = False,
        paginate: Annotated[bool, Form()] = False,
        add_block_ids: Annotated[bool, Form()] = False,
        disable_html_prettify: Annotated[bool, Form()] = False,
        exact_transcription: Annotated[bool, Form()] = False,
        include_markdown_in_chunks: Annotated[bool, Form()] = False,
        word_bboxes: Annotated[bool, Form()] = False,
        token_efficient_markdown: Annotated[bool, Form()] = False,
        save_checkpoint: Annotated[bool, Form()] = False,
        skip_cache: Annotated[bool, Form()] = False,
        extras: Annotated[str, Form()] = "",
        additional_config: Annotated[str | None, Form()] = None,
    ) -> InitialResponse:
        if file is None:
            raise HTTPException(status_code=422, detail="file upload is required")
        raw_bytes = await file.read()
        target = cfg.uploads_dir / f"{uuid.uuid4().hex}_{file.filename or 'doc.pdf'}"
        target.write_bytes(raw_bytes)
        extra_cfg = json.loads(additional_config) if additional_config else {}
        try:
            opts = ConvertOptions(
                mode=mode,  # type: ignore[arg-type]
                output_format=output_format,
                max_pages=max_pages,
                page_range=page_range,
                merge_cross_page=merge_cross_page,
                paginate=paginate,
                add_block_ids=add_block_ids,
                disable_html_prettify=disable_html_prettify,
                exact_transcription=exact_transcription,
                include_markdown_in_chunks=include_markdown_in_chunks,
                word_bboxes=word_bboxes,
                token_efficient_markdown=token_efficient_markdown,
                save_checkpoint=save_checkpoint,
                skip_cache=skip_cache,
                extras=extras,
                additional_config=extra_cfg,
            )
            result, _ = converter.process(target, opts)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        req_id = f"req_{uuid.uuid4().hex[:14]}"
        convert_results[req_id] = result
        return InitialResponse(
            request_id=req_id,
            request_check_url=f"/api/v1/convert/{req_id}",
            versions=result.versions,
        )

    @app.get("/api/v1/convert/{request_id}")
    def get_convert_result(request_id: str) -> JSONResponse:
        if request_id not in convert_results:
            raise HTTPException(status_code=404, detail="Conversion request not found")
        return JSONResponse(content=convert_results[request_id].model_dump(by_alias=True))

    @app.post("/api/v1/extract", response_model=InitialResponse)
    async def extract_document(
        page_schema: Annotated[str, Form()],
        file: Annotated[UploadFile | None, File()] = None,
        checkpoint_id: Annotated[str | None, Form()] = None,
        mode: Annotated[str | None, Form()] = None,
        extraction_mode: Annotated[str, Form()] = "balanced",
        citation_granularity: Annotated[str, Form()] = "block",
        output_format: Annotated[str, Form()] = "markdown",
        max_pages: Annotated[int | None, Form()] = None,
        page_range: Annotated[str | None, Form()] = None,
        save_checkpoint: Annotated[bool, Form()] = False,
        word_bboxes: Annotated[bool | None, Form()] = None,
    ) -> InitialResponse:
        target: Path | None = None
        if file is not None:
            raw_bytes = await file.read()
            target = cfg.uploads_dir / f"{uuid.uuid4().hex}_{file.filename or 'doc.pdf'}"
            target.write_bytes(raw_bytes)
        try:
            opts = ExtractOptions(
                page_schema=page_schema,
                checkpoint_id=checkpoint_id,
                mode=mode,  # type: ignore[arg-type]
                extraction_mode=extraction_mode,  # type: ignore[arg-type]
                citation_granularity=citation_granularity,  # type: ignore[arg-type]
                output_format=output_format,
                max_pages=max_pages,
                page_range=page_range,
                save_checkpoint=save_checkpoint,
                word_bboxes=word_bboxes,
            )
            result = extractor.process(opts, file_path=target)
        except (ValueError, FileNotFoundError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        req_id = f"req_{uuid.uuid4().hex[:14]}"
        extract_results[req_id] = result
        return InitialResponse(
            request_id=req_id,
            request_check_url=f"/api/v1/extract/{req_id}",
            versions=result.versions,
            checkpoint_reused=bool(checkpoint_id),
        )

    @app.get("/api/v1/extract/{request_id}")
    def get_extract_result(request_id: str) -> JSONResponse:
        if request_id not in extract_results:
            raise HTTPException(status_code=404, detail="Extraction request not found")
        return JSONResponse(content=extract_results[request_id].model_dump(by_alias=True))

    @app.get("/api/v1/pipelines")
    def list_pipelines() -> dict[str, Any]:
        return {"pipelines": [p.model_dump(mode="json") for p in orchestrator.list_pipelines()]}

    @app.post("/api/v1/pipelines")
    def create_pipeline(body: CreatePipelineBody) -> JSONResponse:
        pl = orchestrator.create_pipeline(body.steps, name=body.name)
        return JSONResponse(content=pl.model_dump(mode="json"))

    @app.get("/api/v1/pipelines/{pipeline_id}")
    def get_pipeline(pipeline_id: str) -> JSONResponse:
        try:
            pl = orchestrator.get_pipeline(pipeline_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return JSONResponse(content=pl.model_dump(mode="json"))

    @app.put("/api/v1/pipelines/{pipeline_id}/save")
    def save_pipeline(pipeline_id: str, body: SavePipelineBody) -> JSONResponse:
        try:
            pl = orchestrator.save_pipeline(pipeline_id, body.name)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return JSONResponse(content=pl.model_dump(mode="json"))

    @app.post("/api/v1/pipelines/{pipeline_id}/run")
    async def run_pipeline(
        pipeline_id: str,
        file: Annotated[UploadFile | None, File()] = None,
        sample_slug: Annotated[str | None, Form()] = None,
        extraction_mode: Annotated[str | None, Form()] = None,
        citation_granularity: Annotated[str | None, Form()] = None,
        convert_mode: Annotated[str | None, Form()] = None,
        page_schema: Annotated[str | None, Form()] = None,
    ) -> JSONResponse:
        if file is not None:
            raw = await file.read()
            target = cfg.uploads_dir / f"{uuid.uuid4().hex}_{file.filename or 'doc.pdf'}"
            target.write_bytes(raw)
            fid = max(uploaded_files.keys(), default=1) + 1
            uploaded_files[fid] = target
        elif sample_slug in ("sample-invoice", "invoice"):
            target = sample_pdf
        else:
            raise HTTPException(status_code=422, detail="Provide either file upload or sample_slug='sample-invoice'")

        overrides: dict[str, dict[str, Any]] = {}
        if convert_mode:
            overrides["convert"] = {"mode": convert_mode}
        ext_over: dict[str, Any] = {}
        if extraction_mode:
            ext_over["extraction_mode"] = extraction_mode
        if citation_granularity:
            ext_over["citation_granularity"] = citation_granularity
        if page_schema:
            ext_over["page_schema"] = page_schema
        if ext_over:
            overrides["extract"] = ext_over

        try:
            execution = orchestrator.run_pipeline(pipeline_id, target, overrides=overrides)
        except (KeyError, ValueError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return JSONResponse(content=execution.model_dump(mode="json"))

    @app.get("/api/v1/pipelines/executions/{execution_id}")
    def get_execution(execution_id: str) -> JSONResponse:
        try:
            ex = orchestrator.get_execution(execution_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return JSONResponse(content=ex.model_dump(mode="json"))

    @app.get("/api/v1/pipelines/executions/{execution_id}/steps/{step_index}/result")
    def get_step_result(execution_id: str, step_index: int) -> JSONResponse:
        try:
            res = orchestrator.get_step_result(execution_id, step_index)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return JSONResponse(content=res.model_dump(by_alias=True))

    @app.post("/api/v1/pipelines/{pipeline_id}/evals")
    def create_eval(pipeline_id: str, body: CreateEvalBody) -> JSONResponse:
        fids = body.file_ids or [1]
        file_pairs = [(fid, uploaded_files[fid]) for fid in fids if fid in uploaded_files]
        if not file_pairs:
            file_pairs = [(1, sample_pdf)]
        try:
            ev = evals_engine.run_eval(pipeline_id, file_pairs, variants=body.variants)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return JSONResponse(content=ev.model_dump(mode="json"))

    @app.get("/api/v1/evals/{eval_id}")
    def get_eval(eval_id: int) -> JSONResponse:
        try:
            ev = evals_engine.get_eval(eval_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return JSONResponse(content=ev.model_dump(mode="json"))

    @app.get("/api/v1/evals/{eval_id}/files/{file_id}/differences")
    def get_eval_diffs(eval_id: int, file_id: int) -> JSONResponse:
        try:
            diffs = evals_engine.get_differences(eval_id, file_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return JSONResponse(content=diffs.model_dump(mode="json"))

    @app.get("/api/app/playground/sample/{slug}/preview")
    def sample_preview(slug: str) -> JSONResponse:
        pdf = pdfium.PdfDocument(sample_pdf)
        try:
            page = pdf[0]
            try:
                bmp = page.render(scale=240.0 / 72.0)
                img = bmp.to_pil().convert("RGB")
                buf = io.BytesIO()
                img.save(buf, format="PNG")
                return JSONResponse(
                    content={
                        "width": img.width,
                        "height": img.height,
                        "image_base64": base64.b64encode(buf.getvalue()).decode("ascii"),
                        "default_schema": DEFAULT_INVOICE_SCHEMA,
                    }
                )
            finally:
                page.close()
        finally:
            pdf.close()

    @app.get("/app/playground/pipeline/{pipeline_id}/extract", response_class=HTMLResponse)
    @app.get("/", response_class=HTMLResponse)
    def playground_ui(pipeline_id: str = "pl_YiNs8T5rQaJ-") -> HTMLResponse:
        ui_path = Path(__file__).resolve().parents[1] / "ui" / "index.html"
        html_text = ui_path.read_text(encoding="utf-8") if ui_path.exists() else "<h1>Forge UI missing</h1>"
        return HTMLResponse(content=html_text.replace("__PIPELINE_ID__", pipeline_id))

    return app


app = create_app()
