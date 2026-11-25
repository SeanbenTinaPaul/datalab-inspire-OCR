"""CLI entrypoint for datalab-inspire-OCR (`datalab-ocr`)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from datalab_ocr.api.server import build_sample_invoice_pdf
from datalab_ocr.config import get_settings
from datalab_ocr.pipeline.converter import ConvertProcessor
from datalab_ocr.pipeline.evals import ForgeEvalsEngine
from datalab_ocr.pipeline.extractor import ExtractProcessor
from datalab_ocr.pipeline.orchestrator import DEFAULT_INVOICE_SCHEMA, PipelineOrchestrator
from datalab_ocr.schema import ConvertOptions, ExtractOptions


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="datalab-ocr", description="Local Datalab-inspired OCR & Structured Extraction CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_conv = sub.add_parser("convert", help="Convert a PDF/image to markdown, html, json, or chunks")
    p_conv.add_argument("file", type=Path, help="Input document path")
    p_conv.add_argument("--mode", choices=["lite", "fast", "balanced", "accurate"], default="balanced")
    p_conv.add_argument("--output-format", default="markdown", help="Comma-separated formats: markdown,html,json,chunks")
    p_conv.add_argument("--page-range", default=None)
    p_conv.add_argument("--merge-cross-page", action="store_true")
    p_conv.add_argument("--word-bboxes", action="store_true")
    p_conv.add_argument("--save-checkpoint", action="store_true")
    p_conv.add_argument("--paginate", action="store_true")
    p_conv.add_argument("--extras", default="")

    p_ext = sub.add_parser("extract", help="Extract structured JSON from a document or checkpoint")
    p_ext.add_argument("file", nargs="?", type=Path, default=None, help="Input document path")
    p_ext.add_argument("--checkpoint-id", default=None)
    p_ext.add_argument("--schema", required=True, help="JSON schema string or path to .json file")
    p_ext.add_argument("--mode", choices=["fast", "balanced", "accurate"], default=None)
    p_ext.add_argument("--extraction-mode", choices=["turbo", "fast", "balanced", "accurate"], default="balanced")
    p_ext.add_argument("--citation-granularity", choices=["block", "phrase"], default="phrase")

    p_pipe = sub.add_parser("pipeline-run", help="Run a saved pipeline such as pl_YiNs8T5rQaJ-")
    p_pipe.add_argument("--pipeline-id", default="pl_YiNs8T5rQaJ-")
    p_pipe.add_argument("--file", type=Path, default=None)
    p_pipe.add_argument("--sample", choices=["invoice"], default=None)
    p_pipe.add_argument("--extraction-mode", choices=["turbo", "fast", "balanced", "accurate"], default=None)
    p_pipe.add_argument("--citation-granularity", choices=["block", "phrase"], default=None)

    p_eval = sub.add_parser("eval", help="Compare Fast, Balanced, and Accurate modes on a file")
    p_eval.add_argument("file", type=Path)
    p_eval.add_argument("--pipeline-id", default="pl_YiNs8T5rQaJ-")

    p_srv = sub.add_parser("serve", help="Start the FastAPI server and Forge Playground UI")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8080)

    return parser


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    args = _build_parser().parse_args(argv)
    settings = get_settings()

    if args.command == "convert":
        conv = ConvertProcessor(settings=settings)
        opts = ConvertOptions(
            mode=args.mode,
            output_format=args.output_format,
            page_range=args.page_range,
            merge_cross_page=args.merge_cross_page,
            word_bboxes=args.word_bboxes,
            save_checkpoint=args.save_checkpoint,
            paginate=args.paginate,
            extras=args.extras,
        )
        res, _ = conv.process(args.file, opts)
        print(res.model_dump_json(by_alias=True, indent=2))
        return 0

    if args.command == "extract":
        schema_arg = Path(args.schema)
        schema_data = json.loads(schema_arg.read_text(encoding="utf-8")) if schema_arg.exists() else json.loads(args.schema)
        ext = ExtractProcessor(settings=settings)
        opts = ExtractOptions(
            page_schema=schema_data,
            checkpoint_id=args.checkpoint_id,
            mode=args.mode,
            extraction_mode=args.extraction_mode,
            citation_granularity=args.citation_granularity,
        )
        res = ext.process(opts, file_path=args.file)
        print(res.model_dump_json(by_alias=True, indent=2))
        return 0

    if args.command == "pipeline-run":
        orch = PipelineOrchestrator(settings=settings)
        if args.file:
            target = args.file
        elif args.sample == "invoice":
            target = build_sample_invoice_pdf(settings.uploads_dir / "sample-invoice.pdf")
        else:
            raise SystemExit("Provide --file or --sample invoice")

        overrides = {}
        if args.extraction_mode or args.citation_granularity:
            overrides["extract"] = {}
            if args.extraction_mode:
                overrides["extract"]["extraction_mode"] = args.extraction_mode
            if args.citation_granularity:
                overrides["extract"]["citation_granularity"] = args.citation_granularity

        execution = orch.run_pipeline(args.pipeline_id, target, overrides=overrides)
        steps_out = [
            orch.get_step_result(execution.execution_id, s.step_index).model_dump(by_alias=True)
            for s in execution.steps
        ]
        print(
            json.dumps(
                {
                    "execution": execution.model_dump(mode="json"),
                    "step_results": steps_out,
                },
                indent=2,
            )
        )
        return 0

    if args.command == "eval":
        orch = PipelineOrchestrator(settings=settings)
        engine = ForgeEvalsEngine(orchestrator=orch)
        ev = engine.run_eval(args.pipeline_id, [(1, args.file)])
        print(ev.model_dump_json(indent=2))
        return 0

    if args.command == "serve":
        import uvicorn

        uvicorn.run("datalab_ocr.api.server:app", host=args.host, port=args.port, reload=False)
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
