"""Async loopback client for offline batch figure captioning via local llama-server VLM."""

from __future__ import annotations

import base64
import mimetypes
from pathlib import Path

import httpx

from rag_correction_plug.runtime import assert_loopback_url
from rag_correction_plug.schemas import IngestedFigure

DEFAULT_CAPTION_PROMPT = (
    "You are an analytical chemistry document analyst. Describe this figure concisely and "
    "accurately for search indexing: identify axes, units, peaks, retention times, chemical "
    "structures/formulas, sample IDs, and Thai or English labels verbatim."
)


class FigureCaptioner:
    """Async VLM captioner restricted strictly to local loopback (`127.0.0.1` / `localhost`)."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8080/v1",
        model: str = "local-vlm",
        timeout_seconds: float = 120.0,
        allowed_hosts: tuple[str, ...] | list[str] = ("127.0.0.1", "localhost", "::1"),
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.base_url = assert_loopback_url(base_url, allowed_hosts=allowed_hosts).rstrip("/")
        self.model = model
        self.timeout_seconds = timeout_seconds
        self._transport = transport

    async def caption_figure(
        self,
        image_path: str | Path,
        *,
        context_hint: str = "",
        source_path: str = "",
        figure_id: str | None = None,
    ) -> IngestedFigure:
        """Caption one extracted figure image via local `llama-server` OpenAI-compatible `/chat/completions`."""
        img_file = Path(image_path).resolve()
        if not img_file.exists():
            raise FileNotFoundError(f"Figure image not found: {img_file}")

        raw_bytes = img_file.read_bytes()
        mime_type, _ = mimetypes.guess_type(img_file.name)
        mime_type = mime_type or "image/png"
        b64 = base64.b64encode(raw_bytes).decode("ascii")

        user_text = DEFAULT_CAPTION_PROMPT
        if context_hint:
            user_text += f"\nSurrounding context: {context_hint}"

        payload = {
            "model": self.model,
            "temperature": 0.0,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": user_text},
                        {"type": "image_url", "image_url": {"url": f"data:{mime_type};base64,{b64}"}},
                    ],
                }
            ],
        }

        url = f"{self.base_url}/chat/completions"
        client_kwargs = {"timeout": self.timeout_seconds}
        if self._transport is not None:
            client_kwargs["transport"] = self._transport

        async with httpx.AsyncClient(**client_kwargs) as client:
            resp = await client.post(url, json=payload)
            resp.raise_for_status()
            data = resp.json()

        caption = str(data["choices"][0]["message"]["content"]).strip()
        return IngestedFigure(
            figure_id=figure_id or img_file.stem,
            source_path=source_path or str(img_file),
            image_path=str(img_file),
            caption_text=caption,
            metadata={"captioned_by": self.model, "endpoint": url},
        )

    async def caption_figures_batch(
        self,
        figures: list[IngestedFigure],
        *,
        context_hint: str = "",
    ) -> list[IngestedFigure]:
        """Sequentially caption figures (concurrency=1) so RTX 2080 Ti VRAM stays bounded."""
        captioned: list[IngestedFigure] = []
        for fig in figures:
            updated = await self.caption_figure(
                fig.image_path,
                context_hint=context_hint or fig.sheet_or_section,
                source_path=fig.source_path,
                figure_id=fig.figure_id,
            )
            updated.sheet_or_section = fig.sheet_or_section
            updated.metadata = {**fig.metadata, **updated.metadata}
            captioned.append(updated)
        return captioned
