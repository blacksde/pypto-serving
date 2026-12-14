# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

from __future__ import annotations

import asyncio
import base64
import contextlib
import dataclasses
import gzip
import hashlib
import importlib.util
import json
import logging
import time
import uuid
from collections import OrderedDict
from typing import Literal

from pypto_serving.config.types import GenerateConfig
from pypto_serving.model.model_family import read_model_config
from pypto_serving.serving.constraints import ConstraintSpec
from pypto_serving.serving.constraints.provider import XGrammarProvider
from pypto_serving.serving.engine.async_engine import AsyncLLMEngine, TokenOutput
from pypto_serving.serving.reasoning import OutputParserSpec, ToolCallDelta, supports_tool_calls
from pypto_serving.tools.profile import (
    get_profiler,
    merge_profile,
    profile_instant,
    profile_span,
    start_profile as start_sa_profile,
    stop_profile as stop_sa_profile,
)

logger = logging.getLogger(__name__)

ReasoningEffort = Literal["none", "minimal", "low", "medium", "high", "xhigh", "max"]

try:
    from fastapi import FastAPI, HTTPException, Query
    from fastapi.responses import JSONResponse, Response, StreamingResponse
    from pydantic import BaseModel, Field, model_serializer, model_validator
except ImportError as e:
    raise ImportError(
        "Serving requires fastapi and pydantic. Install with: pip install fastapi uvicorn sse-starlette pydantic"
    ) from e


# --- Request/Response Models ---

class CompletionRequest(BaseModel):
    model: str = ""
    prompt: str = ""
    # Sampling fields are optional: omitted fields fall back to the server's
    # default GenerateConfig (from --generate-config, else GenerateConfig()).
    max_tokens: int | None = None
    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    seed: int | None = None
    stop: list[str] | None = None
    stream: bool = False


class FunctionDefinition(BaseModel):
    name: str = Field(pattern=r"^[A-Za-z0-9_-]{1,64}$")
    description: str | None = None
    parameters: dict = Field(default_factory=lambda: {"type": "object", "properties": {}})
    strict: bool | None = None


class ChatTool(BaseModel):
    type: Literal["function"] = "function"
    function: FunctionDefinition


class FunctionCall(BaseModel):
    name: str = Field(pattern=r"^[A-Za-z0-9_-]{1,64}$")
    arguments: str


class ToolCall(BaseModel):
    id: str = Field(min_length=1)
    type: Literal["function"] = "function"
    function: FunctionCall


class ChatMessage(BaseModel):
    role: str
    content: str | None = None
    reasoning: str | None = None
    tool_calls: list[ToolCall] | None = None
    tool_call_id: str | None = None

    @model_serializer(mode="wrap")
    def _serialize(self, handler):
        data = handler(self)
        for key in ("tool_calls", "tool_call_id"):
            if not data.get(key):
                data.pop(key, None)
        return data


class DeltaFunctionCall(BaseModel):
    name: str | None = None
    arguments: str | None = None


class DeltaToolCall(BaseModel):
    index: int
    id: str | None = None
    type: Literal["function"] | None = None
    function: DeltaFunctionCall

    @model_serializer(mode="wrap")
    def _serialize(self, handler):
        data = {key: value for key, value in handler(self).items() if value is not None}
        data["function"] = {key: value for key, value in data["function"].items() if value is not None}
        return data


class ChatDelta(ChatMessage):
    tool_calls: list[DeltaToolCall] | None = None


class ChatCompletionRequest(BaseModel):
    model: str = ""
    messages: list[ChatMessage]
    max_tokens: int | None = None
    max_completion_tokens: int | None = None
    min_tokens: int | None = Field(default=None, ge=0)
    ignore_eos: bool | None = None
    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    seed: int | None = None
    stop: list[str] | None = None
    stream: bool = False
    reasoning_effort: ReasoningEffort | None = None
    chat_template_kwargs: dict | None = None
    include_reasoning: bool = True
    tools: list[ChatTool] | None = None
    tool_choice: str | dict | None = None
    parallel_tool_calls: bool = True
    # Gateway-internal state→KV hint. It is intentionally a normal typed
    # field rather than an arbitrary extra so the public OpenAI body remains
    # strict while the serving endpoint can validate namespace/epoch safely.
    boom_kv_plan: dict | None = None

    @model_validator(mode="after")
    def _validate_selected_token_limit(self) -> ChatCompletionRequest:
        field = "max_completion_tokens" if self.max_completion_tokens is not None else "max_tokens"
        limit = self.max_completion_tokens if self.max_completion_tokens is not None else self.max_tokens
        if limit is not None and limit <= 0:
            raise ValueError(f"{field} must be a positive integer")
        return self


class StateOpenRequest(BaseModel):
    """Internal state lifecycle request; never exposed as a public OpenAI field."""

    state_id: str = Field(min_length=1)
    state_epoch: int = Field(default=0, ge=0)
    generation: int | None = Field(default=None, ge=0)
    policy: str = "identity"


class StateEvictRequest(BaseModel):
    reason: str = "pressure"


class StateDropPageRequest(BaseModel):
    """Internal NPU replay hook for one physically missing state page."""

    page_index: int = Field(ge=0)


class StateReconcileRequest(BaseModel):
    snapshot: dict = Field(default_factory=dict)


class CompletionChoice(BaseModel):
    index: int = 0
    text: str = ""
    finish_reason: str | None = None


class ResponseUsage(BaseModel):
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class CompletionResponse(BaseModel):
    id: str
    object: str = "text_completion"
    created: int
    model: str
    choices: list[CompletionChoice]
    usage: ResponseUsage | None = None


class ChatCompletionChoice(BaseModel):
    index: int = 0
    message: ChatMessage | None = None
    delta: ChatDelta | None = None
    finish_reason: str | None = None


class ChatCompletionResponse(BaseModel):
    id: str
    object: str = "chat.completion"
    created: int
    model: str
    choices: list[ChatCompletionChoice]
    usage: ResponseUsage | None = None
    # Internal metadata consumed by Gateway and stripped before Responses
    # output. Direct OpenAI clients may ignore this additive field.
    boom_kv: dict | None = None


# --- Server ---

class ServingServer:
    def __init__(
        self,
        async_engine: AsyncLLMEngine,
        model_id: str,
        generate_config: GenerateConfig,
    ) -> None:
        self.engine = async_engine
        self.model_id = model_id
        # Server-wide generate defaults. Fields the HTTP request omits fall
        # back to this config; explicit per-request fields still win.
        self.generate_config = generate_config
        self.app = FastAPI(title="PyPTO Serving")
        self._profile_lock = asyncio.Lock()
        self._constraint_preflight_lock = asyncio.Lock()
        self._constraint_preflight_provider: XGrammarProvider | None = None
        # Retries and repeated continuations can carry the same compressed
        # Gateway manifest. Keep the decoded token vector so those requests
        # avoid base64/gzip/JSON work and the associated temporary buffers.
        self._token_manifest_cache: OrderedDict[str, list[int]] = OrderedDict()
        self._token_manifest_cache_capacity = 64
        self._register_exception_handlers()
        self._register_routes()

    def _register_exception_handlers(self) -> None:
        # Surface scheduler/engine rejections (e.g. a prompt longer than
        # max_seq_len) as a clean HTTP 400 instead of an unhandled 500.
        @self.app.exception_handler(ValueError)
        async def _value_error_handler(request, exc: ValueError) -> JSONResponse:  # noqa: ANN001
            return JSONResponse(
                status_code=400,
                content={"object": "error", "message": str(exc)},
            )

    def _register_routes(self) -> None:
        self.app.add_api_route("/health", self._health, methods=["GET"])
        self.app.add_api_route("/v1/models", self._list_models, methods=["GET"])
        self.app.add_api_route("/v1/completions", self._completions, methods=["POST"], response_model=None)
        self.app.add_api_route("/v1/chat/completions", self._chat_completions, methods=["POST"], response_model=None)
        self.app.add_api_route("/internal/kv/capability", self._kv_capability, methods=["GET"])
        self.app.add_api_route("/internal/kv/events", self._kv_events, methods=["GET"])
        self.app.add_api_route("/internal/kv/timings", self._kv_timings, methods=["GET"])
        self.app.add_api_route("/internal/kv/snapshot", self._kv_snapshot, methods=["GET"])
        self.app.add_api_route("/internal/kv/clear", self._kv_clear, methods=["POST"])
        self.app.add_api_route(
            "/internal/kv/request-cache-clear",
            self._kv_request_cache_clear,
            methods=["POST"],
        )
        self.app.add_api_route("/internal/states/open", self._state_open, methods=["POST"])
        self.app.add_api_route("/internal/states/reconcile", self._state_reconcile, methods=["POST"])
        self.app.add_api_route("/internal/states/{state_id}/snapshot", self._state_snapshot, methods=["GET"])
        self.app.add_api_route("/internal/states/{state_id}/evict", self._state_evict, methods=["POST"])
        self.app.add_api_route(
            "/internal/states/{state_id}/drop-page",
            self._state_drop_page,
            methods=["POST"],
        )
        self.app.add_api_route("/internal/states/{state_id}/release", self._state_release, methods=["POST"])
        if getattr(self.engine, "metrics", None) is not None:
            self.app.add_api_route("/metrics", self._metrics, methods=["GET"])
            self.app.add_api_route("/metrics/json", self._metrics_json, methods=["GET"])
        if get_profiler(initially_active=False).enabled:
            self.app.add_api_route("/start_profile", self._start_profile, methods=["POST"])
            self.app.add_api_route("/stop_profile", self._stop_profile, methods=["POST"])

    async def _health(self) -> JSONResponse:
        """Report serving readiness, not just route liveness.

        A router in front of several replicas needs to stop routing to a replica
        whose worker died or whose engine loop stopped scheduling; both look
        identical to a healthy idle server from the outside.
        """
        if not self.engine.is_ready():
            return JSONResponse({"status": "not_ready"}, status_code=503)
        return JSONResponse({"status": "ok"})

    async def _list_models(self) -> JSONResponse:
        return JSONResponse({
            "object": "list",
            "data": [{"id": self.model_id, "object": "model", "owned_by": "pypto"}],
        })

    async def _kv_capability(self) -> JSONResponse:
        capability = getattr(self.engine, "kv_capability", None)
        if capability is None:
            return JSONResponse({"protocol": "boom-kv/1", "enabled": False})
        return JSONResponse(capability())

    async def _kv_events(
        self,
        since: int = Query(default=0, ge=0),
        limit: int = Query(default=512, ge=1, le=2048),
    ) -> JSONResponse:
        events = getattr(self.engine, "kv_events", None)
        if events is None:
            return JSONResponse({"protocol": "boom-kv-events/1", "enabled": False})
        return JSONResponse(events(since=since, limit=limit))

    async def _kv_timings(
        self,
        since: int = Query(default=0, ge=0),
        limit: int = Query(default=512, ge=1, le=2048),
    ) -> JSONResponse:
        timings = getattr(self.engine, "kv_timings", None)
        if timings is None:
            return JSONResponse({"protocol": "boom-kv-timings/1", "enabled": False})
        return JSONResponse(timings(since=since, limit=limit))

    async def _kv_snapshot(self) -> JSONResponse:
        snapshot = getattr(self.engine, "kv_snapshot", None)
        if snapshot is None:
            return JSONResponse({"protocol": "boom-kv-snapshot/1", "enabled": False})
        return JSONResponse(snapshot())

    async def _kv_clear(self) -> JSONResponse:
        clear = getattr(self.engine, "clear_kv_cache", None)
        if clear is None:
            return JSONResponse({"enabled": False})
        return JSONResponse(clear())

    async def _kv_request_cache_clear(self) -> JSONResponse:
        """Clear native request prefix indexes while preserving StateKV refs.

        This route is intentionally separate from ``/internal/kv/clear`` and
        is used only by the cache-miss performance replay.  The latter also
        evicts state-owned pages; this endpoint must leave them attachable.
        """
        clear = getattr(self.engine, "clear_request_kv_cache", None)
        if clear is None:
            return JSONResponse({"enabled": False}, status_code=404)
        return JSONResponse(clear())

    async def _state_open(self, request: StateOpenRequest) -> JSONResponse:
        """Open/validate a resident state through the PyPTO state owner."""
        open_state = getattr(self.engine, "state_open", None)
        if open_state is None:
            return JSONResponse({"enabled": False}, status_code=404)
        return JSONResponse(
            open_state(
                request.state_id,
                state_epoch=request.state_epoch,
                generation=request.generation,
                policy=request.policy,
            )
        )

    async def _state_snapshot(self, state_id: str) -> JSONResponse:
        snapshot = getattr(self.engine, "state_snapshot", None)
        if snapshot is None:
            return JSONResponse({"enabled": False}, status_code=404)
        value = snapshot(state_id)
        if not value:
            return JSONResponse({"state_id": state_id, "status": "missing"}, status_code=404)
        return JSONResponse(value)

    async def _state_reconcile(self, request: StateReconcileRequest) -> JSONResponse:
        reconcile = getattr(self.engine, "state_reconcile", None)
        if reconcile is None:
            return JSONResponse({"enabled": False}, status_code=404)
        return JSONResponse(reconcile(request.snapshot))

    async def _state_evict(self, state_id: str, request: StateEvictRequest) -> JSONResponse:
        evict = getattr(self.engine, "state_evict", None)
        if evict is None:
            return JSONResponse({"enabled": False}, status_code=404)
        try:
            return JSONResponse(evict(state_id, reason=request.reason))
        except ValueError as error:
            return JSONResponse({"status": "error", "reason": str(error)}, status_code=409)

    async def _state_drop_page(
        self, state_id: str, request: StateDropPageRequest
    ) -> JSONResponse:
        """Drop one physical page for the real-NPU partial-mapping replay."""
        drop_page = getattr(self.engine, "kv_cache_manager", None)
        drop_page = getattr(drop_page, "state_kv_manager", None)
        drop_page = getattr(drop_page, "debug_drop_page", None)
        if drop_page is None:
            return JSONResponse({"enabled": False}, status_code=404)
        try:
            return JSONResponse(drop_page(state_id, request.page_index))
        except ValueError as error:
            return JSONResponse({"status": "error", "reason": str(error)}, status_code=409)

    async def _state_release(self, state_id: str) -> JSONResponse:
        release = getattr(self.engine, "state_release", None)
        if release is None:
            return JSONResponse({"enabled": False}, status_code=404)
        try:
            return JSONResponse(release(state_id))
        except ValueError as error:
            # A state with an attached request cannot be closed safely.  Keep
            # the request mapping intact and let the caller retry after the
            # request has detached, rather than turning a ref leak into a
            # successful HTTP response.
            return JSONResponse({"status": "error", "reason": str(error)}, status_code=409)

    async def _metrics(self) -> Response:
        return Response(
            content=self.engine.metrics.render_prometheus(),
            media_type="text/plain; version=0.0.4",
        )

    async def _metrics_json(self) -> JSONResponse:
        return JSONResponse(self.engine.metrics.snapshot())

    async def _start_profile(self) -> Response:
        async with self._profile_lock:
            logger.info("Starting SA profiler...")
            main_started = start_sa_profile()
            try:
                await self.engine.start_profile()
            except Exception:
                if main_started:
                    stop_sa_profile()
                raise
            logger.info("SA profiler started")
        return Response(status_code=200)

    async def _stop_profile(self) -> Response:
        async with self._profile_lock:
            logger.info("Stopping SA profiler...")
            stop_error = None
            try:
                await self.engine.stop_profile()
            except Exception as exc:
                stop_error = exc
            stop_sa_profile()
            try:
                event_count = merge_profile()
            except Exception:
                if stop_error is None:
                    raise
                logger.exception(
                    "Failed to merge SA profile after worker profile stop failed"
                )
            else:
                logger.info("SA profiler stopped; merged %d events", event_count)
            if stop_error is not None:
                raise stop_error
        return Response(status_code=200)

    def _resolve_generate_config(self, request: CompletionRequest | ChatCompletionRequest) -> GenerateConfig:
        """Build the per-request config from the server-wide defaults.

        A field the request explicitly sets wins, including "empty" values
        that clear a server default (``stop: []`` clears the server stop
        strings, ``top_k: null`` disables the server top-k). Token limits
        instead use the first non-null value. Omitted fields fall back to
        ``self.generate_config``.
        """
        defaults = self.generate_config
        provided = request.model_fields_set

        if "stop" in provided:
            stop = tuple(request.stop) if request.stop else ()
        else:
            stop = defaults.stop

        if isinstance(request, ChatCompletionRequest) and request.max_completion_tokens is not None:
            max_new_tokens = request.max_completion_tokens
        elif isinstance(request, ChatCompletionRequest) and request.max_tokens is not None:
            max_new_tokens = request.max_tokens
        elif isinstance(request, CompletionRequest) and request.max_tokens is not None:
            max_new_tokens = request.max_tokens
        else:
            max_new_tokens = defaults.max_new_tokens

        min_tokens = (
            request.min_tokens
            if isinstance(request, ChatCompletionRequest) and request.min_tokens is not None
            else defaults.min_tokens
        )
        config = GenerateConfig(
            max_new_tokens=max_new_tokens,
            min_tokens=min_tokens,
            temperature=request.temperature
            if "temperature" in provided
            else defaults.temperature,
            top_p=request.top_p if "top_p" in provided else defaults.top_p,
            top_k=request.top_k if "top_k" in provided else defaults.top_k,
            seed=request.seed if "seed" in provided else defaults.seed,
            stop=stop,
            stream=request.stream if "stream" in provided else defaults.stream,
            ignore_eos=(
                request.ignore_eos
                if isinstance(request, ChatCompletionRequest) and request.ignore_eos is not None
                else defaults.ignore_eos
            ),
        )
        return config

    def prepare_completion(self, request):
        config = dataclasses.replace(self._resolve_generate_config(request), ignore_eos=True)
        return request.prompt, config

    async def _completions(self, request: CompletionRequest) -> StreamingResponse | JSONResponse:
        request_id = f"cmpl-{uuid.uuid4().hex[:8]}"
        _, config = self.prepare_completion(request)
        return await self.completion_response(request_id, request, config)

    async def completion_response(self, request_id, request, config):
        with profile_span(
            "http.completions",
            cat="request",
            args={"request_id": request_id, "max_tokens": config.max_new_tokens, "stream": request.stream},
        ):
            if request.stream:
                return StreamingResponse(
                    self._stream_completion(request_id, request.prompt, config, request.model or self.model_id),
                    media_type="text/event-stream",
                )

            full_text = ""
            finish_reason = ""
            usage = None
            final_output = None
            async for output in self.engine.add_request(request_id, request.prompt, config):
                if output.text:
                    full_text = output.text
                if output.finished:
                    final_output = output
                    finish_reason = self._map_finish_reason(output.finish_reason)
                    usage = ResponseUsage(
                        prompt_tokens=output.prompt_tokens,
                        completion_tokens=output.completion_tokens,
                        total_tokens=output.prompt_tokens + output.completion_tokens,
                    )

            # A worker failure is represented by a terminal TokenOutput with
            # ``finish_reason=error``.  Preserve the HTTP failure contract for
            # completions as well as chat completions so benchmark runners do
            # not record an empty HTTP 200 as a successful long-context run.
            if final_output is None:
                raise HTTPException(
                    status_code=503,
                    detail="inference ended without a terminal output",
                )
            if final_output.finish_reason == "error":
                raise HTTPException(
                    status_code=503,
                    detail="inference worker failed while serving the request",
                )

            response = CompletionResponse(
                id=request_id,
                created=int(time.time()),
                model=request.model or self.model_id,
                choices=[CompletionChoice(text=full_text, finish_reason=finish_reason)],
                usage=usage,
            )
            return JSONResponse(response.model_dump())

    async def prepare_chat(self, request):
        output_parser_spec = self._output_parser_spec(request)
        constraint_spec = self._constraint_spec(request, output_parser_spec)
        if constraint_spec is not None:
            await self._preflight_constraint(constraint_spec)
        prompt = self._apply_chat_template(
            self._inference_messages(request),
            request.chat_template_kwargs,
            reasoning_effort=request.reasoning_effort,
            tools=request.tools,
        )
        config = self._resolve_generate_config(request)

        return prompt, config, output_parser_spec, constraint_spec

    @staticmethod
    def _inference_messages(request: ChatCompletionRequest) -> list[ChatMessage]:
        """Use Gateway's suffix-only message view when a state lease is active.

        The full message list remains available for validation, tool parsing,
        and audit semantics.  The internal plan may carry a server-generated
        suffix view so the model chat template is applied only to the new
        turn; malformed or absent metadata safely falls back to full context.
        """
        plan = request.boom_kv_plan
        if not isinstance(plan, dict) or plan.get("context_mode") != "suffix_messages":
            return request.messages
        raw = plan.get("suffix_messages")
        if not isinstance(raw, list):
            return request.messages
        try:
            return [ChatMessage.model_validate(item) for item in raw]
        except (TypeError, ValueError):
            return request.messages

    async def _chat_completions(self, request: ChatCompletionRequest) -> StreamingResponse | JSONResponse:
        request_id = f"chatcmpl-{uuid.uuid4().hex[:8]}"
        prepare_started = time.perf_counter()
        prompt, config, output_parser_spec, constraint_spec = await self.prepare_chat(request)
        logger.info(
            "state_kv chat_prepare request_id=%s duration_ms=%.3f context_mode=%s "
            "prompt_chars=%d",
            request_id,
            (time.perf_counter() - prepare_started) * 1000.0,
            (request.boom_kv_plan or {}).get("context_mode", "full")
            if isinstance(request.boom_kv_plan, dict) else "full",
            len(prompt),
        )
        return await self.chat_response(request_id, request, prompt, config, output_parser_spec, constraint_spec)

    async def chat_response(self, request_id, request, prompt, config, output_parser_spec, constraint_spec):
        with profile_span(
            "http.chat_completions",
            cat="request",
            args={"request_id": request_id, "max_tokens": config.max_new_tokens, "stream": request.stream},
        ):
            if request.stream:
                return StreamingResponse(
                    self._stream_chat_completion(
                        request_id,
                        prompt,
                        config,
                        request.model or self.model_id,
                        output_parser_spec=output_parser_spec,
                        constraint_spec=constraint_spec,
                        parallel_tool_calls=request.parallel_tool_calls,
                        boom_kv_plan=request.boom_kv_plan,
                    ),
                    media_type="text/event-stream",
                )

            tokenize_started = time.perf_counter()
            prompt_token_ids = self._incremental_prompt_token_ids(prompt, request.boom_kv_plan)
            logger.info(
                "state_kv suffix_prompt_tokenize request_id=%s duration_ms=%.3f "
                "used=%s prompt_tokens=%d manifest_decode_cache_hit=%s prompt_digest_cache_hit=%s "
                "output_token_proof=%s",
                request_id,
                (time.perf_counter() - tokenize_started) * 1000.0,
                prompt_token_ids is not None,
                len(prompt_token_ids or ()),
                bool((request.boom_kv_plan or {}).get("_manifest_decode_cache_hit")),
                bool((request.boom_kv_plan or {}).get("_token_digest_cache_hit")),
                (request.boom_kv_plan or {}).get("_output_token_proof", "not_present"),
            )
            full_text = ""
            full_reasoning = ""
            tool_calls = ()
            finish_reason = ""
            usage = None
            final_output = None
            async for output in self.engine.add_request(
                request_id,
                prompt,
                config,
                output_parser_spec=output_parser_spec,
                **({"constraint_spec": constraint_spec} if constraint_spec else {}),
                **({"prompt_token_ids": prompt_token_ids} if prompt_token_ids is not None else {}),
                **({"boom_kv_plan": request.boom_kv_plan} if request.boom_kv_plan is not None else {}),
            ):
                if output.text:
                    full_text = output.text
                if output.reasoning:
                    full_reasoning = output.reasoning
                if output.finished:
                    final_output = output
                    finish_reason = self._chat_finish_reason(output)
                    tool_calls = output.tool_calls if request.parallel_tool_calls else output.tool_calls[:1]
                    usage = ResponseUsage(
                        prompt_tokens=output.prompt_tokens,
                        completion_tokens=output.completion_tokens,
                        total_tokens=output.prompt_tokens + output.completion_tokens,
                    )

            # A worker failure is represented by a terminal TokenOutput with
            # ``finish_reason=error``.  Do not turn that terminal marker into
            # an HTTP 200 empty completion: Gateway and benchmark runners
            # would otherwise record a fake zero-token success and a failed
            # long-context run could be mistaken for a latency win.
            if final_output is None:
                raise HTTPException(
                    status_code=503,
                    detail="inference ended without a terminal output",
                )
            if final_output.finish_reason == "error":
                raise HTTPException(
                    status_code=503,
                    detail="inference worker failed while serving the request",
                )

            boom_kv_manifest = (
                self.engine.build_kv_manifest(
                    final_output,
                    final_output.external_plan_result,
                    canonical_prompt=prompt,
                )
                if final_output is not None and hasattr(self.engine, "build_kv_manifest")
                else None
            )
            self._remember_token_manifest((boom_kv_manifest or {}).get("prompt_token_ids"))
            response = ChatCompletionResponse(
                id=request_id,
                object="chat.completion",
                created=int(time.time()),
                model=request.model or self.model_id,
                choices=[ChatCompletionChoice(
                    message=ChatMessage(
                        role="assistant",
                        content=full_text or (None if tool_calls else ""),
                        reasoning=full_reasoning or None,
                        tool_calls=[
                            ToolCall(id=call.id, function=FunctionCall(name=call.name, arguments=call.arguments))
                            for call in tool_calls
                        ] or None,
                    ),
                    finish_reason=finish_reason,
                )],
                usage=usage,
                boom_kv=boom_kv_manifest,
            )
            return JSONResponse(response.model_dump())

    async def _stream_completion(
        self, request_id: str, prompt: str, config: GenerateConfig, model: str
    ):
        with profile_span("http.stream_completion", cat="request", args={"request_id": request_id}):
            prev_text = ""
            async for output in self.engine.add_request(request_id, prompt, config):
                delta = output.text[len(prev_text):] if output.text else ""
                prev_text = output.text or prev_text
                finish_reason = self._map_finish_reason(output.finish_reason) if output.finished else None

                chunk = CompletionResponse(
                    id=request_id,
                    created=int(time.time()),
                    model=model,
                    choices=[CompletionChoice(text=delta, finish_reason=finish_reason)],
                )
                yield f"data: {json.dumps(chunk.model_dump())}\n\n"

                if output.finished:
                    # Terminal usage chunk (OpenAI stream_options.include_usage
                    # shape): empty choices, authoritative counts from the engine.
                    usage_chunk = CompletionResponse(
                        id=request_id,
                        created=int(time.time()),
                        model=model,
                        choices=[],
                        usage=ResponseUsage(
                            prompt_tokens=output.prompt_tokens,
                            completion_tokens=output.completion_tokens,
                            total_tokens=output.prompt_tokens + output.completion_tokens,
                        ),
                    )
                    yield f"data: {json.dumps(usage_chunk.model_dump())}\n\n"

                    profile_instant(
                        "http.stream_completion.finished",
                        cat="request",
                        args={"request_id": request_id, "finish_reason": finish_reason},
                    )
                    yield "data: [DONE]\n\n"
                    break

    async def _stream_chat_completion(
        self,
        request_id: str,
        prompt: str,
        config: GenerateConfig,
        model: str,
        *,
        output_parser_spec: OutputParserSpec | None = None,
        constraint_spec: ConstraintSpec | None = None,
        parallel_tool_calls: bool = True,
        boom_kv_plan: dict | None = None,
    ):
        # Once SSE headers have been sent, request-local parser failures must be
        # reported in the stream. Cancellation still propagates to engine cleanup.
        chunks = self._stream_chat_chunks(
            request_id, prompt, config, model, output_parser_spec=output_parser_spec,
            constraint_spec=constraint_spec,
            parallel_tool_calls=parallel_tool_calls,
            boom_kv_plan=boom_kv_plan,
        )
        try:
            async with contextlib.aclosing(chunks):
                async for chunk in chunks:
                    yield chunk
        except ValueError as exc:
            error = {"error": {"message": str(exc), "type": "invalid_model_output", "code": 400}}
            yield f"data: {json.dumps(error)}\n\n"
            yield "data: [DONE]\n\n"

    async def _stream_chat_chunks(
        self,
        request_id: str,
        prompt: str,
        config: GenerateConfig,
        model: str,
        *,
        output_parser_spec: OutputParserSpec | None,
        constraint_spec: ConstraintSpec | None,
        parallel_tool_calls: bool,
        boom_kv_plan: dict | None,
    ):
        with profile_span("http.stream_chat_completion", cat="request", args={"request_id": request_id}):
            prev_text = ""
            prev_reasoning = ""
            tokenize_started = time.perf_counter()
            prompt_token_ids = self._incremental_prompt_token_ids(prompt, boom_kv_plan)
            logger.info(
                "state_kv suffix_prompt_tokenize request_id=%s duration_ms=%.3f "
                "used=%s prompt_tokens=%d manifest_decode_cache_hit=%s prompt_digest_cache_hit=%s "
                "output_token_proof=%s",
                request_id,
                (time.perf_counter() - tokenize_started) * 1000.0,
                prompt_token_ids is not None,
                len(prompt_token_ids or ()),
                bool((boom_kv_plan or {}).get("_manifest_decode_cache_hit")),
                bool((boom_kv_plan or {}).get("_token_digest_cache_hit")),
                (boom_kv_plan or {}).get("_output_token_proof", "not_present"),
            )
            outputs = self.engine.add_request(
                request_id,
                prompt,
                config,
                output_parser_spec=output_parser_spec,
                **({"constraint_spec": constraint_spec} if constraint_spec else {}),
                **({"prompt_token_ids": prompt_token_ids}
                   if prompt_token_ids is not None else {}),
                **({"boom_kv_plan": boom_kv_plan} if boom_kv_plan is not None else {}),
            )
            async with contextlib.aclosing(outputs):
                async for output in outputs:
                    if output_parser_spec is not None:
                        delta = output.text_delta
                        reasoning_delta = output.reasoning_delta
                    else:
                        delta = output.text[len(prev_text):] if output.text else ""
                        prev_text = output.text or prev_text
                        reasoning_delta = output.reasoning[len(prev_reasoning):] if output.reasoning else ""
                        prev_reasoning = output.reasoning or prev_reasoning
                    finish_reason = self._chat_finish_reason(output) if output.finished else None
                    tool_deltas = [
                        self._tool_delta(item) for item in output.tool_call_deltas
                        if parallel_tool_calls or item.index == 0
                    ]

                    chunk = ChatCompletionResponse(
                        id=request_id,
                        object="chat.completion.chunk",
                        created=int(time.time()),
                        model=model,
                        choices=[ChatCompletionChoice(
                            delta=ChatDelta(
                                role="assistant",
                                content=delta or (None if tool_deltas else ""),
                                reasoning=reasoning_delta or None,
                                tool_calls=tool_deltas or None,
                            ),
                            finish_reason=finish_reason,
                        )],
                    )
                    yield f"data: {json.dumps(chunk.model_dump())}\n\n"

                    if output.finished:
                        boom_kv_manifest = self.engine.build_kv_manifest(
                            output,
                            output.external_plan_result,
                            canonical_prompt=prompt,
                        ) if hasattr(self.engine, "build_kv_manifest") else None
                        self._remember_token_manifest((boom_kv_manifest or {}).get("prompt_token_ids"))
                        usage_chunk = ChatCompletionResponse(
                            id=request_id,
                            object="chat.completion.chunk",
                            created=int(time.time()),
                            model=model,
                            choices=[],
                            usage=ResponseUsage(
                                prompt_tokens=output.prompt_tokens,
                                completion_tokens=output.completion_tokens,
                                total_tokens=output.prompt_tokens + output.completion_tokens,
                            ),
                            boom_kv=boom_kv_manifest,
                        )
                        yield f"data: {json.dumps(usage_chunk.model_dump())}\n\n"
                        profile_instant(
                            "http.stream_chat.finished",
                            cat="request",
                            args={"request_id": request_id, "finish_reason": finish_reason},
                        )
                        yield "data: [DONE]\n\n"
                        break

    def _incremental_prompt_token_ids(self, prompt: str, plan: dict | None) -> list[int] | None:
        """Reuse a stored prompt token prefix and tokenize only its suffix.

        A plan is an optimization hint. Any malformed, stale, or non-prefix
        manifest returns ``None`` so the engine takes its normal full-tokenize
        path. Qwen3's canonical chat delimiters are append-safe; the flag is
        persisted in the manifest so other templates can opt out.
        """
        if not isinstance(plan, dict) or plan.get("append_safe") is not True:
            return None
        # Keep a machine-readable reason for a safe fallback.  This is used
        # by request logs and makes output-page proof failures distinguishable
        # from ordinary prompt-only manifests without changing the fallback
        # semantics.
        plan["_output_token_proof"] = "not_present"
        # The page hashes are address-free, but the token sequence is only
        # reusable under the tokenizer and chat template that produced it.
        # PyPTO exposes both identity dimensions in its capability response;
        # reject a mismatched manifest before decoding or tokenizing its
        # suffix.  Older manifests omit these fields and retain the existing
        # prompt-only compatibility path.
        capability_fn = getattr(self.engine, "kv_capability", None)
        capability = capability_fn() if callable(capability_fn) else None
        if isinstance(capability, dict):
            for identity_key in ("tokenizer_fingerprint", "template_fingerprint"):
                expected = plan.get(identity_key)
                if expected not in (None, "") and capability.get(identity_key) != expected:
                    plan["_output_token_proof"] = "identity_mismatch"
                    return None
        elif any(plan.get(key) not in (None, "") for key in ("tokenizer_fingerprint", "template_fingerprint")):
            plan["_output_token_proof"] = "identity_unavailable"
            return None
        # Physical plan validation and block pinning happen once at engine
        # admission.  Re-validating every block here would duplicate the
        # prefix lookup on the hot path.  The canonical string/token boundary
        # checks below are sufficient to decide whether suffix tokenization is
        # semantically safe; a stale plan simply falls back to local admission.
        canonical = plan.get("canonical_prompt")
        previous_ids = plan.get("prompt_token_ids")
        manifest_decode_hit = False
        digest_cache_hit = False
        digest = plan.get("prompt_token_digest")
        if not isinstance(previous_ids, list) and isinstance(digest, str) and len(digest) == 64:
            cached_ids = self._token_manifest_cache.get("digest:" + digest)
            if cached_ids is not None:
                self._token_manifest_cache.move_to_end("digest:" + digest)
                previous_ids = cached_ids
                manifest_decode_hit = True
                digest_cache_hit = True
                plan["prompt_token_ids"] = previous_ids
                plan["_token_digest_cache_hit"] = True
        if not isinstance(previous_ids, list) and plan.get("prompt_token_ids_encoding") == "gzip+base64-json":
            encoded = plan.get("prompt_token_ids_gzip_base64")
            if not isinstance(encoded, str) or len(encoded) > 8_000_000:
                return None
            cache_key = hashlib.sha256(encoded.encode("ascii")).hexdigest()
            cached_ids = self._token_manifest_cache.get(cache_key)
            if cached_ids is not None:
                self._token_manifest_cache.move_to_end(cache_key)
                previous_ids = cached_ids
                manifest_decode_hit = True
            try:
                if previous_ids is None:
                    compressed = base64.b64decode(encoded, validate=True)
                    raw = gzip.decompress(compressed)
                    if len(raw) > 8_000_000:
                        return None
                    decoded = json.loads(raw)
                    if not isinstance(decoded, list):
                        return None
                    previous_ids = [int(token) for token in decoded]
                    self._token_manifest_cache[cache_key] = previous_ids
                    self._token_manifest_cache.move_to_end(cache_key)
                    while len(self._token_manifest_cache) > self._token_manifest_cache_capacity:
                        self._token_manifest_cache.popitem(last=False)
                plan["prompt_token_ids"] = previous_ids
            except (ValueError, OSError, json.JSONDecodeError):
                return None
        # Keep the diagnostic consistent for both cache representations.  A
        # digest-keyed token manifest is already decoded in memory, so it must
        # report the same hit as the gzip/base64 path; otherwise benchmark
        # traces attribute the saved decode work to the fallback path.
        plan["_manifest_decode_cache_hit"] = manifest_decode_hit
        if not isinstance(canonical, str) or not isinstance(previous_ids, list):
            return None
        # Output ids are an optional exact proof for reusing pages after the
        # original prompt.  They are decoded independently from prompt ids so
        # old manifests remain fully compatible with the prompt-only path.
        output_ids = plan.get("output_token_ids")
        output_manifest_cache_hit = False
        output_encoded = plan.get("output_token_ids_gzip_base64")
        if not isinstance(output_ids, list) and isinstance(output_encoded, str):
            if len(output_encoded) > 8_000_000:
                return None
            cache_key = "output:" + hashlib.sha256(output_encoded.encode("ascii")).hexdigest()
            cached_output = self._token_manifest_cache.get(cache_key)
            if cached_output is not None:
                self._token_manifest_cache.move_to_end(cache_key)
                output_ids = cached_output
                output_manifest_cache_hit = True
            else:
                try:
                    compressed = base64.b64decode(output_encoded, validate=True)
                    raw = gzip.decompress(compressed)
                    if len(raw) > 8_000_000:
                        return None
                    decoded = json.loads(raw)
                    if not isinstance(decoded, list):
                        return None
                    output_ids = [int(token) for token in decoded]
                    self._token_manifest_cache[cache_key] = output_ids
                    self._token_manifest_cache.move_to_end(cache_key)
                    while len(self._token_manifest_cache) > self._token_manifest_cache_capacity:
                        self._token_manifest_cache.popitem(last=False)
                except (ValueError, OSError, json.JSONDecodeError):
                    return None
            plan["output_token_ids"] = output_ids
        if output_ids is not None:
            plan["_output_token_proof"] = "pending"
            if plan.get("output_token_proof") not in (None, "exact"):
                plan["_output_token_proof"] = "invalid_proof_marker"
                return None
            if not isinstance(output_ids, list) or len(output_ids) > 131_072:
                plan["_output_token_proof"] = "invalid_output_ids"
                return None
            try:
                output_ids = [int(token) for token in output_ids]
            except (TypeError, ValueError):
                plan["_output_token_proof"] = "invalid_output_ids"
                return None
            output_count = plan.get("output_token_count")
            if output_count is None:
                plan["_output_token_proof"] = "missing_output_count"
                return None
            try:
                if int(output_count) != len(output_ids):
                    plan["_output_token_proof"] = "output_count_mismatch"
                    return None
            except (TypeError, ValueError):
                plan["_output_token_proof"] = "invalid_output_count"
                return None
            output_digest = plan.get("output_token_digest")
            if not isinstance(output_digest, str) or len(output_digest) != 64:
                plan["_output_token_proof"] = "missing_output_digest"
                return None
            payload = json.dumps(output_ids, separators=(",", ":")).encode()
            if hashlib.sha256(payload).hexdigest() != output_digest:
                plan["_output_token_proof"] = "digest_mismatch"
                return None
            plan["output_token_ids"] = output_ids
            plan["_output_manifest_decode_cache_hit"] = output_manifest_cache_hit
        if len(canonical) > 2_000_000 or len(previous_ids) > 131_072:
            return None
        if isinstance(digest, str) and len(digest) == 64 and not digest_cache_hit:
            payload = json.dumps(previous_ids, separators=(",", ":")).encode()
            if hashlib.sha256(payload).hexdigest() != digest:
                return None
        if not prompt.startswith(canonical):
            if plan.get("context_mode") != "suffix_messages":
                return None
        try:
            # Server-generated manifests already contain Python ints. Reuse
            # that list during overlap checks; the final combined list below
            # is the only prefix-sized allocation on the hot path.
            prefix_ids = (
                previous_ids
                if all(isinstance(token, int) for token in previous_ids)
                else [int(token) for token in previous_ids]
            )
            suffix_text = prompt if plan.get("context_mode") == "suffix_messages" else prompt[len(canonical):]
            with profile_span(
                "state_kv.suffix_tokenize",
                cat="state_kv",
                args={"prefix_tokens": len(prefix_ids), "suffix_chars": len(suffix_text),
                      "manifest_decode_hit": manifest_decode_hit},
            ):
                suffix_ids = [int(token) for token in self.engine.tokenizer.encode(suffix_text)]
                # Qwen3's append-safe continuation template starts with the same
                # assistant-generation marker that terminates the persisted
                # prefix.  Concatenating both sides would replay that marker and
                # add three unnecessary prefill tokens.  Trim only a short,
                # exact token overlap; the minimum length avoids dropping a
                # legitimate one-token suffix that happens to equal the prefix
                # tail, and all other templates continue with the old behavior.
                max_overlap = min(8, len(prefix_ids), len(suffix_ids))
                for overlap in range(max_overlap, 2, -1):
                    if prefix_ids[-overlap:] == suffix_ids[:overlap]:
                        suffix_ids = suffix_ids[overlap:]
                        break
                # An empty exact proof is meaningful for EOS/STOP before any
                # sampled token.  It still proves that the persisted prompt
                # boundary is unchanged, so mark it matched and allow the
                # prompt pages to be reused.  Using truthiness here would
                # silently downgrade zero-token terminal turns to the legacy
                # path.
                if output_ids is not None:
                    # The suffix message view starts with the assistant
                    # generation marker.  That marker is normally removed by
                    # the overlap trim above, but a template may emit a
                    # marker variant that is not byte/token identical to the
                    # persisted prompt tail.  Accept the exact output proof
                    # only when it occurs at the beginning or immediately
                    # after a short marker prefix.  This keeps the proof
                    # token-level and bounded while allowing Qwen3's
                    # ``<|im_start|>assistant`` wrapper to survive assembly.
                    proof_offset = 0
                    if suffix_ids[: len(output_ids)] != output_ids:
                        max_marker_tokens = min(16, len(suffix_ids))
                        proof_offset = next(
                            (
                                offset
                                for offset in range(1, max_marker_tokens + 1)
                                if suffix_ids[offset : offset + len(output_ids)] == output_ids
                            ),
                            -1,
                        )
                        if proof_offset < 0:
                            plan["_output_token_proof"] = "suffix_token_mismatch"
                            # The output page is not proven reusable, but the
                            # prompt manifest and chained prefix are still
                            # independently valid.  Keep the combined
                            # prefix+suffix token sequence so state-owned
                            # prompt pages can be attached; the engine only
                            # treats ``matched`` as permission to reuse
                            # output pages.  Returning None here would leave
                            # the server with the suffix-only prompt and could
                            # silently drop the long history.
                        else:
                            plan["_output_token_proof"] = "matched"
                    else:
                        plan["_output_token_proof"] = "matched"
                    plan["_output_token_proof_offset"] = proof_offset
        except (TypeError, ValueError, AttributeError):
            return None
        # The Gateway digest check covers the complete persisted prefix, the
        # canonical boundary check above covers the prompt, and output pages
        # are marked reusable only after their exact token proof succeeds.
        # Keep this request-local marker out of persisted authority; the
        # engine uses it solely to reuse resolver page hashes during attach.
        if plan.get("_output_token_proof") in {
            "not_present", "matched", "suffix_token_mismatch"
        }:
            plan["_prompt_token_manifest_verified"] = True
        combined = list(prefix_ids)
        combined.extend(suffix_ids)
        return combined or None

    def _remember_token_manifest(self, prompt_token_ids: list[int] | tuple[int, ...] | None) -> None:
        """Keep completed prompt ids by digest for the next state turn."""
        if not prompt_token_ids:
            return
        ids = [int(token) for token in prompt_token_ids]
        digest = hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()
        key = "digest:" + digest
        self._token_manifest_cache[key] = ids
        self._token_manifest_cache.move_to_end(key)
        while len(self._token_manifest_cache) > self._token_manifest_cache_capacity:
            self._token_manifest_cache.popitem(last=False)

    @staticmethod
    def _tool_delta(delta: ToolCallDelta) -> DeltaToolCall:
        return DeltaToolCall(
            index=delta.index, id=delta.id, type="function" if delta.id else None,
            function=DeltaFunctionCall(name=delta.name, arguments=delta.arguments or None),
        )

    @classmethod
    def _chat_finish_reason(cls, output: TokenOutput) -> str:
        if (
            output.finish_reason in ("FINISHED_EOS", "FINISHED_STOP")
            and output.tool_calls and all(call.complete for call in output.tool_calls)
        ):
            return "tool_calls"
        return cls._map_finish_reason(output.finish_reason)

    def _apply_chat_template(
        self,
        messages: list[ChatMessage],
        chat_template_kwargs: dict | None = None,
        *,
        reasoning_effort: str | None = None,
        tools: list[ChatTool] | None = None,
    ) -> str:
        """Apply the model's official chat template, forwarding chat_template_kwargs.

        ``chat_template_kwargs`` (e.g. ``{"enable_thinking": False}`` for Qwen3) is
        passed straight through to ``apply_chat_template``, mirroring vLLM so clients
        control thinking mode per request.
        """
        hf_messages = [m.model_dump(exclude_none=True) for m in messages]
        for original, message in zip(messages, hf_messages):
            message["content"] = original.content
        kwargs: dict = {"tokenize": False, "add_generation_prompt": True}
        kwargs.update(self._chat_kwargs(chat_template_kwargs, reasoning_effort))
        if tools:
            kwargs["tools"] = [tool.model_dump(exclude_none=True) for tool in tools]
        kwargs["tokenize"] = False
        kwargs["add_generation_prompt"] = True
        return self.engine.tokenizer.apply_chat_template(hf_messages, **kwargs)

    @staticmethod
    def _chat_kwargs(chat_template_kwargs: dict | None, reasoning_effort: str | None) -> dict:
        kwargs = dict(chat_template_kwargs or {})
        if reasoning_effort is not None:
            if reasoning_effort == "none":
                kwargs["enable_thinking"] = False
                kwargs["thinking"] = False
            else:
                kwargs.setdefault("enable_thinking", True)
            kwargs["reasoning_effort"] = reasoning_effort
        return kwargs

    @staticmethod
    def _validate_chat_request(request: ChatCompletionRequest) -> str | dict:
        if "tools" in (request.chat_template_kwargs or {}):
            raise ValueError("tools must be supplied as a top-level request field")
        choice = request.tool_choice
        if choice is None:
            choice = "auto" if request.tools else "none"
        names = [tool.function.name for tool in request.tools or ()]
        if isinstance(choice, dict):
            function = choice.get("function")
            if (
                set(choice) != {"type", "function"}
                or choice.get("type") != "function"
                or not isinstance(function, dict)
                or set(function) != {"name"}
                or function.get("name") not in names
            ):
                raise ValueError("named tool_choice must select a declared function")
        elif choice not in ("none", "auto", "required"):
            raise ValueError("tool_choice must be none, auto, required, or a declared function")
        if choice != "none" and not request.tools:
            raise ValueError("enabled tool_choice requires non-empty tools")
        if len(set(names)) != len(names):
            raise ValueError("tool function names must be unique")
        for message in request.messages:
            calls = message.tool_calls or ()
            if calls and message.role != "assistant":
                raise ValueError("only assistant messages can contain tool_calls")
            if message.content is None and not (message.role == "assistant" and calls):
                raise ValueError("message content must be text, or null for an assistant tool call")
            if message.role == "tool" and not message.tool_call_id:
                raise ValueError("tool messages require tool_call_id")
            if len({call.id for call in calls}) != len(calls):
                raise ValueError("assistant tool call IDs must be unique")
            for call in calls:
                if not isinstance(json.loads(call.function.arguments), dict):
                    raise ValueError("tool call arguments must encode an object")
        return choice

    def _constraint_spec(
        self, request: ChatCompletionRequest, parser_spec: OutputParserSpec | None,
    ) -> ConstraintSpec | None:
        """Enable structural generation only for vLLM-compatible tool-choice cases."""
        choice = self._validate_chat_request(request)
        if choice == "none" or (
            choice == "auto" and not any(tool.function.strict for tool in request.tools or ())
        ):
            return None
        if parser_spec is None or parser_spec.parser_id != "deepseek_v4":
            raise ValueError("the model has no DeepSeek V4 structural-tool format")
        engine_config = getattr(self.engine, "config", None)
        if getattr(engine_config, "executor_cls", None) != "PyptoDeepSeekV4DSparkExecutor":
            raise ValueError("constrained tool generation currently requires DeepSeek V4 DSpark")
        if importlib.util.find_spec("xgrammar") is None:
            raise ValueError("xgrammar is required for constrained tool generation")
        return ConstraintSpec(
            provider_id="xgrammar",
            format_id="deepseek_v4",
            tools=tuple(tool.model_dump(mode="json", exclude_none=True) for tool in request.tools or ()),
            tool_choice=choice,
            reasoning=parser_spec.initial_state == "reasoning",
            parallel_tool_calls=request.parallel_tool_calls,
        )

    async def _preflight_constraint(self, spec: ConstraintSpec, initial_tokens=()) -> None:
        """Reject unsupported schemas before an SSE response or worker batch starts."""
        async with self._constraint_preflight_lock:
            try:
                await asyncio.to_thread(self._compile_constraint_for_preflight, spec, initial_tokens)
            except (RuntimeError, ValueError) as exc:
                raise ValueError(f"invalid tool constraint: {exc}") from exc

    def _compile_constraint_for_preflight(self, spec: ConstraintSpec, initial_tokens=()) -> None:
        if self._constraint_preflight_provider is None:
            model_vocab_size = int(read_model_config(self.engine.config.model_dir)["vocab_size"])
            self._constraint_preflight_provider = XGrammarProvider(
                self.engine.tokenizer, model_vocab_size
            )
        with profile_span("ServingServer.constraint_preflight", cat="constraints"):
            state = self._constraint_preflight_provider.compile(spec)
        try:
            state.accept(initial_tokens)
        finally:
            state.close()

    def _output_parser_spec(
        self,
        request: ChatCompletionRequest,
    ) -> OutputParserSpec | None:
        """Freeze model-output semantics before generation starts."""
        tool_choice = self._validate_chat_request(request)
        parser_id = getattr(self.engine.tokenizer, "output_parser_id", None)
        has_tool_history = any(m.tool_calls or m.role == "tool" for m in request.messages)
        if (request.tools or has_tool_history) and not supports_tool_calls(parser_id):
            raise ValueError("the model has no tool-call parser")
        if (
            getattr(self.engine.tokenizer, "output_parser_requires_tool_context", False)
            and not (request.tools or has_tool_history)
        ):
            return None
        if not parser_id:
            return None
        kwargs = self._chat_kwargs(request.chat_template_kwargs, request.reasoning_effort)
        thinking = bool(
            kwargs.get("thinking", False) or kwargs.get("enable_thinking", False)
            or kwargs.get("thinking_mode") == "thinking"
        ) and kwargs.get("reasoning_effort") != "none"
        return OutputParserSpec(
            parser_id=str(parser_id),
            initial_state="reasoning" if thinking else "content",
            include_reasoning=request.include_reasoning,
            tool_choice="required" if tool_choice == "required" or isinstance(tool_choice, dict) else tool_choice,
            tool_names=tuple(tool.function.name for tool in request.tools or ()),
        )

    @staticmethod
    def _map_finish_reason(reason: str) -> str:
        mapping = {
            "FINISHED_EOS": "stop",
            "FINISHED_LENGTH": "length",
            "FINISHED_STOP": "stop",
            "FINISHED_ABORTED": "aborted",
            "error": "error",
        }
        return mapping.get(reason, "stop")


def create_serving_app(
    async_engine: AsyncLLMEngine,
    model_id: str,
    generate_config: GenerateConfig,
) -> FastAPI:
    server = ServingServer(async_engine, model_id, generate_config)
    return server.app
