"""Quail: a declarative query engine for AI_FILTER and AI_JOIN."""

import _quail_native

from quail.api import Query, RefusalError, Session
from quail.api.compile import SQLDialect
from quail.api.config import EngineConfig
from quail.api.extract_sol import ExtractionPass, extraction_speed_of_light
from quail.api.prompts import bind_join_prompt, bind_prompt
from quail.api.sol import SpeedOfLightEstimate, speed_of_light_estimate
from quail.catalog import ADBC, ODBC, DocumentProvider, ScanRequest, TableProvider
from quail.common.expressions import ColumnRef
from quail.execution.result import QueryResult
from quail.extensions import ExtensionRegistry
from quail.physical import ExtensionNode, PhysicalGraph, PhysicalNode
from quail.physical.lowering import lower_prompt
from quail.remote.client import QueryFailedError, QueryRun, QueryStatus

SHARED_PRE = _quail_native.SHARED_PRE

__all__ = [
    "ADBC",
    "ODBC",
    "SHARED_PRE",
    "ColumnRef",
    "DocumentProvider",
    "EngineConfig",
    "ExtractionPass",
    "ExtensionNode",
    "ExtensionRegistry",
    "PhysicalGraph",
    "PhysicalNode",
    "Query",
    "QueryFailedError",
    "QueryResult",
    "QueryRun",
    "QueryStatus",
    "RefusalError",
    "ScanRequest",
    "Session",
    "SpeedOfLightEstimate",
    "SQLDialect",
    "TableProvider",
    "bind_join_prompt",
    "bind_prompt",
    "extraction_speed_of_light",
    "lower_prompt",
    "speed_of_light_estimate",
]
