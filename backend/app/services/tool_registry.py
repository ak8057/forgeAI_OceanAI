from dataclasses import dataclass
from functools import lru_cache


@dataclass(frozen=True)
class RegisteredTool:
    tool_id: str
    name: str
    description: str
    supported_operations: tuple[str, ...]
    configured: bool
    authorized_operations: tuple[str, ...]


@dataclass(frozen=True)
class ConfiguredIntegration:
    integration_id: str
    name: str
    description: str
    supported_operations: tuple[str, ...]
    configured: bool
    authorized_operations: tuple[str, ...]


class ToolRegistry:
    def __init__(self, tools: tuple[RegisteredTool, ...] = ()) -> None:
        self._tools = tools

    def list_tools(self) -> tuple[RegisteredTool, ...]:
        return self._tools


class IntegrationRegistry:
    def __init__(self, integrations: tuple[ConfiguredIntegration, ...] = ()) -> None:
        self._integrations = integrations

    def list_integrations(self) -> tuple[ConfiguredIntegration, ...]:
        return self._integrations


@lru_cache
def get_tool_registry() -> ToolRegistry:
    return ToolRegistry()


@lru_cache
def get_integration_registry() -> IntegrationRegistry:
    return IntegrationRegistry()
