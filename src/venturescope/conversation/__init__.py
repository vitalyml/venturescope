"""Conversation manager subpackage (checkpointer, graph, façade)."""

from venturescope.conversation.graph import (
    SOFT_NOTICE_PREFIX,
    CompiledConversationGraph,
    build_graph,
    run_turn,
)
from venturescope.conversation.manager import (
    ERROR_BANNER_TEMPLATE,
    SEED_GREETING,
    AssistantReply,
    ConversationManager,
    ConversationView,
    ManagerError,
    MessageView,
    SessionFactory,
    TurnInProgressError,
)
from venturescope.conversation.router_adapter import (
    ConversationRouter,
    RouterAdapterSession,
    RouterTurn,
    RoutingResult,
    SchemaDialogRouter,
    build_router,
)
from venturescope.conversation.state import (
    ConversationState,
    Msg,
)

__all__ = [
    "AssistantReply",
    "CompiledConversationGraph",
    "ConversationManager",
    "ConversationRouter",
    "ConversationState",
    "ConversationView",
    "ERROR_BANNER_TEMPLATE",
    "ManagerError",
    "MessageView",
    "Msg",
    "RouterAdapterSession",
    "RouterTurn",
    "RoutingResult",
    "SEED_GREETING",
    "SOFT_NOTICE_PREFIX",
    "SchemaDialogRouter",
    "SessionFactory",
    "TurnInProgressError",
    "build_graph",
    "build_router",
    "run_turn",
]
