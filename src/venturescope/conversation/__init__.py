"""Conversation manager subpackage (checkpointer, graph, façade)."""

from venturescope.conversation.graph import (
    SOFT_NOTICE_PREFIX,
    CompiledConversationGraph,
    build_graph,
    is_profile_complete,
    run_turn,
    suggested_answers_for_question,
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
    RouterTurn,
    RoutingResult,
    SchemaDialogRouter,
    build_router,
)
from venturescope.conversation.state import (
    FIELD_TO_PATH,
    ConversationState,
    Msg,
    field_name_for_path,
    get_schema_path_value,
    is_schema_path_filled,
    question_to_schema_path,
)

__all__ = [
    "AssistantReply",
    "CompiledConversationGraph",
    "ConversationManager",
    "ConversationRouter",
    "ConversationState",
    "ConversationView",
    "ERROR_BANNER_TEMPLATE",
    "FIELD_TO_PATH",
    "ManagerError",
    "MessageView",
    "Msg",
    "RouterTurn",
    "RoutingResult",
    "SEED_GREETING",
    "SOFT_NOTICE_PREFIX",
    "SchemaDialogRouter",
    "SessionFactory",
    "TurnInProgressError",
    "build_graph",
    "build_router",
    "field_name_for_path",
    "get_schema_path_value",
    "is_profile_complete",
    "is_schema_path_filled",
    "question_to_schema_path",
    "run_turn",
    "suggested_answers_for_question",
]
