# VentureScope — C4 dynamic view for routing confirmation and schema progression (schema branch)

```mermaid
C4Dynamic
title VentureScope dynamic diagram for latest origin/schema

Person(founder, "Founder / analyst", "Uses the main chat UI.")
System_Ext(openai, "OpenAI API", "LLM provider.")
ContainerDb(postgres, "PostgreSQL database", "PostgreSQL 16", "public + langgraph state.")

Container_Boundary(app_boundary, "Streamlit application") {
    Component(ui, "Streamlit UI", "src/venturescope/app.py", "Queues prompts and renders replies.")
    Component(manager, "ConversationManager", "src/venturescope/conversation/manager.py", "Persists turns and invokes graph work.")
    Component(graph, "Conversation graph", "src/venturescope/conversation/graph.py", "Runs route_if_needed, extract_if_applicable, decide_stop, compose_reply, and advance.")
    Component(adapter, "SchemaDialogRouter", "src/venturescope/conversation/router_adapter.py", "Handles router confirmation and unresolved outcomes.")
    Component(router, "Router dialog runtime", "src/venturescope/router/dialog.py", "Runs tool-driven routing with evidence gates.")
    Component(evidence, "RevenueEvidence gate", "src/venturescope/router/evidence.py", "Blocks premature resolved routing.")
    Component(extractor, "BusinessSchemaExtractor", "src/venturescope/extraction/extractor.py", "Merges and validates BusinessSchema updates.")
}

Rel(founder, ui, "1. Send initial idea or confirmation answer")
Rel(ui, manager, "2. handle_user_message(conversation_id, text, client_message_id)")
Rel(manager, postgres, "3. Persist user message as processing", "SQL")
Rel(manager, graph, "4. run_turn(thread_id)")
Rel(graph, adapter, "5. route_if_needed -> SchemaDialogRouter.advance()")
Rel(adapter, router, "6. start_router_dialog() / continue_router_dialog()")
Rel(router, evidence, "7. extract_revenue_evidence() before classify/submit")
Rel(router, openai, "8. Request tool-planned router turn and extraction-style evidence", "HTTPS")
Rel(adapter, graph, "9. Return confirmation question, unresolved outcome, or RoutingResult")
Rel(graph, extractor, "10. On later answered schema turns, extract_if_applicable() merges the previous answer")
Rel(extractor, openai, "11. Request structured partial schema", "HTTPS")
Rel(extractor, graph, "12. Return merged validated BusinessSchema payload")
Rel(graph, manager, "13. Produce assistant_reply, updated state, and optional new_schema")
Rel(manager, postgres, "14. Persist assistant message, optional snapshot, and statuses", "SQL / PostgresSaver")
Rel(ui, founder, "15. Render confirmation prompt, next schema question, unresolved reply, or final summary")

UpdateRelStyle(founder, ui, $offsetY="-30")
UpdateRelStyle(ui, manager, $offsetY="-10")
UpdateRelStyle(manager, graph, $offsetX="35", $offsetY="-10")
UpdateRelStyle(graph, adapter, $offsetX="45", $offsetY="-15")
UpdateRelStyle(adapter, router, $offsetX="60", $offsetY="-10")
UpdateRelStyle(router, evidence, $offsetX="35", $offsetY="22")
UpdateRelStyle(router, openai, $offsetX="45", $offsetY="-20")
UpdateRelStyle(graph, extractor, $offsetX="20", $offsetY="28")
UpdateRelStyle(extractor, openai, $offsetX="-15", $offsetY="30")
UpdateRelStyle(manager, postgres, $offsetX="-70", $offsetY="28")
```

## Behavior emphasized here

- The first routing phase is no longer a simple classifier call. The graph delegates to `SchemaDialogRouter`, which may return a confirmation question, an unresolved outcome, or a concrete `RoutingResult`.
- Confirmation is explicit runtime state: `_AWAITING_CONFIRMATION` lives in the router session payload until the user says yes or no.
- `RevenueEvidence` is a hard gate. If monetization is unknown, the router must ask another question or call `submit_unresolved_answer`; it cannot jump straight to a resolved profile.
- `ask_open` exists for free-text clarifications when `ask_user` options would be too constraining.
- Schema extraction happens only after profile progression begins. `extract_if_applicable()` maps the previously asked profile question to a schema path via `FIELD_TO_PATH`, then `BusinessSchemaExtractor` merges and revalidates the result.
- Final stop logic is driven by real schema/profile artifacts: `is_profile_complete()` checks `critical_parameters` from the loaded profile JSON, while finalized replies render collected values through profile terminology.
