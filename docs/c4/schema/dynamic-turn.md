# VentureScope — C4 dynamic view for one router turn (schema branch)

```mermaid
C4Dynamic
title VentureScope dynamic diagram for one router dialog turn on origin/schema

Person(founder, "Founder / analyst", "Uses the router UI in a browser.")
System_Ext(openai, "OpenAI API", "External LLM service used for both dialog and classification.")
System_Ext(profile_data, "Profile JSON files", "Static business archetype definitions.")

Container_Boundary(app_boundary, "Router application") {
    Component(ui, "Router Streamlit UI", "app.py", "Collects idea input and renders questions/results.")
    Component(dialog, "Dialog controller", "dialog.py", "Runs the router session lifecycle.")
    Component(agent, "Agent executor", "agent.py", "Executes one agent turn.")
    Component(classifier, "Profile classifier", "classifier.py", "Computes profile probabilities.")
    Component(tooling, "Router tools", "tools.py", "Defines classify, ask_user, submit_final_answer tools.")
    Component(session_models, "Router session models", "models.py", "Stores transient dialog state.")
    Component(profile_loader, "Profile loader", "profiles.py", "Loads static profile definitions.")
}

Rel(founder, ui, "1. Submit a business idea")
Rel(ui, dialog, "2. start_router_dialog()")
Rel(dialog, profile_loader, "3. Load business profiles and build context")
Rel(profile_loader, profile_data, "4. Read profile JSON files")
Rel(dialog, session_models, "5. Create RouterSession")
Rel(dialog, agent, "6. continue_router_dialog() requests an agent turn")
Rel(agent, openai, "7. Generate assistant message and tool calls", "HTTPS")
Rel(agent, tooling, "8. Emit classify / ask_user / submit_final_answer tool request")
Rel(dialog, classifier, "9. Execute classify tool when needed")
Rel(classifier, openai, "10. Compute profile distribution", "HTTPS")
Rel(dialog, session_models, "11. Update dialog state, question state, and distribution")
Rel(ui, founder, "12. Render question or final classification result")

UpdateRelStyle(founder, ui, $offsetY="-30")
UpdateRelStyle(ui, dialog, $offsetY="-10")
UpdateRelStyle(dialog, profile_loader, $offsetX="-60", $offsetY="-15")
UpdateRelStyle(dialog, agent, $offsetX="70", $offsetY="-15")
UpdateRelStyle(agent, tooling, $offsetX="45", $offsetY="20")
UpdateRelStyle(dialog, classifier, $offsetX="65", $offsetY="20")
UpdateRelStyle(classifier, openai, $offsetX="40", $offsetY="-10")
UpdateRelStyle(dialog, session_models, $offsetX="-90", $offsetY="25")
```

## Behavior emphasized here

- The core runtime loop is a router dialog, not a snapshotting conversation workflow.
- State remains transient in `RouterSession` rather than being written to a database.
- The same external LLM provider supports two distinct responsibilities: agent interaction and profile classification.
- Profile definitions behave like structured knowledge inputs that shape the dialog but are not mutable runtime state.
