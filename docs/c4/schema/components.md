# VentureScope — C4 component view (schema branch)

```mermaid
C4Component
title VentureScope component diagram for origin/schema

Person(founder, "Founder / analyst", "Uses the router UI in a browser.")
System_Ext(openai, "OpenAI API", "LLM provider for routing turns and classification.")
System_Ext(profile_data, "Profile JSON files", "Business archetype definitions and terminology.")

Container_Boundary(app_boundary, "Router application") {
    Component(ui, "Router Streamlit UI", "src/venturescope/router/app.py", "Collects business idea input, renders router questions, and shows classification results.")
    Component(dialog, "Dialog controller", "src/venturescope/router/dialog.py", "Manages RouterSession lifecycle, coordinates agent turns, and handles tool calls.")
    Component(agent, "Agent executor", "src/venturescope/router/agent.py", "Runs a single LLM agent turn and normalizes tool-call output.")
    Component(classifier, "Profile classifier", "src/venturescope/router/classifier.py", "Computes profile probability distributions via a separate classification model.")
    Component(tooling, "Router tools", "src/venturescope/router/tools.py", "Defines classify, ask_user, and submit_final_answer tool contracts.")
    Component(session_models, "Router session models", "src/venturescope/router/models.py", "Defines RouterSession, RouterStep, RouterResult, UserAnswer, and related in-memory state.")
    Component(profile_loader, "Profile loader", "src/venturescope/router/profiles.py", "Loads business profile JSON files and builds router context from them.")
    Component(schema_models, "Business schema models", "src/venturescope/schema/*.py", "Defines BusinessSchema, core financial structures, revenue streams, and customer dynamics.")
    Component(settings, "Settings", "src/venturescope/config.py", "Loads the OpenAI API key and runtime configuration.")
}

Rel(founder, ui, "Uses", "Browser")
Rel(ui, dialog, "Starts and continues router sessions")
Rel(dialog, session_models, "Creates and updates router session state")
Rel(dialog, agent, "Requests agent turns")
Rel(dialog, classifier, "Requests profile distributions via classify tool")
Rel(dialog, tooling, "Executes classify, ask_user, and submit_final_answer tools")
Rel(dialog, profile_loader, "Loads profile context for the session")
Rel(profile_loader, profile_data, "Reads profile definitions", "JSON")
Rel(profile_loader, schema_models, "Aligns profile data with business schema concepts")
Rel(agent, openai, "Calls LLM for dialog turns", "HTTPS")
Rel(classifier, openai, "Calls LLM for classification", "HTTPS")
Rel(agent, tooling, "Produces tool-call requests")
Rel(classifier, session_models, "Updates probability distributions and final result state")
Rel(settings, agent, "Provides API credentials")
Rel(settings, classifier, "Provides API credentials")

UpdateRelStyle(ui, dialog, $offsetY="-20")
UpdateRelStyle(dialog, agent, $offsetX="55", $offsetY="-10")
UpdateRelStyle(dialog, classifier, $offsetX="50", $offsetY="20")
UpdateRelStyle(dialog, session_models, $offsetX="-70", $offsetY="15")
UpdateRelStyle(profile_loader, profile_data, $offsetX="45", $offsetY="-10")
UpdateRelStyle(agent, openai, $offsetY="-20")
UpdateRelStyle(classifier, openai, $offsetX="55", $offsetY="15")
```

## Why this component split

- `dialog.py` is the real orchestration center in this branch, so it replaces the later `ConversationManager` role in the component view.
- Agent execution and profile classification are shown separately because the branch uses them as distinct LLM-backed concerns.
- Profile loading is explicit because static archetype files are central to how this branch reasons about business types.
- The business schema is present as a supporting domain model rather than as a persisted snapshot pipeline.
