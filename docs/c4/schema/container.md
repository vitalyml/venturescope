# VentureScope — C4 container view (schema branch)

```mermaid
C4Container
title VentureScope container diagram for origin/schema

Person(founder, "Founder / analyst", "Uses the router UI to classify a business idea and answer follow-up questions.")
System_Ext(openai, "OpenAI API", "External LLM service used for agent dialog and classification.")
System_Ext(profile_data, "Profile JSON files", "Static business archetype definitions under src/venturescope/schema/profiles/.")

System_Boundary(venturescope_boundary, "VentureScope") {
    Container(router_app, "Router application", "Python 3.12, Streamlit", "Runs the router dialog, profile classification loop, and schema-oriented business modeling workflow.")
}

Rel(founder, router_app, "Uses", "Browser")
Rel(router_app, openai, "Uses for agent turns and profile classification", "HTTPS")
Rel(router_app, profile_data, "Loads archetype definitions and terminology", "JSON file access")

UpdateRelStyle(founder, router_app, $offsetY="-20")
UpdateRelStyle(router_app, openai, $offsetY="-30")
UpdateRelStyle(router_app, profile_data, $offsetY="10")
```

## Container responsibilities

### Router application

- `src/venturescope/router/app.py` provides a Streamlit UI for manual router testing.
- `src/venturescope/router/dialog.py` orchestrates the multi-turn router session.
- `src/venturescope/router/agent.py` and `src/venturescope/router/classifier.py` coordinate LLM-backed decision making.
- `src/venturescope/schema/` defines the business data model that gives the router its domain structure.

## State and persistence model

- Router session state lives in-memory as `RouterSession` and related models from `src/venturescope/router/models.py`.
- UI-level continuity relies on Streamlit session state in `src/venturescope/router/app.py`.
- Profile definitions are persisted as static JSON files under `src/venturescope/schema/profiles/`.
- There is no database container in this branch architecture.
