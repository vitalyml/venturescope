# VentureScope — C4 system context (schema branch)

```mermaid
C4Context
title VentureScope system context for origin/schema

Person(founder, "Founder / analyst", "Provides a business idea and answers router follow-up questions in the router test UI.")
System_Ext(openai, "OpenAI API", "Provides both agent turns and profile classification calls.")
System_Ext(profile_data, "Business profile definitions", "Static JSON profile files that define archetypes, terminology, and critical parameters.")

System_Boundary(venturescope_boundary, "VentureScope") {
    System(venturescope, "VentureScope router system", "Streamlit-based router and schema modeling application for classifying business ideas against predefined archetypes.")
}

Rel_L(founder, venturescope, "Uses", "Browser")
Rel_U(venturescope, openai, "Requests agent turns and classification results", "HTTPS")
Rel_R(venturescope, profile_data, "Loads profile definitions and schema context", "JSON files")

UpdateRelStyle(founder, venturescope, $offsetY="-20")
UpdateRelStyle(venturescope, openai, $offsetX="10", $offsetY="-30")
UpdateRelStyle(venturescope, profile_data, $offsetY="-10")

UpdateLayoutConfig($c4ShapeInRow="2", $c4BoundaryInRow="1")
```

## Scope captured here

- `src/venturescope/router/app.py` is the main interactive entrypoint for the branch.
- `src/venturescope/router/` contains the core classification dialog system.
- `src/venturescope/schema/` and `src/venturescope/schema/profiles/*.json` provide the business model and archetype definitions the router works against.
- OpenAI is the only external runtime service in this branch model.
