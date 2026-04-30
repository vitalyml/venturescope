"""Shared router configuration constants."""

# Models used by the dialog agent and token-probability classifier.
DEFAULT_AGENT_MODEL = "gpt-5"  # Model that drives the dialog and tool calls.
DEFAULT_CLASSIFIER_MODEL = "gpt-5.4"  # Model used for single-token profile scoring.

# Safety limits for the dialog loop.
DEFAULT_MAX_ITERATIONS = 15  # Hard stop for internal agent/tool turns.
DEFAULT_MAX_QUESTIONS = 5  # Maximum number of questions shown to the user.

# Profile and probability conventions.
GENERIC_PROFILE_NAME = "generic"  # Fallback schema excluded from concrete routing.
UNCLEAR_LABEL_NAME = "unclear"  # Classifier label for "not enough monetization info".
UNCLEAR_DOMINANT_THRESHOLD = 0.30  # Raw logprob above this triggers a forced question.
LABEL_PROB_SMOOTHING = 0.25  # Uniform smoothing mixed into classifier probabilities.
PERCENT_MIN = 0  # Lower bound for percent-like fields.
PERCENT_TOTAL = 100  # Total probability mass after percent normalization.

# OpenAI call settings.
AGENT_TEMPERATURE = 0.3  # Sampling temperature for non-reasoning dialog models.
CLASSIFIER_MAX_COMPLETION_TOKENS = 32  # Short cap because classifier returns one label.
CLASSIFIER_TEMPERATURE = 0  # Deterministic classifier setting for non-reasoning models.
MAX_AGENT_COMPLETION_TOKENS = 2000  # Completion cap for non-reasoning dialog models.
MAX_TOP_LOGPROBS = 20  # Maximum token alternatives requested from classifier.
MAX_REASONING_COMPLETION_TOKENS = 4000  # Larger cap for reasoning-model tool planning.
REASONING_MODEL_PREFIXES = ("gpt-5", "o")  # Models that should not receive temperature.

# Tool schema limits passed to the agent.
MAX_ANSWER_OPTIONS = 5  # Maximum choices in a clarifying question.
MAX_SELECTED_PROFILES = 2  # Maximum profiles allowed in the final answer.
MIN_ANSWER_OPTIONS = 2  # Minimum choices in a clarifying question.
MIN_SELECTED_PROFILES = 1  # Minimum profiles required in the final answer.

# Prompt heuristic for deciding whether an idea is too sparse.
SPARSE_IDEA_WORD_THRESHOLD = 10  # Below this, ask for product context first.
