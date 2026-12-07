"""Shared google-genai Vertex AI client, for anything that talks to
Gemini directly rather than through the ADK Runner - agent/
filler_classifier.py's fast side-call, and the eval harness's
caller/judge (see their own docstrings for why each bypasses ADK).
"""
from __future__ import annotations

from google import genai

from .config import settings

client = genai.Client(
    vertexai=True,
    project=settings.google_cloud_project,
    location=settings.google_cloud_location,
)
