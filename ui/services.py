"""Shared cached service factories for the RepoMind dashboard."""

from __future__ import annotations

import streamlit as st

from repository_intelligence import (
    ChangeImpactService,
    CodeIntelligenceService,
    DependencyService,
    ProjectExplainerService,
    RepositoryInvestigationAgent,
    RepositoryService,
    RepositorySettings,
)


@st.cache_resource
def get_repository_service() -> RepositoryService:
    """Return a shared RepositoryService configured with default settings."""
    return RepositoryService(RepositorySettings())


@st.cache_resource
def get_code_intelligence_service() -> CodeIntelligenceService:
    """Return a shared CodeIntelligenceService configured with default settings."""
    return CodeIntelligenceService(RepositorySettings())


@st.cache_resource
def get_dependency_service() -> DependencyService:
    """Return a shared DependencyService configured with default settings."""
    return DependencyService(RepositorySettings())


@st.cache_resource
def get_investigation_agent() -> RepositoryInvestigationAgent:
    """Return a shared RepositoryInvestigationAgent configured with default settings."""
    return RepositoryInvestigationAgent(RepositorySettings())


@st.cache_resource
def get_change_impact_service() -> ChangeImpactService:
    """Return a shared ChangeImpactService configured with default settings."""
    return ChangeImpactService(RepositorySettings())


@st.cache_resource
def get_project_explainer_service() -> ProjectExplainerService:
    """Return a shared ProjectExplainerService configured with default settings."""
    return ProjectExplainerService(RepositorySettings())
