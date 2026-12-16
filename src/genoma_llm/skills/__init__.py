"""Habilidades independentes do modelo neural da Maria."""

from .catalog import SkillCatalog, build_default_catalog
from .base import SkillResult, SkillSpec

__all__ = ["SkillCatalog", "SkillResult", "SkillSpec", "build_default_catalog"]
