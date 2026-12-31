"""Optional top-level settings shared by the CLI and the API."""
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator

Name = Annotated[str, StringConstraints(strip_whitespace=True, pattern=r"^[a-zA-Z][a-zA-Z0-9_-]*$")]
Profile = Literal["basic", "full"]


class NLPSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")
    backend: Literal["stanza"] | None = "stanza"
    input_column: Literal["text_clean", "text_norm", "text_raw"] = "text_norm"
    processors: list[Name] = Field(
        default_factory=lambda: ["tokenize", "mwt", "pos", "lemma", "ner", "depparse"],
        min_length=1,
    )

    @property
    def inspection_column(self) -> str:
        # Legacy inspect --annotate passed the raw file to Stanza.
        return self.input_column if "input_column" in self.model_fields_set else "text_raw"

    @field_validator("processors")
    @classmethod
    def unique_processors(cls, value):
        if len(set(value)) != len(value):
            raise ValueError("Duplicate Stanza processor")
        return value


class ServerSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    preload: bool = False
    warmup: bool = False
    default_profile: Profile = "basic"


class RuntimeSettings(BaseModel):
    # The root also contains dimensions and includes, handled by yaml_loader.
    language: Name = "es"
    nlp: NLPSettings = Field(default_factory=NLPSettings)
    server: ServerSettings = Field(default_factory=ServerSettings)
