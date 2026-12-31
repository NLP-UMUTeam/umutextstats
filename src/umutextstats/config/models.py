from dataclasses import dataclass, field

from umutextstats.config.runtime import NLPSettings, ServerSettings


@dataclass
class DimensionConfig:
    key: str
    class_name: str | None = None
    strategy: str | None = None
    description: str | None = None
    dictionary: str | None = None
    validation: dict | None = None
    pattern: str | None = None
    universal: str | None = None
    input_column: str | None = None
    pos_tag: str | list[str] | None = None
    pos_input_column: str | None = "tagged_pos"
    percentage: bool = True
    disabled_regexp: bool = False
    children: list["DimensionConfig"] = field(default_factory=list)
    params: dict[str, str] = field(default_factory=dict)


@dataclass
class UMUTextStatsConfig:
    directory_folder: str | None = None
    dimensions: list[DimensionConfig] = field(default_factory=list)
    language: str = "es"
    nlp: NLPSettings = field(default_factory=NLPSettings)
    server: ServerSettings = field(default_factory=ServerSettings)

    def stanza_options(self) -> dict[str, str]:
        if self.nlp.backend is None:
            raise ValueError("Stanza disabled by nlp.backend: null")
        return {"lang": self.language, "processors": ",".join(self.nlp.processors)}
