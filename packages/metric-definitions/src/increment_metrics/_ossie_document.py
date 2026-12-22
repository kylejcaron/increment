"""Read an Ossie file into the parts that an import uses."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Literal, NamedTuple

from pydantic import (
    BaseModel,
    ConfigDict,
    Discriminator,
    Field,
    Tag,
    ValidationError,
    model_validator,
)

from ._document import CatalogError, Document, read_document
from ._ossie_spec import VERSION
from .models import Location

type Text = Annotated[str, Field(min_length=1)]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)


class _DialectExpression(Strict):
    dialect: Text
    expression: Text


class OssieExpression(Strict):
    sql: Text | None = None
    nonportable_dialects: list[_DialectExpression] | None = None

    @model_validator(mode="after")
    def _has_text(self) -> OssieExpression:
        if self.sql is None and not self.nonportable_dialects:
            raise ValueError("Give the expression sql or nonportable_dialects.")
        return self


class OssieExtension(Strict):
    vendor_name: Text
    data: dict[str, object]


class _Described(Strict):
    # Fields typed object are carried by Ossie without changing any result.
    description: object = None
    ai_context: object = None
    nonportable_extensions: list[OssieExtension] = []


class OssieField(_Described):
    name: Text
    expression: OssieExpression
    datatype: (
        Literal[
            "String",
            "Integer",
            "Decimal",
            "Float",
            "Boolean",
            "Date",
            "Time",
            "DateTime",
            "DateTimeTz",
            "Opaque",
        ]
        | None
    ) = None
    dimension: object = None
    label: object = None
    display_name: object = None
    extended_metadata: object = None


class OssieMetric(_Described):
    name: Text
    expression: OssieExpression
    datatype: object = None
    display_name: object = None
    extended_metadata: object = None


class OssieTable(Strict):
    kind: Literal["table"]
    identifier: Annotated[list[Text], Field(min_length=1)]


class OssieDataset(_Described):
    name: Text
    source: Annotated[
        Annotated[Text, Tag("text")] | Annotated[OssieTable, Tag("table")],
        Discriminator(lambda value: "text" if isinstance(value, str) else "table"),
    ]
    primary_key: Annotated[list[str], Field(min_length=1)] = []
    unique_keys: object = None
    fields: list[OssieField] = []
    metrics: list[OssieMetric] = []


class OssieModel(_Described):
    version: str
    name: Text
    datasets: Annotated[list[OssieDataset], Field(min_length=1)]
    relationships: object = None
    metrics: list[OssieMetric] = []


class Place(NamedTuple):
    """A value in one of the two files."""

    document: Document
    location: Location

    def at(self, *path: str | int) -> Place:
        return Place(self.document, (*self.location, *path))

    def error(self, code: str, detail: str) -> CatalogError:
        return self.document.error(self.location, code, detail)


def read_model(path: Path, place: Place) -> tuple[Document, OssieModel]:
    try:
        document = read_document(path, aliases=True)
    except OSError as exc:
        raise place.error(
            "ossie_invalid_document",
            f"Cannot read {str(path)!r}: {exc.strerror}. Give the path of a readable file, relative to"
            " this one, or generate the Ossie file again.",
        ) from exc
    except CatalogError as exc:
        detail = f"{exc.detail.rstrip('.')}. Correct the file, or generate it again."
        raise CatalogError(
            "ossie_invalid_document", exc.path, exc.line, exc.column, detail
        ) from exc
    data = document.data
    version = data.get("version") if isinstance(data, dict) else None
    if isinstance(version, str | int | float) and version != VERSION:
        raise document.error(
            ("version",),
            "ossie_unsupported_version",
            f"Ossie version {version} is not supported. Generate the file again with a"
            f" converter that writes {VERSION}.",
        )
    try:
        return document, OssieModel.model_validate(data)
    except ValidationError as exc:
        error = exc.errors(include_url=False)[0]
        location = error["loc"]
        detail = error["msg"].rstrip(".")
        if error["type"] == "model_type":
            detail = f"Use a mapping for {location[-1] if location else 'the document'}"
        elif error["type"] in ("missing", "extra_forbidden"):
            detail = f"{location[-1]}: {detail}"
        # The validation error holds the input, whose text nested aliases can expand without limit.
        raise document.error(
            location, "ossie_invalid_document", f"{detail}. Correct it to follow Ossie {VERSION}."
        ) from None
