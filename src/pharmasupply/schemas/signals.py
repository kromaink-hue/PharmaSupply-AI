"""Contrats numériques entre les modules, sans mélange avec les alertes."""

import re
from datetime import date
from typing import Literal

import pandas as pd
from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    FiniteFloat,
    field_validator,
    model_validator,
)


class SignalNumerique(BaseModel):
    """Interface commune à six champs, enrichie des preuves et unités."""

    model_config = ConfigDict(extra="forbid")
    indicateur: str = Field(min_length=1)
    periode: str
    valeur: FiniteFloat | None
    source: str = Field(min_length=1)
    available_at: AwareDatetime | None
    qualite: Literal["verified_snapshot", "missing", "incomplete", "needs_review"]
    unite: str = Field(min_length=1)
    territoire: str = "FR-metropole"
    periode_debut: date
    periode_fin: date
    retrieved_at: AwareDatetime
    source_hash: str = Field(pattern=r"^[a-f0-9]{64}$")
    source_version: str
    definition: str = Field(min_length=1)
    available_at_quality: Literal["snapshot_first_seen", "documented", "unknown"]

    @field_validator("valeur", mode="before")
    @classmethod
    def no_boolean_value(cls, value):
        if isinstance(value, bool):
            raise ValueError("Une valeur numérique ne peut pas être booléenne")  # noqa: TRY004 - erreur validée par Pydantic
        return value

    @model_validator(mode="after")
    def coherent(self):
        if self.periode_fin <= self.periode_debut:
            raise ValueError("Période vide ou inversée")
        if not re.fullmatch(r"\d{4}-(?:W\d{2}|\d{2})", self.periode):
            raise ValueError("Période attendue : AAAA-Wss ou AAAA-MM")
        if "-W" in self.periode:
            year, week = self.periode.split("-W")
            expected = date.fromisocalendar(int(year), int(week), 1)
            if expected != self.periode_debut or (self.periode_fin - expected).days != 7:
                raise ValueError("Bornes incohérentes avec la semaine ISO")
        else:
            year, month = map(int, self.periode.split("-"))
            expected = date(year, month, 1)
            next_month = date(year + (month == 12), 1 if month == 12 else month + 1, 1)
            if expected != self.periode_debut or self.periode_fin != next_month:
                raise ValueError("Bornes incohérentes avec le mois")
        if self.valeur is not None and self.valeur < 0 and self.unite != "degC":
            raise ValueError("Valeur négative")
        if self.qualite == "verified_snapshot" and (
            self.valeur is None or self.available_at is None
        ):
            raise ValueError("Signal vérifié sans valeur ou disponibilité")
        return self


def validate_signals(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for row in frame.to_dict("records"):
        if pd.isna(row.get("valeur")):
            row["valeur"] = None
        rows.append(SignalNumerique.model_validate(row).model_dump(mode="json"))
    result = pd.DataFrame(rows, columns=list(SignalNumerique.model_fields))
    if (
        not result.empty
        and result.duplicated(["indicateur", "periode", "territoire", "source_hash"]).any()
    ):
        raise ValueError("Doublon indicateur/période/territoire/version")
    return result
