"""Contrats publics des deux modules, validés avant tout calcul."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictInt, field_validator


class Entree(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class Prevision(Entree):
    origine: Annotated[str, Field(pattern=r"^\d{4}-(0[1-9]|1[0-2])$")]
    classes: Annotated[
        list[Annotated[str, Field(pattern=r"^[A-Z]\d{2}[A-Z]$")]],
        Field(min_length=1, max_length=16),
    ]
    horizons: Annotated[list[StrictInt], Field(min_length=1, max_length=3)] = [1, 3, 6]

    @field_validator("classes", "horizons")
    @classmethod
    def uniques(cls, value):
        if len(value) != len(set(value)):
            raise ValueError("Les sélections doivent être uniques.")
        return value

    @field_validator("horizons")
    @classmethod
    def horizons_admis(cls, value):
        if any(h not in {1, 3, 6} for h in value):
            raise ValueError("Horizons disponibles : 1, 3 et 6 mois.")
        return value


class Question(Entree):
    question: Annotated[str, Field(min_length=3, max_length=600)]


class PrevisionActuelle(Entree):
    classes: Annotated[
        list[Annotated[str, Field(pattern=r"^[A-Z]\d{2}[A-Z]$")]],
        Field(min_length=1, max_length=16),
    ]

    @field_validator("classes")
    @classmethod
    def uniques(cls, value):
        if len(value) != len(set(value)):
            raise ValueError("Les sélections doivent être uniques.")
        return value


class Veille(Entree):
    declencheur: Literal["ouverture", "manuel", "demonstration"] = "manuel"


class Tache(BaseModel):
    id: str
    service: Literal["demand", "sentinel", "veille"]
    statut: Literal["en_attente", "en_cours", "termine", "partiel", "echec"]
    parametres: dict = Field(default_factory=dict)
    creation: str
    debut: str | None = None
    fin: str | None = None
    resultat: dict | None = None
    erreur: str | None = None
