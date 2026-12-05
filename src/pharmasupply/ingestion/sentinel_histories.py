"""Audit descriptif des historiques externes, sans antidater les publications."""

from __future__ import annotations

import hashlib
import io
import json
import re
import shutil
import zipfile
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

MONTHS = pd.period_range("2012-01", "2026-12", freq="M")


def proof(path: Path, root: Path) -> dict:
    """Premier constat local stable ; jamais une publication historique presumee."""
    folder = root / "data/metadata/sentinel_proofs"
    folder.mkdir(parents=True, exist_ok=True)
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    target = folder / f"{digest}.json"
    if target.exists():
        return json.loads(target.read_text(encoding="utf-8"))
    result = {
        "path": str(path.relative_to(root)),
        "sha256": digest,
        "first_seen": datetime.now(UTC).isoformat(),
        "bytes": path.stat().st_size,
    }
    target.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def emit(series, indicator, unit, territory, source, definition, proofs, *, review=False):
    """Grille complete ; absence = null, jamais zero."""
    digest = hashlib.sha256("".join(sorted(p["sha256"] for p in proofs)).encode()).hexdigest()
    seen = max(p["first_seen"] for p in proofs)
    rows = []
    for month in MONTHS:
        value = series.get(str(month), float("nan"))
        valid = pd.notna(value)
        rows.append(
            {
                "indicateur": indicator,
                "periode": str(month),
                "valeur": float(value) if valid else None,
                "source": source,
                "available_at": seen,
                "qualite": ("needs_review" if review else "verified_snapshot")
                if valid
                else "missing",
                "unite": unit,
                "territoire": territory,
                "periode_debut": month.start_time.date(),
                "periode_fin": (month + 1).start_time.date(),
                "retrieved_at": seen,
                "source_hash": digest,
                "source_version": "sha256-manifest:" + digest,
                "definition": definition,
                "available_at_quality": "snapshot_first_seen",
            }
        )
    return rows


def weekly_mean(frame, date_col, value_col):
    """Moyenne descriptive des taux hebdomadaires, ponderee par jours couverts."""
    daily = []
    for row in frame[[date_col, value_col]].itertuples(index=False, name=None):
        start, value = pd.Timestamp(row[0]), pd.to_numeric(row[1], errors="coerce")
        if pd.notna(value):
            daily.extend((start + pd.Timedelta(days=i), value) for i in range(7))
    if not daily:
        return pd.Series(dtype=float)
    data = pd.DataFrame(daily, columns=["date", "value"])
    if data.date.duplicated().any():
        raise ValueError("Semaines chevauchantes ou revisions non arbitrees")
    data["month"] = data.date.dt.strftime("%Y-%m")
    grouped = data.groupby("month").value.agg(["mean", "count"])
    days = pd.to_datetime(grouped.index + "-01").days_in_month
    return grouped.loc[grouped["count"].eq(days), "mean"]


def collect_spf(root):
    rows, audit, proofs = [], [], []
    for disease in ("grippe", "covid19"):
        path = root / f"data/raw/odisse/{disease}/{disease}_france_original.csv"
        p = proof(path, root)
        proofs.append(p)
        data = pd.read_csv(path, sep=";")
        data = data[data.sursaud_cl_age_gene.eq("Tous âges")].copy()
        column = "taux_passages_covid_sau" if disease == "covid19" else "taux_passages_grippe_sau"
        values = pd.to_numeric(data[column], errors="coerce")
        if not values.dropna().between(0, 100000).all():
            raise ValueError("Taux SPF hors bornes")
        rows += emit(
            weekly_mean(data, "date_complet", column),
            f"spf_{disease}_urgences",
            "moyenne_taux_hebdomadaire_pour_100000_passages",
            "France_SurSaUD",
            "Sante publique France / OSCOUR",
            "Tous ages ; passages codes, pas habitants. Moyenne journaliere des taux "
            "hebdomadaires, pas ratio mensuel exact (denominateurs indisponibles).",
            [p],
        )
        audit.append(
            {
                "indicateur": f"spf_{disease}_urgences",
                "lignes": len(data),
                "debut": data.date_complet.min(),
                "fin": data.date_complet.max(),
                "valeurs_absentes": int(values.isna().sum()),
            }
        )
    path = root / "data/raw/odisse/virologie/ira-virologie-renal.csv"
    p = proof(path, root)
    proofs.append(p)
    data = pd.read_csv(path, sep=";")
    data = data[
        (data.theme.eq("VRS"))
        & (data.indicateur.eq("Pourcentage"))
        & (data.type.eq("Taux"))
        & (data.reg.astype(str).eq("99"))
        & (data.unite.eq("%"))
        & (data.categorie.eq("Tous âges"))
    ].copy()
    values = pd.to_numeric(data.valeur, errors="coerce")
    if data.empty or not values.dropna().between(0, 100).all():
        raise ValueError("Selection VRS RENAL absente ou invalide")
    rows += emit(
        weekly_mean(data, "date", "valeur"),
        "spf_vrs_renal_positivite",
        "moyenne_taux_hebdomadaire_pourcent",
        "France_reseau_RENAL",
        "SPF / RENAL",
        "Pourcentage de positivite VRS, tous ages, code territoire 99. "
        "Moyenne des taux hebdomadaires ; pas incidence. Usage recherche a valider "
        "avec CNR-VIR selon les metadonnees source.",
        [p],
        review=True,
    )
    audit.append(
        {
            "indicateur": "spf_vrs_renal_positivite",
            "lignes": len(data),
            "debut": data.date.min(),
            "fin": data.date.max(),
            "valeurs_absentes": int(values.isna().sum()),
        }
    )
    return rows, audit, proofs


def collect_weather(root):
    rows, proofs, pieces, audit = [], [], [], []
    files = sorted((root / "data/raw/meteo_france").glob("*.csv.gz"))
    if not files:
        raise ValueError("Aucune source Meteo-France")
    for i, path in enumerate(files):
        p = proof(path, root)
        proofs.append(p)
        match = re.search(r"departement_(\w+)_periode", path.name)
        if not match:
            raise ValueError(f"Departement inconnu : {path.name}")
        department = match[1]
        counts = {"lignes": 0, "periode": 0, "tm_absent": 0, "tm_rejete": 0}
        local = []
        for chunk in pd.read_csv(
            path,
            sep=";",
            compression="gzip",
            usecols=["NUM_POSTE", "AAAAMMJJ", "TM", "QTM"],
            dtype=str,
            chunksize=300000,
        ):
            counts["lignes"] += len(chunk)
            data = chunk[chunk.AAAAMMJJ.between("20120101", "20261231")].copy()
            counts["periode"] += len(data)
            data["v"] = pd.to_numeric(data.TM, errors="coerce")
            counts["tm_absent"] += int(data.v.isna().sum())
            valid = data.QTM.isin(["0", "1"]) & data.v.notna()
            counts["tm_rejete"] += int((data.v.notna() & ~valid).sum())
            data = data[valid].copy()
            if data.duplicated(["NUM_POSTE", "AAAAMMJJ"]).any():
                raise ValueError("Doublon station/jour dans un bloc meteo")
            data["month"] = data.AAAAMMJJ.str[:4] + "-" + data.AAAAMMJJ.str[4:6]
            local.append(data.groupby(["NUM_POSTE", "month"]).v.agg(["sum", "count"]))
        if local:
            stations = pd.concat(local).groupby(level=[0, 1]).sum().reset_index()
            days = pd.to_datetime(stations.month + "-01").dt.days_in_month
            if stations["count"].gt(days).any():
                raise ValueError("Doublon potentiel de jours meteo")
            stations = stations[stations["count"].eq(days)].copy()
            stations["temperature"] = stations["sum"] / stations["count"]
            monthly = stations.groupby("month").temperature.agg(["mean", "count"]).reset_index()
            monthly["departement"] = department
            pieces.append(monthly)
        audit.append(dict(fichier=path.name, departement=department, **counts))
        if (i + 1) % 10 == 0:
            print(f"Meteo : {i + 1}/{len(files)} fichiers", flush=True)
    dep = pd.concat(pieces, ignore_index=True)
    if dep.duplicated(["departement", "month"]).any():
        raise ValueError("Recouvrement de fichiers departementaux")
    expected = len({a["departement"] for a in audit})
    rows = weather_rows(dep, proofs, expected)
    dep.to_parquet(root / "data/metadata/meteo_panel_mensuel.parquet", index=False)
    return rows, audit, proofs


def weather_rows(dep, proofs, expected):
    monthly = dep.groupby("month")["mean"].agg(["mean", "count"])
    rows = []
    for name, series, rule in [
        (
            "meteo_tm_proxy_departements",
            monthly.loc[monthly["count"].eq(expected), "mean"],
            "Tous les groupes departementaux requis ; mois sinon absent.",
        ),
        (
            "meteo_tm_proxy_panel_variable",
            monthly["mean"],
            "Groupes disponibles uniquement ; nombre et composition variables, voir audit du panel.",
        ),
    ]:
        rows += emit(
            series,
            name,
            "degC",
            "France_metropolitaine_panel_stations",
            "Meteo-France / climatologie quotidienne",
            "TM sous abri QTM 0/1 ; tous les jours par station ; moyenne stations "
            "puis departements equiponderes (Corse regroupee en 20). "
            + rule
            + " Proxy descriptif non officiel, non pondere population.",
            proofs,
            review=True,
        )
    return rows


def collect_pollen(root):
    import xlrd

    path = root / "data/raw/pollens/bdd_daily_2_verified.zip"
    p = proof(path, root)
    pieces, audit = [], []
    with zipfile.ZipFile(path) as archive:
        groups = {}
        for name in archive.namelist():
            match = re.search(r"Particle_Extract_(.+)_(20\d\d)-01-01_to_", name)
            if match and 2012 <= int(match[2]) <= 2026:
                groups.setdefault((match[1], match[2]), []).append(name)
        ambiguous = {name for names in groups.values() if len(names) > 1 for name in names}
        p = {**p, "excluded_overlapping_station_years": sorted(ambiguous)}
        for name in archive.namelist():
            if name in ambiguous:
                continue
            match = re.search(r"Particle_Extract_(.+)_(20\d\d)-01-01_to_", name)
            if not match or not 2012 <= int(match[2]) <= 2026:
                continue
            body = archive.read(name)
            if body.startswith(b"PK"):
                # Certains .xls contiennent en realite un classeur OOXML.
                frame = pd.read_excel(io.BytesIO(body), engine="openpyxl", header=None)

                class Sheet:
                    def __init__(self, values):
                        self.frame = values
                        self.nrows = len(values)

                    def row_values(self, row):
                        return self.frame.iloc[row].tolist()

                    def cell_value(self, row, col):
                        return self.frame.iloc[row, col]

                    def cell(self, row, col):
                        from types import SimpleNamespace

                        value = self.frame.iloc[row, col]
                        is_date = isinstance(value, (datetime, pd.Timestamp))
                        return SimpleNamespace(ctype=3 if is_date else 0, value=value)

                sheet = Sheet(frame)
                book = None
            else:
                book = xlrd.open_workbook(file_contents=body, on_demand=True)
                sheet = book.sheet_by_index(0)
            headers = sheet.row_values(0)
            for taxon in ("BETULA", "GRAMINEE"):
                if taxon not in headers:
                    continue
                column = headers.index(taxon)
                values = []
                for i in range(1, sheet.nrows):
                    cell = sheet.cell(i, 0)
                    if cell.ctype == xlrd.XL_CELL_DATE:
                        day = (
                            xlrd.xldate_as_datetime(cell.value, book.datemode)
                            if book
                            else cell.value
                        )
                    elif isinstance(cell.value, str) and re.fullmatch(
                        r"20\d{2}-\d{2}-\d{2}", cell.value
                    ):
                        day = pd.Timestamp(cell.value)
                    else:
                        continue
                    raw = sheet.cell_value(i, column)
                    value = pd.to_numeric(raw, errors="coerce")
                    if pd.notna(value) and value < 0:
                        raise ValueError("Valeur pollen negative")
                    values.append({"day": day, "value": value})
                data = pd.DataFrame(values)
                if data.empty:
                    continue
                if data.day.duplicated().any():
                    raise ValueError("Doublon pollen station/jour")
                data["month"] = data.day.dt.strftime("%Y-%m")
                grouped = data.groupby("month").value.agg(["mean", "count"]).reset_index()
                days = pd.to_datetime(grouped.month + "-01").dt.days_in_month
                # Aucune extrapolation hors saison de capture.
                grouped.loc[~grouped["count"].eq(days), "mean"] = float("nan")
                grouped["station"], grouped["taxon"] = match[1], taxon
                pieces.append(grouped)
                audit.append(
                    {
                        "station": match[1],
                        "annee": int(match[2]),
                        "taxon": taxon,
                        "jours": len(data),
                        "absents": int(data.value.isna().sum()),
                    }
                )
            if book:
                book.release_resources()
    panel = pd.concat(pieces, ignore_index=True)
    if panel.duplicated(["station", "month", "taxon"]).any():
        raise ValueError("Doublons de panneaux pollens")
    panel.to_parquet(root / "data/metadata/pollen_panel_mensuel.parquet", index=False)
    rows = []
    for taxon, group in panel.groupby("taxon"):
        series = group.groupby("month")["mean"].mean()
        rows += emit(
            series,
            "rnsa_" + taxon.lower(),
            "unite_archive_non_documentee",
            "reseau_capteurs_RNSA_panel_variable",
            "RNSA / archive quotidienne",
            "Moyenne des sites avec tous les jours mesures du mois. NaN conserve. "
            "Unite precise non documentee dans les fichiers inspectes ; territoire "
            "et representativite a valider. Ne pas assimiler a indice de risque.",
            [p],
            review=True,
        )
    return rows, audit, [p]


def collect_pollution(root):
    """Flux E2 provisoire ; panel de stations de fond, aucune assimilation a l'exposition."""
    files = sorted((root / "data/raw/geodair/temps_reel").rglob("FR_E2_*.csv"))
    pieces, audit, proofs = [], [], []
    for path in files:
        p = proof(path, root)
        proofs.append(p)
        data = pd.read_csv(path, sep=";", low_memory=False)
        data = data[
            data.Polluant.isin(["NO2", "PM2.5"]) & data["type d'influence"].eq("Fond")
        ].copy()
        units = set(data["unité de mesure"].dropna())
        if not units.issubset({"µg-m3", "µg/m3"}):
            raise ValueError(f"Unites pollution inconnues : {units}")
        data["value"] = pd.to_numeric(data.valeur, errors="coerce")
        valid = (
            pd.to_numeric(data["validité"], errors="coerce").eq(1)
            & data["code qualité"].eq("A")
            & data.value.ge(0)
        )
        audit.append(
            {
                "fichier": path.name,
                "lignes_fond": len(data),
                "rejetees": int((~valid).sum()),
                "unites": sorted(units),
                "premiere_date": data["Date de début"].min(),
                "derniere_date": data["Date de début"].max(),
            }
        )
        data = data[valid].copy()
        data["time"] = pd.to_datetime(data["Date de début"])
        # Conserver un panneau reseau France : pas de metropole affirmee sans coordonnees.
        data = data[["Polluant", "code site", "discriminant", "time", "value"]]
        pieces.append(data)
    all_data = pd.concat(pieces, ignore_index=True)
    keys = ["Polluant", "code site", "discriminant", "time"]
    if all_data.duplicated(keys).any():
        raise ValueError("Doublons de mesures pollution non arbitres")
    all_data["day"] = all_data.time.dt.normalize()
    # Instruments paralleles : un seul vote par site/heure apres moyenne explicite.
    sites = all_data.groupby(["Polluant", "code site", "time"], as_index=False).value.mean()
    sites["day"] = sites.time.dt.normalize()
    daily = (
        sites.groupby(["Polluant", "code site", "day"]).value.agg(["mean", "count"]).reset_index()
    )
    daily = daily[daily["count"].eq(24)].copy()
    daily["month"] = daily.day.dt.strftime("%Y-%m")
    monthly = (
        daily.groupby(["Polluant", "code site", "month"])["mean"]
        .agg(["mean", "count"])
        .reset_index()
    )
    days = pd.to_datetime(monthly.month + "-01").dt.days_in_month
    monthly = monthly[monthly["count"].eq(days)]
    monthly.to_parquet(root / "data/metadata/pollution_panel_mensuel.parquet", index=False)
    rows = []
    for pollutant in ("NO2", "PM2.5"):
        series = monthly[monthly.Polluant.eq(pollutant)].groupby("month")["mean"].mean()
        rows += emit(
            series,
            "geodair_" + pollutant.lower().replace(".", "_"),
            "ug_m3",
            "France_reseau_stations_fond_panel_variable",
            "Geodair / flux E2",
            "Mesures horaires E2 provisoires, validite 1 et qualite A ; valeurs "
            "negatives exclues sans remplacement ; 24 heures par jour et tous les "
            "jours par site/mois. Moyenne equiponderee des sites de fond. "
            "Ce proxy nest pas une moyenne nationale officielle.",
            proofs,
            review=True,
        )
    return rows, audit, proofs


def coverage_table(frame):
    records = []
    for indicator, data in frame.groupby("indicateur", sort=True):
        known = data[data.valeur.notna()]
        target = data[data.periode.le("2026-07")]
        records.append(
            {
                "indicateur": indicator,
                "debut": known.periode.min() if len(known) else None,
                "fin": known.periode.max() if len(known) else None,
                "mois_numeriques_180": len(known),
                "mois_absents_180": int(data.valeur.isna().sum()),
                "mois_numeriques_cible_175": int(target.valeur.notna().sum()),
                "unite": data.unite.iloc[0],
                "territoire": data.territoire.iloc[0],
                "qualite": ",".join(sorted(known.qualite.unique())),
                "available_at_quality": data.available_at_quality.iloc[0],
                "premiere_disponibilite_constatee": data.available_at.min(),
                "utilisable_backtest_strict_2012_2026": False,
                "candidat_numerique": (
                    "oui_sur_periode_couverte"
                    if indicator.startswith("spf_") and "vrs" not in indicator
                    else "conditionnel_validation_requise"
                ),
            }
        )
    return pd.DataFrame(records)


def finalize_batch(root, out):
    """Publication du lot uniquement lorsque les quatre familles ont reussi."""
    names = ("meteo", "pollen", "spf", "pollution")
    for name in (
        "meteo_panel_mensuel.parquet",
        "pollen_panel_mensuel.parquet",
        "pollution_panel_mensuel.parquet",
    ):
        shutil.copyfile(root / "data/metadata" / name, out / name)
    frame = pd.concat(
        [pd.read_parquet(out / f"{name}.parquet") for name in names], ignore_index=True
    )
    from pharmasupply.schemas.signals import validate_signals

    frame = validate_signals(frame)
    frame.to_parquet(out / "signaux_mensuels.parquet", index=False)
    frame.to_csv(out / "signaux_mensuels.csv", index=False, encoding="utf-8-sig")
    table = coverage_table(frame)
    decisions = {
        "meteo_tm_proxy_panel_variable": "Proxy 2012-2026 a panel variable : validation spatiale et temporelle requise.",
        "meteo_tm_proxy_departements": "Proxy descriptif ; stabiliser panel et ponderation spatiale, documenter retard.",
        "rnsa_betula": "NON : unite/territoire non confirmes, captures saisonnieres et aucune source 2025-2026.",
        "rnsa_graminee": "NON : unite/territoire non confirmes, captures saisonnieres et aucune source 2025-2026.",
        "spf_grippe_urgences": "Candidat depuis 2021 seulement ; taux activite hospitaliere, retard/vintages a documenter.",
        "spf_covid19_urgences": "Candidat depuis 2021 seulement ; pas de COVID inventee avant apparition ni de zero avant 2021.",
        "spf_vrs_renal_positivite": "Conditionnel : positivite reseau RENAL, usage recherche CNR-VIR et retard a valider.",
        "geodair_no2": "NON : collecte juillet 2026 limitee ; aucun site/mois complet sous regle stricte 24h/j.",
        "geodair_pm2_5": "NON pour historique long : seul juillet 2026 collecte complet, flux E2 provisoire.",
    }
    table["decision_gru"] = table.indicateur.map(decisions)
    table.to_csv(out / "exploitabilite_gru.csv", index=False, encoding="utf-8-sig")
    table.to_parquet(out / "exploitabilite_gru.parquet", index=False)
    source_urls = {
        "meteo": "https://www.data.gouv.fr/datasets/donnees-climatologiques-de-base-quotidiennes",
        "pollen": "https://www.data.gouv.fr/datasets/donnees-historiques-de-surveillance-des-pollens-et-des-moisissures",
        "spf": "https://odisse.santepubliquefrance.fr",
        "pollution": "https://www.geodair.fr/donnees/api",
    }
    manifest = {
        name: {
            "catalogue": source_urls[name],
            "fichiers": json.loads((out / f"{name}_sources.json").read_text(encoding="utf-8")),
        }
        for name in names
    }
    (out / "source_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    quality = {
        "status": "complete",
        "created_at": datetime.now(UTC).isoformat(),
        "schema": "SignalNumerique",
        "indicateurs": len(table),
        "lignes": len(frame),
        "periods_requested": "2012-01/2026-12 (180 mois, fin 2026 encore future)",
        "medicam_target": "2012-01/2026-07 (175 mois)",
        "publication_historique_documentee": False,
        "training_executed": False,
        "missing_policy": "null sans imputation ; grille inclut mois futurs",
        "geodair_collection_scope": "31 jours juillet 2026 + snapshot partiel 4 novembre ; pas historique 2012-2026",
        "geodair_api_diagnostic": json.loads(
            (root / "reports/geodair_api_diagnostic.json").read_text(encoding="utf-8")
        )
        if (root / "reports/geodair_api_diagnostic.json").exists()
        else {"status": "not_tested"},
    }
    (out / "quality.json").write_text(
        json.dumps(quality, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return table
