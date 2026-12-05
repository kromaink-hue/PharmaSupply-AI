"""Télécharge le jeu Kaggle de pollution dans data/raw/pollution/kaggle.

À placer à la racine du projet PharmaSupply_AI, puis exécuter avec Python.
Dépendance : python -m pip install kagglehub
"""

from pathlib import Path

import kagglehub


def main() -> None:
    racine = Path(__file__).resolve().parent
    destination = racine / "data" / "raw" / "pollution" / "kaggle"
    destination.mkdir(parents=True, exist_ok=True)

    print(f"Téléchargement dans : {destination}")
    chemin = kagglehub.dataset_download(
        "xjoannax88/global-weather-and-air-pollution-dataset",
        output_dir=str(destination),
    )
    print(f"Dataset disponible dans : {chemin}")

    fichiers = sorted(f for f in destination.rglob("*") if f.is_file())
    if not fichiers:
        print("Aucun fichier détecté dans le dossier cible. Vérifiez le chemin affiché ci-dessus.")
    for fichier in fichiers:
        print(f"- {fichier.relative_to(destination)} ({fichier.stat().st_size:,} octets)")


if __name__ == "__main__":
    main()
