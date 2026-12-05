"""Ajouter les fiches ANSM connues de la BDPM au collecteur incrémental existant."""

from pharmasupply.application.jobs import lire
from pharmasupply.pharmasentinel.collecteurs_publications import SOURCES
from pharmasupply.pharmasentinel.veille import CollecteurVeille
from pharmasupply.referentiels.bdpm import BASE, POINTER


class CollecteurLie(CollecteurVeille):
    def decouvrir(self):
        super().decouvrir()
        pointer = self.project / POINTER
        if pointer.exists():
            report = lire(self.project / lire(pointer)["fichier"])
            for alert in report["alertes"]:
                # La source du statut reste BDPM ; la publication indexée reste la fiche ANSM.
                self.add("ansm", alert["url"], "html", alert["medicament"], "", BASE + "/telechargement")
        return [candidate for source in SOURCES for candidate in self.candidates[source]]
