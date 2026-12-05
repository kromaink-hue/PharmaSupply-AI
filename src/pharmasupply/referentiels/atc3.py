"""Intitulés français de présentation, vérifiés contre l'index ATC/DDD 2026 en anglais."""

NOMS = {
    "R06A": "Antihistaminiques à usage systémique",
    "R01A": "Décongestionnants et préparations nasales locales",
    "A07D": "Antidiarrhéiques antipropulsifs",
    "N02B": "Autres analgésiques et antipyrétiques",
    "R03A": "Bronchodilatateurs adrénergiques inhalés",
    "S01G": "Décongestionnants et antiallergiques ophtalmiques",
    "J01C": "Antibiotiques pénicillines",
    "A02B": "Médicaments contre l'ulcère et le reflux gastro-œsophagien",
    "R03B": "Autres traitements inhalés des maladies respiratoires obstructives",
    "J01F": "Antibiotiques macrolides, lincosamides et streptogramines",
    "M01A": "Anti-inflammatoires non stéroïdiens",
    "A10B": "Antidiabétiques hors insulines",
    "C09A": "Inhibiteurs de l'enzyme de conversion seuls",
    "N05B": "Anxiolytiques", "N06A": "Antidépresseurs", "B01A": "Antithrombotiques",
}

# Ces mots orientent seulement la recherche documentaire. Ils ne prouvent aucune rupture.
SUJETS = {
    "R06A": "antihistaminiques allergie", "R01A": "décongestionnants rhinite",
    "A07D": "antidiarrhéiques diarrhée", "N02B": "paracétamol fièvre douleur",
    "R03A": "salbutamol bronchodilatateurs asthme", "S01G": "allergie collyres",
    "J01C": "amoxicilline pénicilline", "A02B": "oméprazole reflux",
    "R03B": "asthme corticoïdes inhalés", "J01F": "azithromycine clarithromycine macrolides",
    "M01A": "ibuprofène anti-inflammatoires", "A10B": "diabète antidiabétiques",
    "C09A": "ramipril périndopril", "N05B": "anxiolytiques benzodiazépines",
    "N06A": "antidépresseurs sertraline", "B01A": "antithrombotiques anticoagulants aspirine",
}


def libelle(code):
    return code + " — " + NOMS[code]


def source_atc(code):
    if code not in NOMS:
        raise ValueError("Classe ATC3 inconnue.")
    return "https://atcddd.fhi.no/atc_ddd_index/?code=" + code
