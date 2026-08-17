# Rapport - Bureau d'Analyse Terrestre

## Phase 1 : ouvrir la caisse

**Chiffres**

| Lignes dans le fichier | Chargées (11 champs) | Mises de côté |
|---|---|---|
| 88 875 | 88 679 | 196 |

88 679 + 196 = 88 875, les trois nombres se recoupent.

**Décisions**

- "Ligne" = un enregistrement CSV lu par le module `csv` (qui gère les guillemets), pas juste une ligne de texte brute. Ça tombe pile sur les 88 875 lignes physiques du fichier (`wc -l`), donc aucun commentaire n'a de retour à la ligne caché dedans.
- Le lien de téléchargement donné dans le sujet est mort (`ufo-completegeocoded` sans tiret) : corrigé vers `ufo-complete-geocoded-time-standardized.csv`, le vrai nom sur le dépôt GitHub.
- Une ligne est mise de côté dès qu'elle n'a pas exactement 11 champs. Pas de tri plus fin à ce stade, juste le comptage.

**Ce qu'il y a dans les 196 lignes mises de côté**

Elles ont 12 champs au lieu de 11. Exemple :

```
['10/1/2006 12:00', '', '', '', '', '0', '', '', '((EDITORIAL COMMENT ABOUT THE UFO PHENOMEN))  ufo+alien+reptiles', '10/30/2006', '0', '0']
```

Ville/état/pays vides, `duration_seconds` à 0, latitude/longitude à 0 : ce ne sont pas des vrais signalements géolocalisés, mais des notes d'éditeur du site (NUFORC) insérées dans le même fichier, avec une virgule en trop qui décale tout après le champ `shape`. Impossible de deviner ou recaler cette virgule sans risquer de mal ranger les champs suivants, d'où la mise de côté plutôt qu'un forçage.
